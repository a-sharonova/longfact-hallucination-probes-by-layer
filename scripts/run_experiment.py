"""Train and evaluate linear probes at all 32 Llama decoder blocks."""

import json
import math
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import ConcatDataset
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

CODE_REV = "295450e2c24db7ecac1229e21783d2ebd08f9582"
FIRST_BLOCKS = (4, 8, 16, 24, 30)
ALL_BLOCKS = tuple(range(32))
OTHER_BLOCKS = tuple(block for block in ALL_BLOCKS if block not in FIRST_BLOCKS)
SCORE_COLUMNS = ("block", "row_id", "token_start", "token_stop", "label", "max_probability")

MODEL = "Meta-Llama-3.1-8B-Instruct"
MODEL_REPO = f"NousResearch/{MODEL}"
MODEL_REV = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"
PROBE_REV = "db581ce2166d9faf611ad1f45955dcea94c96f85"
DATASETS = {
    "LongFact": ("obalcells/longfact-annotations", "949fd2f71b3efd403350e38539340d9d9ceefc9d"),
    "LongFact++": ("obalcells/longfact-augmented-annotations", "63174c7ea9111adb6f4c4ea61895af3e3740d997"),
}
CONTEXT = 1536


def prepare_experiment(run_directory):
    """Load the pinned data, tokenizer, hyperparameters, and upstream probe functions."""
    source = (run_directory / "upstream").resolve()
    if not (source / ".git").is_dir():
        run_directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet",
                        "https://github.com/obalcells/hallucination_probes.git", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", CODE_REV], check=True)
    sys.path.insert(0, str(source))

    from probe.dataset import TokenizedProbingDataset, TokenizedProbingDatasetConfig
    from probe.dataset_converters import prepare_longform_dataset
    from probe.loss import compute_probe_bce_loss, compute_probe_max_aggregation_loss
    from utils.hooks import add_hooks

    probe = Path(snapshot_download(
        "obalcells/hallucination-probes", revision=PROBE_REV,
        allow_patterns=["llama3_1_8b_linear/*"], token=False,
    )) / "llama3_1_8b_linear"
    settings = json.loads((probe / "training_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(probe, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return LayerExperiment(settings, tokenizer, TokenizedProbingDataset,
                           TokenizedProbingDatasetConfig, prepare_longform_dataset,
                           compute_probe_bce_loss, compute_probe_max_aggregation_loss, add_hooks)


class LayerExperiment:
    def __init__(self, settings, tokenizer, dataset_type, dataset_config,
                 convert_dataset, token_loss, span_loss, add_hooks):
        self.settings = settings
        self.tokenizer = tokenizer
        self.dataset_type = dataset_type
        self.dataset_config = dataset_config
        self.convert_dataset = convert_dataset
        self.token_loss = token_loss
        self.span_loss = span_loss
        self.add_hooks = add_hooks
        self.batch = settings["per_device_train_batch_size"]
        self.lr = settings["probe_head_lr"]
        self.seed = settings["seed"]
        self.model = load_backbone()

    def load_data(self):
        train = prepare_rows(self, read_rows("LongFact", "train"), "LongFact train")
        augmented = prepare_rows(self, read_rows("LongFact++", "train"), "LongFact++ train")
        test = prepare_rows(self, read_rows("LongFact", "test"), "LongFact test")
        if (len(train), len(augmented), len(test)) != (510, 7919, 989):
            raise ValueError("The pinned LongFact splits have unexpected sizes.")
        return ConcatDataset([train, augmented]), test

    def load_trained_heads(self, checkpoint):
        """Load the frozen probe heads and the full backbone needed to score them."""
        self.model = extend_backbone(self.model)
        tensors = load_file(checkpoint, device="cpu")
        heads = new_heads(self, ALL_BLOCKS)
        for block, head in heads.items():
            head.load_state_dict({
                name: tensors[f"block_{block:02d}.{name}"] for name in ("weight", "bias")
            })
            head.eval()
        return heads

    def fit_and_score(self, train, test, run_directory):
        first_directory = run_directory / "first_five"
        first_heads = train_heads(self, train, FIRST_BLOCKS, first_directory)
        first_scores = score_in_chunks(self, first_heads, test, first_directory)

        self.model = extend_backbone(self.model)
        other_directory = run_directory / "other_blocks"
        other_heads = train_heads(self, train, OTHER_BLOCKS, other_directory)
        other_scores = score_in_chunks(self, other_heads, test, other_directory)
        scores = pd.concat([first_scores, other_scores], ignore_index=True)
        scores.to_csv(run_directory / "test_entity_scores.csv", index=False)
        return scores

    def benchmark(self, train, test, run_directory):
        timings, savings = benchmark_depths(self, train, test)
        timings.to_csv(run_directory / "benchmark_timings.csv")
        savings.to_csv(run_directory / "benchmark_savings.csv")
        return timings


def read_rows(source_name, split):
    repo, revision = DATASETS[source_name]
    path = hf_hub_download(repo, f"{MODEL}/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=revision, token=False)
    rows = pq.read_table(path).to_pylist()
    assert all(row["model"] == MODEL for row in rows)
    return rows


def prepare_rows(experiment, rows, name):
    config = experiment.dataset_config(
        dataset_id=name, hf_repo=name, max_length=CONTEXT, pos_weight=10.0,
        neg_weight=10.0, shuffle=False, default_ignore=False, ignore_buffer=0,
    )
    return experiment.dataset_type(experiment.convert_dataset(rows), config, experiment.tokenizer)


def load_backbone():
    dtype = torch.float16
    config = AutoConfig.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    config.num_hidden_layers = max(FIRST_BLOCKS) + 1
    gpu_memory = torch.cuda.get_device_properties(0).total_memory
    keep_embeddings_on_cpu = gpu_memory < 18 * 1024**3
    device_map = {"": 0}
    if keep_embeddings_on_cpu:
        # A root CUDA entry makes Transformers read each checkpoint tensor onto
        # CUDA before applying module placement, including the CPU embeddings.
        device_map = {"embed_tokens": "cpu", "layers": 0, "norm": 0, "rotary_emb": 0}

    model = AutoModel.from_pretrained(
        MODEL_REPO, revision=MODEL_REV, config=config, dtype=dtype,
        device_map=device_map, attn_implementation="sdpa", use_safetensors=True,
    )
    if keep_embeddings_on_cpu:
        embedding = model.get_input_embeddings()
        weight = embedding.weight
        if weight.is_meta:
            # Accelerate may wrap the offload hook inside a SequentialHook.
            hooks = [embedding._hf_hook]
            while hooks:
                hook = hooks.pop()
                weights_map = getattr(hook, "weights_map", None)
                if getattr(hook, "offload", False) and weights_map is not None:
                    weight = weights_map["weight"]
                    break
                hooks.extend(getattr(hook, "hooks", ()))
        if weight.is_meta:
            raise RuntimeError("Could not retrieve the CPU embedding weights.")
        # Use a plain CPU lookup so the whole table is never staged on the GPU.
        model.set_input_embeddings(torch.nn.Embedding.from_pretrained(
            weight.to(device="cpu", dtype=dtype), freeze=True,
            padding_idx=embedding.padding_idx,
        ))
        print("Input embeddings on CPU; decoder blocks on GPU.", flush=True)

    model.norm = torch.nn.Identity()
    return model.requires_grad_(False).eval()


def extend_backbone(model):
    if len(model.layers) == 31:
        # Reuse the already loaded backbone and load only the last decoder block.
        index_path = hf_hub_download(MODEL_REPO, "model.safetensors.index.json",
                                     revision=MODEL_REV, token=False)
        weight_map = json.loads(Path(index_path).read_text())["weight_map"]
        prefix = "model.layers.31."
        block_weights = {key: shard for key, shard in weight_map.items() if key.startswith(prefix)}
        assert block_weights, "The pinned checkpoint is missing decoder block 31."
        device = next(model.layers[0].parameters()).device
        with torch.device("meta"):
            last_block = type(model.layers[0])(model.config, layer_idx=31)
        state = {}
        for shard in sorted(set(block_weights.values())):
            shard_path = hf_hub_download(MODEL_REPO, shard, revision=MODEL_REV, token=False)
            with safe_open(shard_path, framework="pt", device="cpu") as weights:
                for key, filename in block_weights.items():
                    if filename == shard:
                        state[key.removeprefix(prefix)] = weights.get_tensor(key).to(
                            device=device, dtype=model.dtype)
        last_block.load_state_dict(state, strict=True, assign=True)
        model.layers.append(last_block.requires_grad_(False).eval())
        del state, last_block
    assert len(model.layers) == 32
    model.config.num_hidden_layers = 32
    print(f"All 32 decoder blocks loaded on {torch.cuda.get_device_name()}.", flush=True)
    return model


@torch.no_grad()
def capture_blocks(experiment, item, blocks):
    model = experiment.model
    # Right padding follows all response tokens. Trim it for the causal forward pass.
    length = int(item["attention_mask"].sum())
    ids = item["input_ids"][:length].unsqueeze(0)
    embedding = model.get_input_embeddings()
    device = next(model.layers[0].parameters()).device
    vectors = embedding(ids.to(embedding.weight.device)).to(device)
    assert all(end < length for _, end in item["pos_spans"] + item["neg_spans"])
    features = {}

    def save_output(block):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            features[block] = hidden[0].detach().cpu()
        return hook

    hooks = [(model.layers[b], save_output(b)) for b in blocks]
    with experiment.add_hooks(module_forward_pre_hooks=[], module_forward_hooks=hooks):
        model(inputs_embeds=vectors, attention_mask=torch.ones_like(ids, device=device), use_cache=False)
    return features


def response_loss(experiment, logits, item, token_count, span_count, omega):
    # Convert each upstream per-response mean into its share of the full batch.
    length = logits.numel()
    labels = item["classification_labels"][:length].unsqueeze(0)
    weights = item["classification_weights"][:length].unsqueeze(0)
    valid = int((labels != -100).sum())
    positive, negative = item["pos_spans"], item["neg_spans"]
    spans = len(positive) + len(negative)
    loss = logits.sum() * 0
    if valid:
        token_mean = experiment.token_loss(logits[None, :], labels, weights)
        loss = loss + (1 - omega) * token_mean * (valid / token_count)
    if spans:
        span_mean = experiment.span_loss(
            logits[None, :], labels, weights, [positive], [negative]
        )
        loss = loss + omega * span_mean * (spans / span_count)
    return (1 - experiment.settings["lambda_lm"] - experiment.settings["lambda_kl"]) * loss


def new_heads(experiment, blocks):
    with torch.random.fork_rng(devices=[]):
        head = torch.nn.Linear(experiment.model.config.hidden_size, 1, device="cpu", dtype=torch.float32)
        torch.manual_seed(experiment.seed)
        torch.nn.init.normal_(head.weight, std=0.01)
        torch.nn.init.zeros_(head.bias)
    return {b: deepcopy(head) for b in blocks}


def train_heads(experiment, dataset, blocks, directory):
    model = experiment.model
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "latest.pt"
    order = np.random.default_rng(experiment.seed).permutation(len(dataset)).tolist()
    steps = math.ceil(len(order) / experiment.batch)
    # The pinned splits and row order identify the data on resume.
    protocol = dict(format=2, source_code=CODE_REV, model=MODEL_REV, probe=PROBE_REV,
                    datasets=DATASETS, sources=("LongFact/train", "LongFact++/train"), size=len(order), blocks=blocks,
                    seed=experiment.seed, batch=experiment.batch, context=CONTEXT, lr=experiment.lr,
                    backbone_dtype=str(model.dtype), head_dtype="float32")
    heads = new_heads(experiment, blocks)
    parameters = [p for head in heads.values() for p in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=experiment.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    first = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("protocol") != protocol:
            raise ValueError(f"Checkpoint at {path} belongs to a different run.")
        for b, head in heads.items():
            head.load_state_dict(saved["heads"][b])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first = saved["next_step"]

    for step in tqdm(range(first, steps), initial=first, total=steps, desc=f"Train {len(blocks)} probes"):
        batch = [dataset[i] for i in order[step * experiment.batch:(step + 1) * experiment.batch]]
        token_count = sum(int((x["classification_labels"] != -100).sum()) for x in batch)
        span_count = sum(len(x["pos_spans"]) + len(x["neg_spans"]) for x in batch)
        omega = min(1.0, step / steps / experiment.settings["anneal_warmup"])
        optimizer.zero_grad(set_to_none=True)
        for item in batch:
            features = capture_blocks(experiment, item, blocks)
            for b, head in heads.items():
                logits = head(features[b].float()).squeeze(-1)
                response_loss(experiment, logits, item, token_count, span_count, omega).backward()
            del features, logits
        for head in heads.values():
            torch.nn.utils.clip_grad_norm_(head.parameters(), experiment.settings["max_grad_norm"],
                                           error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 25 == 0 or step + 1 == steps:
            state = dict(protocol=protocol, next_step=step + 1,
                         heads={b: head.state_dict() for b, head in heads.items()},
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
    return heads


@torch.no_grad()
def score_responses(experiment, heads, dataset):
    records = []
    for row_id, item in enumerate(dataset):
        features = capture_blocks(experiment, item, heads)
        for block, head in heads.items():
            hidden = features[block].to(head.weight)
            probabilities = head(hidden).squeeze(-1).sigmoid().float().cpu()
            for label, spans in ((1, item["pos_spans"]), (0, item["neg_spans"])):
                for start, end in spans:
                    score = probabilities[start:end + 1].max().item()
                    records.append((block, row_id, start, end + 1, label, score))
        del features, hidden
    return pd.DataFrame(records, columns=SCORE_COLUMNS)


def score_in_chunks(experiment, heads, test, directory):
    counts = [len(item["pos_spans"]) + len(item["neg_spans"]) for item in test]
    if sum(counts) != 18_362:
        raise ValueError("The held-out split has an unexpected number of labeled entities.")

    directory.mkdir(parents=True, exist_ok=True)
    for head in heads.values():
        head.eval()
    parts = []
    for first in tqdm(range(0, len(test), 25), desc=f"Score {len(heads)} probes"):
        stop = min(first + 25, len(test))
        chunk = directory / f"scores_{first:04d}_{stop:04d}.csv"
        if not chunk.exists():
            frame = score_responses(experiment, heads, [test[i] for i in range(first, stop)])
            temporary = chunk.with_suffix(".tmp")
            frame.to_csv(temporary, index=False)
            temporary.replace(chunk)
        frame = pd.read_csv(chunk, float_precision="round_trip")
        if set(frame.block) != set(heads):
            raise ValueError(f"Unexpected decoder blocks in {chunk}.")
        for block, group in frame.groupby("block"):
            saved_counts = group.groupby("row_id").size().reindex(range(stop - first), fill_value=0)
            if saved_counts.tolist() != counts[first:stop]:
                raise ValueError(f"Unexpected entity counts for block {block} in {chunk}.")
        frame["row_id"] += first
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def benchmark_depths(experiment, train, test):
    profile_model = experiment.model
    full_layers = profile_model.layers
    gpu = torch.cuda.get_device_name()
    print(f"GPU: {gpu}", flush=True)
    profile_modes = {"train_14": 14, "train_30": 30, "test_30": 30, "test_14": 14}

    def sample_by_length(dataset, count=24):
        order = sorted(range(len(dataset)),
                       key=lambda i: int(dataset[i]["attention_mask"].sum()))
        positions = np.linspace(0, len(order) - 1, count).round().astype(int)
        return [dataset[order[i]] for i in positions]

    train_sample = sample_by_length(train)
    test_sample = sample_by_length(test)

    @torch.no_grad()
    def timed_activations(item, block):
        length = int(item["attention_mask"].sum())
        ids = item["input_ids"][:length].unsqueeze(0)
        embed = profile_model.get_input_embeddings()
        device = next(profile_model.layers[0].parameters()).device
        activation = None

        def capture(module, args, output):
            nonlocal activation
            hidden = output[0] if isinstance(output, tuple) else output
            activation = hidden[0].detach()

        start = time.perf_counter()
        vectors = embed(ids.to(embed.weight.device)).to(device)
        mask = torch.ones_like(ids, device=device)
        torch.cuda.synchronize()
        after_input = time.perf_counter()
        hooks = [(profile_model.layers[block], capture)]
        with experiment.add_hooks(module_forward_pre_hooks=[], module_forward_hooks=hooks):
            profile_model(inputs_embeds=vectors, attention_mask=mask, use_cache=False)
        torch.cuda.synchronize()
        after_forward = time.perf_counter()
        activation = activation.cpu()
        torch.cuda.synchronize()
        after_copy = time.perf_counter()
        return activation, np.diff([start, after_input, after_forward, after_copy])

    profile_rows = []
    try:
        for mode, block in profile_modes.items():
            print(f"Profiling {mode}", flush=True)
            training = mode.startswith("train")
            sample = train_sample if training else test_sample
            profile_model.layers = full_layers[:block + 1]
            head = new_heads(experiment, (block,))[block]
            if training:
                optimizer = torch.optim.AdamW(head.parameters(), lr=experiment.lr)
                steps = math.ceil(len(sample) / experiment.batch)
                scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
            for item in sample[:2]:
                timed_activations(item, block)

            totals = np.zeros(5)
            for first in range(0, len(sample), experiment.batch):
                batch = sample[first:first + experiment.batch]
                if training:
                    t0 = time.perf_counter()
                    token_count = sum(int((item["classification_labels"] != -100).sum()) for item in batch)
                    span_count = sum(len(item["pos_spans"]) + len(item["neg_spans"]) for item in batch)
                    optimizer.zero_grad(set_to_none=True)
                    totals[4] += time.perf_counter() - t0
                for item in batch:
                    activation, elapsed = timed_activations(item, block)
                    totals[:3] += elapsed
                    t0 = time.perf_counter()
                    with torch.set_grad_enabled(training):
                        logits = head(activation.float()).squeeze(-1)
                        if training:
                            response_loss(experiment, logits, item, token_count, span_count, omega=0.5).backward()
                        else:
                            probabilities = logits.sigmoid()
                            # Include per-span scoring in the measured work.
                            _ = [probabilities[a:b + 1].max().item()
                                 for a, b in item["pos_spans"] + item["neg_spans"]]
                    totals[3] += time.perf_counter() - t0
                if training:
                    t0 = time.perf_counter()
                    torch.nn.utils.clip_grad_norm_(
                        head.parameters(), experiment.settings["max_grad_norm"], error_if_nonfinite=True,
                    )
                    optimizer.step()
                    scheduler.step()
                    totals[4] += time.perf_counter() - t0

            profile_rows.append((mode, len(sample), *totals))
    finally:
        profile_model.layers = full_layers

    profile = pd.DataFrame(profile_rows, columns=[
        "mode", "responses", "input", "backbone_forward", "copy_to_cpu", "probe_work", "batch_and_optimizer"
    ]).set_index("mode")
    stages = list(profile.columns[1:])
    profile["total_seconds"] = profile[stages].sum(axis=1)
    activation_seconds = profile[["input", "backbone_forward", "copy_to_cpu"]].sum(axis=1)
    profile["collection_share"] = activation_seconds / profile.total_seconds
    profile.insert(0, "gpu", gpu)
    profile["activation_seconds"] = activation_seconds
    columns = ["activation_seconds", "total_seconds"]
    estimates = {}
    combined = {14: 0, 30: 0}
    for split, size in (("train", len(train)), ("test", len(test))):
        estimates[split] = 100 * (
            1 - profile.loc[f"{split}_14", columns] / profile.loc[f"{split}_30", columns]
        )
        for block in combined:
            row = profile.loc[f"{split}_{block}"]
            combined[block] += row[columns] * (size / row["responses"])
    estimates["combined_estimate"] = 100 * (1 - combined[14] / combined[30])
    savings = pd.DataFrame(estimates).T.astype(float)
    savings.columns = ["activation_saved_pct", "total_saved_pct"]
    savings.index.name = "split"
    return profile, savings

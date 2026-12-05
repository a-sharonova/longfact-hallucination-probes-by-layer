# Hallucination detection across Llama layers

This experiment compares linear hallucination probes trained on activations from **all 32 decoder blocks** of Llama 3.1 8B Instruct. It asks how early in the model a probe can detect unsupported entities in already-written answers, and how much time an earlier probe saves in a separate scoring pass.

| LongFact test result | Block 14 | Block 30 |
| --- | ---: | ---: |
| Entity-level AUROC | 0.842 | 0.849 |
| Recall at up to 10% false positive rate | 54.3% | 57.3% |
| Scoring time on 24 matched answers, Tesla T4 | 9.61 s | 19.42 s |

Stopping at block 14 cut scoring time by 50.5% in this benchmark. Timing starts after model loading and data preparation. It measures a separate pass over completed answers. Text generation uses the full model.

![Entity-level detection quality across the 32 decoder blocks](figures/longfact_layers_en_stacked.png)

![Detection quality and Tesla T4 runtime for blocks 14 and 30](figures/longfact_block14_vs30_en_large_text.png)

Using the authors’ released block-30 probe gave **0.848 AUROC** and **58% recall at 10% FPR** on the same LongFact test set, compared with **0.854** and **59%** in the paper. The [replication table](results/released_probe_metrics.csv) records both precision settings.

## Quick check with trained probes

[![Open the quick check in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a-sharonova/longfact-hallucination-probes-by-layer/blob/v1.0/quick_check_trained_probes.ipynb)

Open the notebook and choose **Run all**. Select a **GPU runtime** if Colab asks. The notebook fetches the project files and probe weights automatically. It scores 16 held-out LongFact answers and compares 28 scores with [the saved T4 reference](results/quick_check_reference.csv) using an absolute tolerance of 0.02. The first run downloads the frozen Llama model.

For a local GPU run, open [quick_check_trained_probes.ipynb](quick_check_trained_probes.ipynb) from the repository root. The [probe checkpoint](checkpoints/longfact_llama3_1_8b_linear.safetensors) contains the weights and biases from the completed 32-block experiment. The tensors are named `block_00.weight`, `block_00.bias`, and so on through block 31.

## Retrain and reproduce the full experiment

[![Open the full experiment in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a-sharonova/longfact-hallucination-probes-by-layer/blob/v1.0/longfact_hallucination_probes_by_layer.ipynb)

Open the notebook and choose **Run all**. Select a **GPU runtime** if Colab asks. The notebook uses the trained probes by default. Set `USE_TRAINED_PROBES = False` to retrain. Both settings score the held-out test set, calculate intervals, and benchmark blocks 14 and 30. Retraining can take hours.

For a local GPU run, open [longfact_hallucination_probes_by_layer.ipynb](longfact_hallucination_probes_by_layer.ipynb) from the repository root in Jupyter with Git and a PyTorch installation that exposes a supported GPU through `torch.cuda`. The notebook installs its remaining dependencies. Checkpoints and scores go to `runs/`. To resume across Colab sessions, set the `LONGFACT_RUN_DIR` environment variable to a directory on mounted Drive before starting.

## Reproduce the results on CPU

The [per-entity scores](results/test_entity_scores.parquet) contain one score for each of the 18,362 labeled spans at every decoder block. The table preserves the score values from the original experiment. `row_id` is the zero-based row in the [pinned LongFact test split](https://huggingface.co/datasets/obalcells/longfact-annotations/tree/949fd2f71b3efd403350e38539340d9d9ceefc9d/Meta-Llama-3.1-8B-Instruct). `token_start` is inclusive, `token_stop` is exclusive, and `label = 1` means unsupported or unverified.

From a checkout of [`v1.0`](https://github.com/a-sharonova/longfact-hallucination-probes-by-layer/tree/v1.0), run the following commands. The bootstrap command takes a few minutes on a typical CPU and saves fresh interval tables under `runs/bootstrap_from_scores/`. The plotting command uses the recorded tables and saves PNGs under `runs/figures/`.

```bash
python -m pip install -r requirements.txt
python -m scripts.analyze_scores
python scripts/plot_figures.py
```

For the Coca-Cola example from the blog post, use `row_id = 9`, with token span `[392, 394)` for “2018”. The saved score is **0.4323** at block 14 and **0.7363** at block 30.

## How the comparison works

Each probe sees activations from one decoder block of the same frozen model and trains on the same 8,429 LongFact and LongFact++ answers. Blocks are numbered from 0 to 31. A probe scores an annotated entity span by taking the maximum token probability within it. The held-out LongFact test set has 989 answers and 18,362 labeled spans.

The line charts show 95% pointwise intervals from 5,000 bootstrap resamples of whole answers. For the block 14 versus 30 comparison, the figures also show intervals calibrated simultaneously over all block pairs and both metrics because block 14 was selected after examining the layer results. A fresh run writes its own statistics and hardware timings. The included CSVs are the recorded values used in the post.

This extends the linear probe experiment in [Obeso et al., *Real-Time Detection of Hallucinated Entities in Long-Form Generation*](https://arxiv.org/abs/2509.03531). The notebook uses the [pinned upstream code](https://github.com/obalcells/hallucination_probes/tree/295450e2c24db7ecac1229e21783d2ebd08f9582), [LongFact annotations](https://huggingface.co/datasets/obalcells/longfact-annotations), and [LongFact++ annotations](https://huggingface.co/datasets/obalcells/longfact-augmented-annotations).

## Limitations

- The layer comparison uses one training seed and one model. The intervals capture variation across test answers.
- The dataset labels include cases where an entity could not be verified. A high probe score is a signal to check the span.
- The timing comes from 24 matched answers on a Tesla T4. Other hardware and input lengths can change the speedup.

## License

Project code is released under the [MIT License](LICENSE). The upstream model, datasets, and code are distributed by their respective authors.

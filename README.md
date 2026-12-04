# Hallucination probes on LongFact

**Aleksandra Sharonova**

I re-evaluated the released linear probe from Obeso et al. and trained a linear probe at each of the 32 decoder blocks of Llama 3.1 8B Instruct. On the LongFact test set, block 14 reached 0.842 AUROC and 54.3% recall at FPR ≤ 10%, compared with 0.849 and 57.3% at block 30. In a separate Tesla T4 benchmark on 24 matched test responses, stopping at block 14 reduced scoring time from 19.42 s to 9.61 s. The timing applies to a separate pass over already-written text.

## View the results

Open [longfact_probes.ipynb](longfact_probes.ipynb) from the checkout and run it with the default settings. It reads the saved experiment tables, shows the released-probe and layer comparisons, and generates both figures on CPU. The saved tables contain the bootstrap intervals and the measured T4 timings.

```bash
python -m pip install -r requirements.txt
jupyter lab longfact_probes.ipynb
```

For just the publication figures, run `python scripts/plot_figures.py` from the checkout. The PNGs are written to `figures/`.

In Colab, make the checkout available to the runtime (for example, extract a repository ZIP under `/content`), open the notebook, and set `REPO_ROOT` in the first code cell to that checkout. The notebook expects `results/` and `scripts/` to be next to it.

## Rerun the model experiments

The notebook includes opt-in GPU sections for the released probe, the resume smoke check, training and scoring the 32 probes, and the timing benchmark. Use a fresh NVIDIA GPU runtime with CUDA-enabled PyTorch. The GPU setup cell installs the extra Python dependencies when a GPU mode is selected. For long Colab runs, set `RUNS_ROOT` to a writable location on mounted Drive so completed checkpoints and score chunks persist across disconnects.

The frozen model runs in FP16 for the layer experiment, with FP32 probe heads on CPU. The probe training uses seed 42, a 1,536-token context and one epoch over 510 LongFact and 7,919 LongFact++ training responses. The held-out LongFact test set has 989 responses and 18,362 scored entity spans. The GPU sections regenerate model scores and timings. The figures use the saved all-layer and pairwise bootstrap summaries under `results/`.

## Files

| Path | Contents |
| --- | --- |
| `longfact_probes.ipynb` | Results and optional GPU experiment code |
| `scripts/plot_figures.py` | Generates the two figures from the stored CSV files |
| `results/released_probe_metrics.csv` | Released probe evaluated in FP16 and BF16, with the published comparison |
| `results/longfact_layer_bootstrap_intervals.csv` | Per-block test metrics and pointwise 95% bootstrap intervals |
| `results/longfact_layer_pairwise_bootstrap.csv` | Paired differences with pointwise and simultaneous 95% intervals |
| `results/longfact_t4_block14_vs30_*.csv` | Matched-sample timings and runtime savings |

## Sources

- [Obeso et al., *Real-Time Detection of Hallucinated Entities in Long-Form Generation*](https://arxiv.org/abs/2509.03531)
- [Authors' code at the pinned revision](https://github.com/obalcells/hallucination_probes/tree/295450e2c24db7ecac1229e21783d2ebd08f9582) and [released probes](https://huggingface.co/obalcells/hallucination-probes)
- [LongFact annotations](https://huggingface.co/datasets/obalcells/longfact-annotations) and [LongFact++ annotations](https://huggingface.co/datasets/obalcells/longfact-augmented-annotations)

The repository contains aggregate results. The GPU workflow fetches the versioned model, released probe, and annotation files from their upstream repositories.

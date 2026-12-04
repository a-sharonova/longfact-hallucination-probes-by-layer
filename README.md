# Hallucination detection across Llama layers

This experiment compares linear hallucination probes trained on activations from **all 32 decoder blocks** of Llama 3.1 8B Instruct. It asks how early in the model a probe can detect unsupported entities in already-written answers, and how much time an earlier probe saves in a separate scoring pass.

| LongFact test result | Block 14 | Block 30 |
| --- | ---: | ---: |
| Entity-level AUROC | 0.842 | 0.849 |
| Recall at up to 10% false positive rate | 54.3% | 57.3% |
| Scoring time on 24 matched answers, Tesla T4 | 9.61 s | 19.42 s |

Stopping at block 14 cut scoring time by 50.5% in this benchmark. Timing starts after model loading and data preparation. It measures a separate pass over completed answers. Text generation uses the full model.

## Quick check with trained probes

[![Open the quick check in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a-sharonova/longfact-hallucination-probes-by-layer/blob/main/quick_check_trained_probes.ipynb)

Open the notebook and choose **Run all**. Select a **GPU runtime** if Colab asks. The notebook fetches the project files and probe weights automatically. It loads the trained probes and checks scoring on 16 held-out LongFact answers. The first run downloads the frozen Llama model.

For a local GPU run, open [quick_check_trained_probes.ipynb](quick_check_trained_probes.ipynb) from the repository root. The [probe checkpoint](checkpoints/longfact_llama3_1_8b_linear.safetensors) contains the weights and biases from the completed 32-block experiment. The tensors are named `block_00.weight`, `block_00.bias`, and so on through block 31.

## Retrain and reproduce the full experiment

[![Open the full experiment in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a-sharonova/longfact-hallucination-probes-by-layer/blob/main/longfact_hallucination_probes_by_layer.ipynb)

Open the notebook and choose **Run all**. Select a **GPU runtime** if Colab asks. The notebook uses the trained probes by default. Clear **USE_TRAINED_PROBES** to train them again (set it to `False` when running locally). Both settings score the held-out test set, calculate intervals, and benchmark blocks 14 and 30. Retraining can take hours.

For a local GPU run, open [longfact_hallucination_probes_by_layer.ipynb](longfact_hallucination_probes_by_layer.ipynb) from the repository root in Jupyter with Git and a PyTorch installation that exposes a supported GPU through `torch.cuda`. The notebook installs its remaining dependencies. Checkpoints and scores go to `runs/`. To resume across Colab sessions, set the `LONGFACT_RUN_DIR` environment variable to a directory on mounted Drive before starting.

## Explore the recorded results

The CSVs in [`results/`](results/) contain the recorded layer metrics, pairwise comparisons and timings. You can redraw the two figures from these files on CPU.

```bash
python -m pip install -r requirements.txt
python scripts/plot_figures.py
```

## How the comparison works

Each probe sees activations from one decoder block of the same frozen model and trains on the same 8,429 LongFact and LongFact++ answers. Blocks are numbered from 0 to 31. A probe scores an annotated entity span by taking the maximum token probability within it. The held-out LongFact test set has 989 answers and 18,362 labeled spans.

The line charts show 95% pointwise intervals from 5,000 bootstrap resamples of whole answers. For the block 14 versus 30 comparison, the figures also show simultaneous intervals across block pairs because block 14 was selected after examining the layer results. A fresh run writes its own statistics and hardware timings. The included CSVs are the recorded values used in the post.

This extends the linear probe experiment in [Obeso et al., *Real-Time Detection of Hallucinated Entities in Long-Form Generation*](https://arxiv.org/abs/2509.03531). The notebook uses the [pinned upstream code](https://github.com/obalcells/hallucination_probes/tree/295450e2c24db7ecac1229e21783d2ebd08f9582), [LongFact annotations](https://huggingface.co/datasets/obalcells/longfact-annotations), and [LongFact++ annotations](https://huggingface.co/datasets/obalcells/longfact-augmented-annotations).

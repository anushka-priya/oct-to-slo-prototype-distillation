# Reproducing the experiments

## Environment and data

The training notebooks target Kaggle GPU sessions with CUDA-enabled PyTorch, torchvision, NumPy, pandas, SciPy, scikit-learn and Matplotlib. The original runs used Tesla T4 hardware. Exact GPU package versions and bitwise determinism were not recorded. The pinned [requirements](../requirements.txt) describe the Python 3.12 CPU analysis environment.

Use the [DR release](https://huggingface.co/datasets/harvardairobotics/FairVision/tree/main/DR). In each private session, attach one data_summary_dr.csv plus dataset.zip or its expanded NPZ records under /kaggle/input. Keep the official split and file names. The optional [data and compute checks](../notebooks/00-pilot/oct-slo-data-and-compute-checks.ipynb) use fsspec and remote access. They are separate from training.

| Split | Eyes | Positive |
|---|---:|---:|
| Training | 6,000 | 565 |
| Validation | 1,000 | 83 |
| Test | 3,000 | 261 |

The positive label includes severe nonproliferative and proliferative diabetic retinopathy. Mild and moderate disease, no recorded diagnosis and missing ICD entries map to the negative label. This endpoint differs from detection of any retinopathy.

## Training order

Run each notebook from the first cell in a fresh private session. The notebooks contain code only. Each row below links to an executable notebook. The seed-42 E5 and E0 runs can proceed independently.

| Order | Experiment | Extra inputs besides the DR release |
|---|---|---|
| 1 | [E5 · OCT teacher and data audit](../notebooks/01-training/oct-slo-e5-seed-42-oct-teacher.ipynb) | None |
| 1 | [E0 · SLO labels](../notebooks/01-training/oct-slo-e0-seed-42-labels.ipynb) | None |
| 2 | [E1 · OCT logits](../notebooks/01-training/oct-slo-e1-seed-42-oct-logits.ipynb) | E5 targets only |
| 2 | [E2 · OCT prototypes](../notebooks/01-training/oct-slo-e2-seed-42-oct-prototypes.ipynb) | E5 targets only |
| 2 | [E3 · Both OCT signals](../notebooks/01-training/oct-slo-e3-seed-42-oct-combined.ipynb) | E5 targets only |
| 2 | [E4 · Both SLO signals](../notebooks/01-training/oct-slo-e4-seed-42-slo-combined.ipynb) | E0 targets only |
| 3 | [E0–E4 · Seeds 43 and 44](../notebooks/02-replication/oct-slo-e0-e4-seeds-43-44.ipynb) | E5 and E0 targets |
| 3 | [E0–E4 · Seeds 45 and 46](../notebooks/02-replication/oct-slo-e0-e4-seeds-45-46.ipynb) | E5 and E0 targets |
| 4 | [All checkpoints · Calibration and test](../notebooks/03-evaluation/oct-slo-e0-e5-seeds-42-46-test.ipynb) | The 26 selected run folders described below |

1. Review the E5 audit for incorrect labels, duplicate records and shape mismatches. Keep each teacher's training_targets.pt in a separate input folder named e5results or e0results. If Kaggle expands a target file, preserve the training_targets directory containing data.pkl and the tensor files. Use only your own trusted outputs.
2. Run E1–E4 with the corresponding targets. Both teachers stay fixed at seed 42 for all runs. Replication requires both target folders. Each replication notebook trains ten students. Existing latest.pt files can trigger resumption, so keep unrelated outputs out of the working directory.
3. Preserve the internal run directory names, for example E3_seed44. Each folder must contain best.pt, validation_best.csv and epoch_01.csv through epoch_10.csv. Collect E0–E4 for seeds 42–46 and E5 for seed 42. Attach exactly one copy of each folder to the evaluation session. Omit caches, training targets and latest.pt from this input.
4. Run the evaluation notebook once the set of checkpoints is fixed. It fits new validation settings before scoring the test eyes and writes oct-slo-private-scores.zip. Keep this archive private.

## Model and selection rules

Pixels are divided by 255. Students use a single-channel ResNet-18 trained from scratch on 200 × 200 SLO images. E5 uses 128 × 200 × 200 OCT volumes and three residual stages with widths 8, 16 and 32. Training uses AdamW at 0.001 for ten epochs with batches of 32 SLO images or two OCT volumes. Within a seed, students use matched initialization and mini-batch order.

Weighted cross-entropy uses 6,000 divided by twice the class count as each class weight. The batch loss divides the weighted sum by batch size. Logit transfer uses the teacher-to-student KL divergence with temperature 2 and multiplier 4. Prototype matching sums squared differences between two class cosine similarities for each eye. Teacher centers are class means of training embeddings. Student centers start with the first available class mean and update with momentum 0.9. Matching starts once both centers exist.

The earliest maximum validation AUROC selects the checkpoint. Each selected model has its own scalar temperature fitted by validation log loss over log temperature in [−8, 8]. This calibration temperature is separate from the training temperature. The decision threshold is the 826th ascending negative validation logit gap among 917 negatives. A positive prediction requires a gap strictly greater than the threshold.

## Recompute from private scores

Unpack the evaluation archive outside the repository. With Python 3.12, run these commands from the repository root, replacing the example directory with the extracted folder.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/recompute.py /path/to/private-scores
```

The script checks calibration fits, validation and test separation, matching eye labels, score transformations, thresholds and epoch selection. It writes tables into the private folder's analysis subdirectory. Keep these outputs private, including fine-grained risk curves and calibration bins.

The bootstrap samples positive and negative test eyes separately with replacement. It uses 2,000 shared draws with random seed 417, computes each matched contrast within each seed, averages across seeds for each draw and takes the 2.5th and 97.5th percentiles. This varies test eyes while holding checkpoints fixed. The reported seed SD separately describes variation in training.

## Study history

The first evaluation used seeds 42–44. After reviewing those results, two additional seeds were run under the same protocol. All five contribute equally to the reported estimates. The same test cohort was reused. The released workflow consolidates the two original evaluation batches into one test notebook for new runs and fits validation settings from scratch. New training can produce different scores. The archived five-seed estimates are in [results](../results/README.md).

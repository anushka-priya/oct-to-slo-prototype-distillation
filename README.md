# OCT-to-SLO prototype distillation

**Extending Prototype Knowledge Distillation to OCT-to-Fundus Learning for Diabetic Retinopathy**  
Anushka Priya · Manipal Institute of Technology · AAAI 2027 Undergraduate Consortium

Can a classifier learn from the rich information in an optical coherence tomography (OCT) scan when it will only receive a scanning laser ophthalmoscopy (SLO) image at inference? This repository contains the training notebooks, evaluation code and aggregate results for a paired-eye study of vision-threatening diabetic retinopathy.

The student learns from the OCT teacher's predictions, the similarity of each eye to class prototypes, or both. A second teacher trained on SLO images helps separate the effect of the teacher's input modality from the effect of distillation itself.

[Reproduction guide](docs/reproduction.md) · [Experiment notebooks](notebooks) · [Results and definitions](results/README.md) · [Analysis code](analysis)

## Reproduce the paper tables

From the repository root, run the following command with Python 3.12. It uses the standard library and the included aggregate CSVs. No GPU or dataset access is needed.

```bash
python analysis/check_results.py
```

The script prints both paper tables, checks the means and paired differences, and checks the available epoch histories. Recomputing confidence intervals requires private predictions. See the [score-level workflow](docs/reproduction.md#recompute-from-private-scores).

## Test results

The DR split contains 6,000 training, 1,000 validation and 3,000 test eyes. The five SLO conditions each use the same five seeds (42–46). E5 is a single OCT reference. Each model was evaluated on the same 3,000 eyes, including 261 positives.

| ID | Training signal | Test input | AUROC | Average precision | Sensitivity | Specificity |
|:---|:---|:---|---:|---:|---:|---:|
| E0 | Labels | SLO | 0.6550 | 0.1505 | 25.6% | 89.5% |
| E1 | Labels + OCT logits | SLO | 0.6855 | 0.1759 | 25.7% | 90.1% |
| E2 | Labels + OCT prototypes | SLO | 0.6713 | 0.1682 | 25.6% | 90.0% |
| E3 | Labels + both OCT signals | SLO | **0.6946** | **0.1865** | 26.8% | 90.6% |
| E4 | Labels + both SLO signals | SLO | 0.6821 | 0.1733 | 26.2% | 90.4% |
| E5 | Labels, OCT teacher | OCT | 0.9245 | 0.6387 | 84.3% | 87.8% |

### What the comparisons show

- **H1 · Prototype transfer.** Adding prototype matching to OCT logit distillation improved AUROC in four of five runs. The mean difference was +0.0091 (paired 95% CI −0.0024 to +0.0210).
- **H2 · Teacher modality.** With both losses, the OCT teacher led the SLO teacher by 0.0125 mean student AUROC (95% CI −0.0024 to +0.0282). Teacher architecture and performance also differed. 
- **H3 · Calibration and subgroups.** Mean expected calibration error after temperature scaling fell from 0.402 for E0 to 0.146 for E3. E1 had the lowest student error at 0.095. The two subgroup gap intervals included zero.

E3 exceeded E0 on every seed, with a mean AUROC gain of 0.0397. At the validation-selected thresholds, E3 detected about one in four positive eyes.

## Data and attribution

Obtain the DR subset from the [official Harvard-FairVision dataset](https://huggingface.co/datasets/harvardairobotics/FairVision) .

The study adapts [ProtoKD](https://arxiv.org/abs/2303.09830) to retinal classification.

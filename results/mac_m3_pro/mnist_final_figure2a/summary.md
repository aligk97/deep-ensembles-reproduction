# MNIST classification · Figure 2(a)

All four methods used the official 60,000 training images and the same clean 10,000 test images. The validation-based OAT study fixed the settings before these comparisons. Each point summarizes the three outer seeds 42, 123 and 2026. Intervals are sample standard deviations.

## Clean test results

| Method | M | Accuracy (%) | Error (%) | NLL | Brier (/10) | Train (s) | Predict (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ensemble | 1 | 98.32 ± 0.21 | 1.68 ± 0.21 | 0.07530 ± 0.01156 | 0.002821 ± 0.000298 | 93.9 ± 1.2 | 0.267 ± 0.002 |
| Ensemble | 3 | 98.62 ± 0.03 | 1.38 ± 0.03 | 0.04388 ± 0.00194 | 0.002032 ± 0.000063 | 279.2 ± 1.4 | 0.829 ± 0.047 |
| Ensemble | 5 | 98.74 ± 0.03 | 1.26 ± 0.03 | 0.03911 ± 0.00137 | 0.001904 ± 0.000045 | 465.8 ± 1.8 | 1.361 ± 0.045 |
| Ensemble + R | 1 | 98.23 ± 0.11 | 1.77 ± 0.11 | 0.07161 ± 0.00170 | 0.002849 ± 0.000180 | 105.3 ± 1.7 | 0.259 ± 0.001 |
| Ensemble + R | 3 | 98.67 ± 0.04 | 1.33 ± 0.04 | 0.04477 ± 0.00215 | 0.002068 ± 0.000020 | 313.6 ± 3.9 | 0.775 ± 0.001 |
| Ensemble + R | 5 | 98.73 ± 0.01 | 1.27 ± 0.01 | 0.04011 ± 0.00187 | 0.001916 ± 0.000012 | 522.7 ± 6.4 | 1.294 ± 0.003 |
| Ensemble + AT | 1 | 98.59 ± 0.08 | 1.41 ± 0.08 | 0.05179 ± 0.00445 | 0.002246 ± 0.000168 | 113.5 ± 0.4 | 0.261 ± 0.001 |
| Ensemble + AT | 3 | 98.82 ± 0.02 | 1.18 ± 0.02 | 0.03714 ± 0.00259 | 0.001796 ± 0.000114 | 340.4 ± 1.5 | 0.778 ± 0.002 |
| Ensemble + AT | 5 | 98.87 ± 0.03 | 1.13 ± 0.03 | 0.03440 ± 0.00229 | 0.001693 ± 0.000095 | 566.8 ± 1.6 | 1.294 ± 0.003 |
| MC Dropout | 1 | 98.00 ± 0.06 | 2.00 ± 0.06 | 0.07574 ± 0.00488 | 0.003135 ± 0.000111 | 81.3 ± 0.1 | 0.288 ± 0.001 |
| MC Dropout | 3 | 98.27 ± 0.06 | 1.73 ± 0.06 | 0.06058 ± 0.00581 | 0.002701 ± 0.000169 | 81.3 ± 0.1 | 0.864 ± 0.005 |
| MC Dropout | 5 | 98.32 ± 0.05 | 1.68 ± 0.05 | 0.05779 ± 0.00467 | 0.002598 ± 0.000128 | 81.3 ± 0.1 | 1.441 ± 0.010 |

## Effect of increasing the prediction count

Each cell counts seeds with a strictly lower score for the larger prefix. A score of 3/3 means improvement for every paired seed.

| Method | Prefixes | Lower error | Lower NLL | Lower Brier |
|---|---|---:|---:|---:|
| Ensemble | 1 → 3 | 3/3 | 3/3 | 3/3 |
| Ensemble | 3 → 5 | 3/3 | 3/3 | 3/3 |
| Ensemble | 1 → 5 | 3/3 | 3/3 | 3/3 |
| Ensemble + R | 1 → 3 | 3/3 | 3/3 | 3/3 |
| Ensemble + R | 3 → 5 | 3/3 | 3/3 | 3/3 |
| Ensemble + R | 1 → 5 | 3/3 | 3/3 | 3/3 |
| Ensemble + AT | 1 → 3 | 3/3 | 3/3 | 3/3 |
| Ensemble + AT | 3 → 5 | 3/3 | 3/3 | 3/3 |
| Ensemble + AT | 1 → 5 | 3/3 | 3/3 | 3/3 |
| MC Dropout | 1 → 3 | 3/3 | 3/3 | 3/3 |
| MC Dropout | 3 → 5 | 3/3 | 3/3 | 3/3 |
| MC Dropout | 1 → 5 | 3/3 | 3/3 | 3/3 |

## Paired method comparisons

Each cell gives the first method minus the second in the three-seed mean, followed by the number of seeds where the first method scored lower. Error differences are percentage points. NLL and Brier differences are absolute.

| First versus second | M | Error Δ (wins) | NLL Δ (wins) | Brier Δ (wins) |
|---|---:|---:|---:|---:|
| Ensemble + AT vs Ensemble | 1 | -0.273333 (3/3) | -0.023506 (3/3) | -0.000575 (3/3) |
| Ensemble + AT vs Ensemble | 3 | -0.203333 (3/3) | -0.006747 (3/3) | -0.000237 (3/3) |
| Ensemble + AT vs Ensemble | 5 | -0.133333 (3/3) | -0.004715 (3/3) | -0.000211 (3/3) |
| Ensemble + R vs Ensemble | 1 | +0.083333 (2/3) | -0.003682 (2/3) | +0.000028 (2/3) |
| Ensemble + R vs Ensemble | 3 | -0.056667 (3/3) | +0.000881 (1/3) | +0.000036 (0/3) |
| Ensemble + R vs Ensemble | 5 | +0.003333 (1/3) | +0.000998 (1/3) | +0.000012 (1/3) |
| Ensemble + AT vs Ensemble + R | 1 | -0.356667 (3/3) | -0.019824 (3/3) | -0.000603 (3/3) |
| Ensemble + AT vs Ensemble + R | 3 | -0.146667 (3/3) | -0.007628 (3/3) | -0.000273 (3/3) |
| Ensemble + AT vs Ensemble + R | 5 | -0.136667 (3/3) | -0.005713 (3/3) | -0.000222 (3/3) |
| Ensemble vs MC Dropout | 1 | -0.320000 (3/3) | -0.000442 (2/3) | -0.000314 (2/3) |
| Ensemble vs MC Dropout | 3 | -0.350000 (3/3) | -0.016691 (3/3) | -0.000669 (3/3) |
| Ensemble vs MC Dropout | 5 | -0.416667 (3/3) | -0.018678 (3/3) | -0.000694 (3/3) |
| Ensemble + AT vs MC Dropout | 1 | -0.593333 (3/3) | -0.023949 (3/3) | -0.000889 (3/3) |
| Ensemble + AT vs MC Dropout | 3 | -0.553333 (3/3) | -0.023437 (3/3) | -0.000905 (3/3) |
| Ensemble + AT vs MC Dropout | 5 | -0.550000 (3/3) | -0.023394 (3/3) | -0.000904 (3/3) |
| Ensemble + R vs MC Dropout | 1 | -0.236667 (3/3) | -0.004124 (3/3) | -0.000286 (3/3) |
| Ensemble + R vs MC Dropout | 3 | -0.406667 (3/3) | -0.015810 (3/3) | -0.000633 (3/3) |
| Ensemble + R vs MC Dropout | 5 | -0.413333 (3/3) | -0.017681 (3/3) | -0.000682 (3/3) |

## Measured findings

In 12/12 method–seed combinations, every error metric decreased successively at M=1, 3 and 5. Ensemble + AT achieved the lowest five-prediction mean NLL (0.03440). FGSM improved all three scores in 18/18 paired comparisons against the standard and random ensembles across seeds and sizes.

At M=5, FGSM changed error by -0.133 percentage points and NLL by -12.1% relative to standard. The corresponding relative NLL change for random signs was +2.6%. A five-member FGSM ensemble used 1.22× the cumulative training time of standard. MC Dropout required one model per seed, using 0.17× its training time.

At M=1 the standard model had lower NLL than MC Dropout for 2/3 seeds. The mean NLL differences (standard minus dropout) were -0.00044 at M=1 and -0.01868 at M=5. Seed-level reversals matter when interpreting small differences between those methods.

## Protocol and interpretation

The original Figure 2(a) reports gains from larger ensembles and adversarial training, compares gradient-directed versus random signs, and reports an advantage over MC Dropout. The paired tables show exactly where those directional findings held in this run. The limited number of seeds and the shared finite test set constrain statistical conclusions. [Lakshminarayanan et al., Algorithm 1 and §3.4](https://arxiv.org/pdf/1612.01474)

The model is 784 → 200 → 200 → 200 → 10 with Linear → BatchNorm → ReLU hidden blocks. The optimizer is Adam with fixed LR 0.001, betas (0.9, 0.999), epsilon 1e-8 and zero weight decay. Each model trained for 20 epochs with batch size 100. The paper gives a general LR of 0.1 and no MNIST-specific epoch count. Our range ends at five members or passes. Figure 2(a) extends to 15.

In the earlier local OAT analysis, three-seed M=5 validation NLL was 0.04448 at LR 0.001 and 0.06356 at LR 0.1. Batch 64 reduced validation NLL to 0.04397 while increasing mean training time from 251 to 379 seconds. Among the four durations, 20 epochs had the lowest mean validation error and NLL. Weight decay 1e-5 and 1e-4 both increased mean NLL relative to zero. [Validation measurements](../metrics/mnist/phase3_oat/678c8f4612b74a8f7b4f49ce/reports/combined/mean_std.csv)

Both perturbation methods sum clean and perturbed cross-entropies and update BatchNorm once per forward on each batch. We use a scalar epsilon of 0.01 from the global [0,1] input range and clip both variants to that range. The paper describes feature-wise training-data ranges. FGSM differentiates the clean loss w.r.t. the input and detaches the perturbation. Random training samples an independent sign per pixel. Each perturbed method therefore processes two versions of every image per update. FGSM also computes an input gradient.

MC Dropout trains one model per seed with p=0.1 after each hidden ReLU. At test time, only Dropout is active and BatchNorm statistics are frozen. Its five stochastic passes form nested prefixes, using inference seed outer_seed + 2000000000. The ensemble members have independent initialization and shuffle streams and see all training images. We average class probabilities in log space. NLL uses the true-class mixture probability. Brier is normalized by ten classes.

Training times sum the measured epoch durations of models required for each prefix, including previous compatible epochs for the standard method. Inference times cover sequential prediction passes including data loading, model forward and transfer of log probabilities. They exclude checkpoint I/O and final score aggregation. Single-run inference timings are sensitive to hardware load. MC reuses one training cost at every M.

## Reproduction and artifacts

From the repository root on the M3 Pro:

`python3 -u -m src.mnist.run_figure2a --device mps --results-dir results/mac_m3_pro`

Repeat the command to resume. Use `--evaluate-only` to score compatible final checkpoints. In a clean Colab or Kaggle GPU checkout with matching torch/torchvision, run `python -m src.mnist.run_figure2a --device cuda --download`. This trains fresh CUDA models when compatible CUDA checkpoints are absent. GPU runtime differences can change results.

[Per-seed metrics](per_seed.csv) · [Aggregates](mean_std.csv) · [Configuration](config.json) · [Figure 2(a)](figures/figure2a.pdf) · [Histories](histories/) · [Model checkpoints](checkpoints/)

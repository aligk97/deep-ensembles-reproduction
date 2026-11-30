# Learning rate and the entropy mode on unseen letters

## Question and controlled comparison

Section 3.5 of the original study describes a slightly faster increase in the entropy mode for adversarial ensembles on unseen classes. Section 3.1 gives a general fixed Adam rate of 0.1 and feature-wise perturbation ranges. Section 3.4 uses a three-hidden-layer, 200-unit MNIST MLP with BatchNorm and ReLU. The published histograms display M=1,5,10. Our previous 48-bin result at 0.001 motivated this study. [Original paper](https://arxiv.org/pdf/1612.01474)

All 30 new members trained from their paired initializations at a fixed rate of 0.1 for 20 full epochs on 60,000 MNIST training images. Each method used five members per seed (42, 123, 2026). Ordered prefixes use arithmetic means of probabilities. Adam settings, batch size 100, global FGSM epsilon 0.01, clipping and summed clean/adversarial loss follow the previous experiment. All 15 continued standard baseline members have audited 10-epoch source hashes, matching histories, Adam steps and saved CPU, GPU and shuffle RNG states. The continuation path restores those states. Final shuffle states and initial-weight digests match member by member across rates.

## Primary mode and estimator sensitivity

| Method | LR | Mode M=1 | Mode M=3 | Mode M=5 | Shift 1→5 |
|---|---|---|---|---|---|
| Standard | 0.001 | 0.0000 | 0.6236 | 0.6716 | +0.6716 |
| Standard | 0.1 | 0.0000 | 0.6236 | 1.2952 | +1.2952 |
| Ensemble + AT | 0.001 | 0.0000 | 0.0000 | 0.0000 | +0.0000 |
| Ensemble + AT | 0.1 | 0.0000 | 0.0000 | 1.0554 | +1.0554 |

Modes above use the lower edge of the highest of 48 common entropy bins in the equal-weight average of the three seed densities. Values are nats. Positive relative shifts below mean that AT moved farther to the right than standard. The last column is the method-by-rate interaction for this modal shift.

| Estimator | Relative shift at 0.001 | Relative shift at 0.1 | Interaction |
|---|---|---|---|
| hist128 | +0.0000 | -1.0434 | -1.0434 |
| hist24 | +0.0959 | +0.0959 | +0.0000 |
| hist48 | -0.6716 | -0.2399 | +0.4317 |
| hist96 | +0.0000 | -1.3192 | -1.3192 |
| reflected Scott | +0.0349 | +0.0540 | +0.0191 |
| reflected Scott x0.5 | +0.0000 | +0.0315 | +0.0315 |
| reflected Scott x2 | -0.0067 | +0.0843 | +0.0911 |
| reflected Silverman | +0.0337 | +0.0573 | +0.0236 |
| uncorrected Scott | +0.0157 | +0.0315 | +0.0157 |
| uncorrected Scott x0.5 | +0.0090 | +0.0214 | +0.0124 |
| uncorrected Scott x2 | -0.0438 | +0.0371 | +0.0810 |
| uncorrected Silverman | +0.0135 | +0.0349 | +0.0214 |

At LR 0.001, 6 of 12 predefined estimators gave a larger AT shift, 3 an equal shift and 3 a smaller shift. At M=5, the two highest AT bins had lower edges 0.000 and 1.055 nats with densities 1.250 and 1.161 per nat. At LR 0.1, 9 of 12 predefined estimators gave a larger AT shift, 0 an equal shift and 3 a smaller shift. At M=5, the two highest AT bins had lower edges 1.055 and 1.103 nats with densities 1.005 and 0.930 per nat.

Primary relative shifts computed within each individual seed:

| LR | 42 | 123 | 2026 |
|---|---|---|---|
| 0.001 | -0.4797 | +0.6716 | -0.6716 |
| 0.1 | +0.0000 | -0.2399 | -0.3838 |

At 0.1 the aggregate primary mode moved slower under AT. Faster AT movement appeared in 0/3 paired seeds. Averaging modes and taking the mode of averaged densities can give different answers. The paired seed and average-density CSVs include both increments (1→3 and 3→5) and the total.

## MNIST classification, five members

| Method | LR | Error (%) | NLL | Brier / class |
|---|---|---|---|---|
| Standard | 0.001 | 1.263 ± 0.025 | 0.0391 ± 0.0014 | 0.001904 ± 0.000045 |
| Standard | 0.1 | 1.367 ± 0.055 | 0.0484 ± 0.0026 | 0.002188 ± 0.000112 |
| Ensemble + AT | 0.001 | 1.130 ± 0.026 | 0.0344 ± 0.0023 | 0.001693 ± 0.000095 |
| Ensemble + AT | 0.1 | 1.133 ± 0.084 | 0.0384 ± 0.0014 | 0.001783 ± 0.000077 |

## Predictive entropy and OOD detection, five members

| Method | LR | ID mean H | OOD mean H | OOD–ID gap | AUROC | AUPR-Out | FPR95 |
|---|---|---|---|---|---|---|---|
| Standard | 0.001 | 0.0354 ± 0.0013 | 0.8026 ± 0.0551 | 0.7672 ± 0.0562 | 0.9673 ± 0.0172 | 0.9800 ± 0.0083 | 0.1357 ± 0.1023 |
| Standard | 0.1 | 0.0558 ± 0.0016 | 0.9550 ± 0.0427 | 0.8992 ± 0.0437 | 0.9649 ± 0.0104 | 0.9765 ± 0.0055 | 0.1084 ± 0.0619 |
| Ensemble + AT | 0.001 | 0.0337 ± 0.0016 | 0.8210 ± 0.0543 | 0.7872 ± 0.0530 | 0.9753 ± 0.0056 | 0.9841 ± 0.0031 | 0.0982 ± 0.0269 |
| Ensemble + AT | 0.1 | 0.0521 ± 0.0041 | 1.0100 ± 0.0202 | 0.9579 ± 0.0167 | 0.9750 ± 0.0011 | 0.9837 ± 0.0008 | 0.0959 ± 0.0035 |

Entries are means ± sample SD over outer seeds. The entropy gap is the OOD mean minus the ID mean; the mode localizes a density peak. AUROC measures the ranking of individual letters above digits by entropy. NotMNIST is positive; lower FPR95, classification error, NLL and Brier are favorable. Higher AUROC and AUPR-Out are favorable.

Mean within-seed changes when raising the rate, M=5:

| Method | Error (pp) | NLL | Brier / class | OOD mean H (nats) | Entropy AUROC |
|---|---|---|---|---|---|
| Standard | +0.103333 | +0.009307 | +0.000283 | +0.152376 | -0.002474 |
| Ensemble + AT | +0.003333 | +0.004019 | +0.000090 | +0.189064 | -0.000278 |

Paired changes across ensemble sizes. Standard (M=1, 3, 5 respectively): error (pp) +0.6067, +0.1100, +0.1033; AUROC -0.1699, -0.0109, -0.0025. Ensemble + AT (M=1, 3, 5 respectively): error (pp) +0.2400, +0.0067, +0.0033; AUROC -0.0327, -0.0008, -0.0003.

At M=5 the rate-induced change in the AT advantage (AT minus standard) was +0.00220 AUROC (paired SD 0.02763) and +0.03669 nats for mean OOD entropy (paired SD 0.15716). Across seeds 42, 123, 2026, the M=5 AUROC changes were Standard -0.02093, +0.02030, -0.00679; Ensemble + AT +0.00505, -0.00781, +0.00193.

## Interpretation and limitations

Raising the rate to 0.1 does not recover the paper’s faster AT shift for the primary histogram. The baseline contrast alone changes sign across histogram and KDE specifications. The tables identify how much of the observation depends on the estimator, including the boundary treatment near zero. Three outer seeds describe repeatability with the fixed images. They provide limited evidence for generalization to other seeds or OOD populations. The scalar epsilon, chosen epoch budget, software stack, maximum ensemble size and NotMNIST archive also limit attribution of differences from the paper. No test or OOD score was used for training or tuning.

See phase_a.md for estimator details. Figures A–G, raw per-example arrays, timing, per-seed results, differences and interactions accompany this report.

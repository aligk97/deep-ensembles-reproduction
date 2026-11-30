# Uncertainty on known digits and unseen letters

The 48 existing Figure 2(a) networks were evaluated on 10,000 clean MNIST test digits and 18,724 NotMNIST small glyphs. All inferences used Apple M3 Pro. Prediction passes took 47.1 s in total. Model fitting and parameter selection were completed previously.

![Mean entropy densities](figures/figure3a.png)

For each image we compute H(p) = −Σₖ pₖ ln(pₖ) after averaging the class probabilities of M members or stochastic passes. Entropy ranges from 0 to ln(10) nats. Disagreement is the predictive entropy minus the mean of the individual entropies. Every panel averages three separately normalized seed histograms (48 common bins, no smoothing). Each row has a shared vertical scale.

## Five-member or five-pass results

| Method | ID entropy | OOD entropy | Gap (nats) | Entropy AUROC | AUPR-Out | FPR95 |
|---|---:|---:|---:|---:|---:|---:|
| Ensemble | 0.0354 ± 0.0013 | 0.8026 ± 0.0551 | 0.7672 ± 0.0562 | 0.9673 ± 0.0172 | 0.9800 ± 0.0083 | 0.1357 ± 0.1023 |
| Ensemble + R | 0.0359 ± 0.0005 | 0.8372 ± 0.0853 | 0.8013 ± 0.0850 | 0.9709 ± 0.0093 | 0.9822 ± 0.0052 | 0.1145 ± 0.0411 |
| Ensemble + AT | 0.0337 ± 0.0016 | 0.8210 ± 0.0543 | 0.7872 ± 0.0530 | 0.9753 ± 0.0056 | 0.9841 ± 0.0031 | 0.0982 ± 0.0269 |
| MC Dropout | 0.0378 ± 0.0009 | 0.4413 ± 0.0473 | 0.4035 ± 0.0473 | 0.8299 ± 0.0334 | 0.9097 ± 0.0165 | 0.9214 ± 0.0775 |

These are means ± sample SD across three outer seeds. Across-image SDs are recorded separately. NotMNIST is positive (65.186% prevalence). AUPR-Out is average precision. FPR95 is the first observed ID false-positive rate reaching at least 95% OOD recall, with tied scores grouped. We also report all three detection metrics using 1−MSP. These rankings use individual images. The detection statistics supplement the paper's density visualization.

## Paired evidence

Mean OOD entropy exceeded mean ID entropy in 36/36 method–size–seed comparisons. Gap measures a difference in means, whereas detection metrics also depend on distribution overlap.

| Method | OOD entropy M=1 → 3 → 5 | Seeds increasing at both steps | Entropy AUROC M=1 → 3 → 5 |
|---|---|---:|---|
| Ensemble | 0.1968 → 0.6869 → 0.8026 | 3/3 | 0.8267 → 0.9518 → 0.9673 |
| Ensemble + R | 0.2018 → 0.7239 → 0.8372 | 3/3 | 0.8202 → 0.9561 → 0.9709 |
| Ensemble + AT | 0.4040 → 0.7421 → 0.8210 | 3/3 | 0.9401 → 0.9699 → 0.9753 |
| MC Dropout | 0.1612 → 0.3831 → 0.4413 | 3/3 | 0.6627 → 0.7921 → 0.8299 |

For entropy AUROC at M=5, the following paired differences use identical images for both methods.

- Ensemble minus MC Dropout: +0.1374 mean AUROC, positive in 3/3 seeds.
- Ensemble + AT minus Ensemble: +0.0079 mean AUROC, positive in 1/3 seeds.
- Ensemble + AT minus Ensemble + R: +0.0043 mean AUROC, positive in 2/3 seeds.
- Ensemble + R minus Ensemble: +0.0036 mean AUROC, positive in 2/3 seeds.

With five MC passes, 35.48% of letters on average had entropy below 0.1 nats. The highest mean-density bin was [0.000, 0.048] nats. The five-member standard ensemble assigned entropy below 0.1 to 8.33% of letters.

For the five-member standard ensemble, B, E, C had the lowest mean entropies. The lowest, B, had H=0.662 nats and 12.5% below 0.1. Its most frequent predicted digits by seed were [5, 5, 5]. These are digit predictions on glyphs, not letter-class accuracy. The examples panel shows the lowest and highest three entropies on each dataset under the same model, breaking ties by manifest order.

## Comparison with Figure 3(a)

The mean letter entropy gain from one to five members was 0.606 nats for the standard ensemble and 0.280 for dropout. The faster growth for the standard ensemble and the near-zero dropout mode reproduce the paper's qualitative observations in this M3 Pro experiment. Random perturbation had the largest five-member mean gap, while FGSM had the highest mean entropy AUROC. The highest-density OOD bins started at 0.000, 0.624, 0.672 nats for standard and 0.000, 0.000, 0.000 for FGSM at M=1, 3, 5. With these bins the faster FGSM modal shift described in the paper was not reproduced. A low boundary peak can coexist with substantial mass at higher entropies.

Consistency with the previous classification run: maximum absolute discrepancies across the 36 ID comparisons were 0 in accuracy, 9.02e-17 in NLL and 9.76e-17 in Brier score. Only the MNIST digits have classification targets for these checks.

## Reference protocol and limitations

Section 3.5 compares MNIST digits with unseen letters and reports that ensemble entropy grows faster than MC Dropout entropy on unfamiliar inputs, with some highly confident dropout predictions. It also discusses the entropy mode for adversarial training. We use M=1,3,5 (the original used 1,5,10), our validation-selected 20-epoch MLPs and the small NotMNIST archive. A shared-bin histogram is sensitive to bin width; the sign and magnitude of a change in the mode can differ from those of the mean. Three seeds and one semantic shift limit generalization. Entropy combines several sources of uncertainty. [Original paper, §3.5 and Figure 3(a)](https://arxiv.org/pdf/1612.01474)

The archive contained 18,726 files, with 2 skipped. All decoded glyphs were kept. Both datasets use 28×28 grayscale, float32 in [0,1], with no extra normalization, inversion, augmentation or perturbation. Letter annotations serve only diagnostics. [Bulatov’s dataset](https://yaroslavvb.blogspot.com/2011/09/notmnist-dataset.html) · [Verified distribution](https://zenodo.org/records/8274268)

## Reproduction

From the repository root, place the archive at data/notMNIST_small.zip and use:

```bash
curl -fL https://zenodo.org/records/8274268/files/notMNIST_small.zip -o data/notMNIST_small.zip
python3 -m src.mnist.run_figure3a --device mps --final results/mac_m3_pro/mnist_final_figure2a --output results/mac_m3_pro/mnist_notmnist_figure3a
python3 -m src.mnist.run_figure3a --report-only --output results/mac_m3_pro/mnist_notmnist_figure3a
```

An existing archive can be supplied with --archive. For CUDA or CPU change --device and supply the final checkpoint directory, config.json, per_seed.csv and the local torchvision MNIST test data. Scores store M=1,3,5 rows and columns in dataset manifest order. The saved tables, histogram densities and diagnostic pixels suffice to regenerate all figures offline.

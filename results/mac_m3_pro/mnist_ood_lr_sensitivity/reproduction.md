# Reproduction

Run from the repository root with the project Python environment, the original results tree and both local datasets present. On the original Mac, use the following commands in order.

```sh
python3 -m src.mnist.ood_lr_audit
python3 -m src.mnist.lr_density
python3 -m pytest -q src/mnist/tests > results/mac_m3_pro/mnist_ood_lr_sensitivity/correctness_tests.txt
python3 -u -m src.mnist.run_ood_lr train --device mps
python3 -u -m src.mnist.run_ood_lr evaluate --device mps
python3 -m src.mnist.ood_lr_report
python3 -m src.mnist.ood_lr_summary
python3 -m src.mnist.ood_lr_report --export
```

The audit snapshots existing results and Git status once. Reuse this environment and output path to resume a partial run. The training entry point reads only compatible checkpoints within its own experiment, restores Adam, CPU, accelerator and data-loader state, and checks member identities against the baseline. Rerun the training command to resume after interruption. For a fresh run on another backend, use an independent checkout with the baseline artifacts and choose `--device auto`, `cuda` or `cpu`. The controlled run reported here uses MPS.

The ZIP includes the study modules under `source/` for use with the original repository's `src/mnist` package. Local weights are indexed by `checkpoint_manifest.csv`. The manifest uses zero-based member indices and one-based checkpoint filenames. Each raw NPZ contains arrays indexed by prefix (1, 3, 5) and then by the baseline dataset ordering. The probability-derived scores are entropy (nats), maximum probability, disagreement and predicted digit. Model disagreement is the entropy of the probability mixture minus the average member entropy. The baseline includes random perturbation and MC dropout for phase A only.

Tables suffixed `new` use LR 0.1. Combined per-seed and mean/SD tables include both rates. Paired effects use high minus low rate, and interactions use the paired effect for AT minus that for standard. Histogram modes use the lower edge of each winning bin. Corrected KDE is primary among the bandwidth analyses. The KDE mode lies on a common grid with spacing ln(10)/2048. For an aggregate mode, average normalized seed densities pointwise before taking the maximum. Mean and sample SD of seed-specific modes are supplied separately. The directory `audit/` records protocols, artifact identities and a direct Gaussian-kernel numerical check. Time values are seconds. Per-member and per-pass durations are available without double-counting overlapping prefixes.

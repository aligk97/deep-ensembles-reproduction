# Hyperparameter Sensitivity Analysis

Validation metrics use the fixed 54,000/6,000 partition. Error differences are percentage points.
Error bars are sample standard deviations over outer seeds 42, 123 and 2026.
Times sum training seconds for the members in each prefix.

## Adam weight decay

Measured values: [0.0, 1e-05, 0.0001].
Lowest measured M=5 validation NLL: 0.04448 at weight_decay=0.0; error 1.383%, Brier 0.002158, mean training time 250.8 s.
Paired with the OAT reference, its mean NLL difference is +0.00000, mean error difference +0.000 percentage points, and mean Brier difference +0.000000. NLL is strictly lower for 0/3 seeds.
Highest measured M=5 accuracy: 0.9862 at weight_decay=0.0. Shortest mean five-member training time: 250.8 s at weight_decay=0.0.
Five members give lower mean NLL than one member at 3/3 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

OAT describes local one-factor changes. Interactions and global optimality remain untested.

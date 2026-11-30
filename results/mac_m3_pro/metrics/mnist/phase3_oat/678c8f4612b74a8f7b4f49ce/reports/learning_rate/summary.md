# Hyperparameter Sensitivity Analysis

Validation metrics use the fixed 54,000/6,000 partition. Error differences are percentage points.
Error bars are sample standard deviations over outer seeds 42, 123 and 2026.
Times sum training seconds for the members in each prefix.

## Adam learning rate

Measured values: [0.0003, 0.001, 0.003, 0.01, 0.1].
Lowest measured M=5 validation NLL: 0.04448 at learning_rate=0.001; error 1.383%, Brier 0.002158, mean training time 250.8 s.
Paired with the OAT reference, its mean NLL difference is +0.00000, mean error difference +0.000 percentage points, and mean Brier difference +0.000000. NLL is strictly lower for 0/3 seeds.
Highest measured M=5 accuracy: 0.9863 at learning_rate=0.003. Shortest mean five-member training time: 248.7 s at learning_rate=0.003.
Five members give lower mean NLL than one member at 5/5 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

OAT describes local one-factor changes. Interactions and global optimality remain untested.

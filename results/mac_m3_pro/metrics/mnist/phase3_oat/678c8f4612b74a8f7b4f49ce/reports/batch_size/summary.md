# Hyperparameter Sensitivity Analysis

Validation metrics use the fixed 54,000/6,000 partition. Error differences are percentage points.
Error bars are sample standard deviations over outer seeds 42, 123 and 2026.
Times sum training seconds for the members in each prefix.

## Batch size (images)

Measured values: [64, 100, 128, 256].
Lowest measured M=5 validation NLL: 0.04397 at batch_size=64; error 1.356%, Brier 0.002131, mean training time 378.5 s.
Paired with the OAT reference, its mean NLL difference is -0.00051, mean error difference -0.028 percentage points, and mean Brier difference -0.000027. NLL is strictly lower for 1/3 seeds.
Highest measured M=5 accuracy: 0.9864 at batch_size=64. Shortest mean five-member training time: 145.8 s at batch_size=256.
Five members give lower mean NLL than one member at 4/4 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

OAT describes local one-factor changes. Interactions and global optimality remain untested.

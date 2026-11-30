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

## Batch size (images)

Measured values: [64, 100, 128, 256].
Lowest measured M=5 validation NLL: 0.04397 at batch_size=64; error 1.356%, Brier 0.002131, mean training time 378.5 s.
Paired with the OAT reference, its mean NLL difference is -0.00051, mean error difference -0.028 percentage points, and mean Brier difference -0.000027. NLL is strictly lower for 1/3 seeds.
Highest measured M=5 accuracy: 0.9864 at batch_size=64. Shortest mean five-member training time: 145.8 s at batch_size=256.
Five members give lower mean NLL than one member at 4/4 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

## Training duration (epochs)

Measured values: [5, 10, 20, 30].
Lowest measured M=5 validation NLL: 0.04392 at epochs=20; error 1.278%, Brier 0.002017, mean training time 500.9 s.
Paired with the OAT reference, its mean NLL difference is -0.00056, mean error difference -0.106 percentage points, and mean Brier difference -0.000141. NLL is strictly lower for 1/3 seeds.
Highest measured M=5 accuracy: 0.9872 at epochs=20. Shortest mean five-member training time: 125.5 s at epochs=5.
Five members give lower mean NLL than one member at 4/4 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

## Adam weight decay

Measured values: [0.0, 1e-05, 0.0001].
Lowest measured M=5 validation NLL: 0.04448 at weight_decay=0.0; error 1.383%, Brier 0.002158, mean training time 250.8 s.
Paired with the OAT reference, its mean NLL difference is +0.00000, mean error difference +0.000 percentage points, and mean Brier difference +0.000000. NLL is strictly lower for 0/3 seeds.
Highest measured M=5 accuracy: 0.9862 at weight_decay=0.0. Shortest mean five-member training time: 250.8 s at weight_decay=0.0.
Five members give lower mean NLL than one member at 3/3 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

OAT describes local one-factor changes. Interactions and global optimality remain untested.

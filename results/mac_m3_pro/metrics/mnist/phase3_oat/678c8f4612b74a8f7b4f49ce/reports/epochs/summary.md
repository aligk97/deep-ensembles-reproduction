# Hyperparameter Sensitivity Analysis

Validation metrics use the fixed 54,000/6,000 partition. Error differences are percentage points.
Error bars are sample standard deviations over outer seeds 42, 123 and 2026.
Times sum training seconds for the members in each prefix.

## Training duration (epochs)

Measured values: [5, 10, 20, 30].
Lowest measured M=5 validation NLL: 0.04392 at epochs=20; error 1.278%, Brier 0.002017, mean training time 500.9 s.
Paired with the OAT reference, its mean NLL difference is -0.00056, mean error difference -0.106 percentage points, and mean Brier difference -0.000141. NLL is strictly lower for 1/3 seeds.
Highest measured M=5 accuracy: 0.9872 at epochs=20. Shortest mean five-member training time: 125.5 s at epochs=5.
Five members give lower mean NLL than one member at 4/4 measured values. Per-seed values and all prefix sizes are in per_seed.csv.

OAT describes local one-factor changes. Interactions and global optimality remain untested.

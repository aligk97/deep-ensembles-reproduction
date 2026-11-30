# Hyperparameter Sensitivity Analysis

## Method and historical reference

The MNIST reproduction uses three fully connected hidden layers of 200 units each, with Linear → BatchNorm → ReLU, raw logits and cross-entropy. Inputs are 28×28 grayscale images converted with ToTensor. The standard ensemble uses independent initializations and shuffled orders, all training examples for each member, five Adam optimizers and equal weights for the five predictive distributions. Each prefix of one, three or five members is evaluated using the arithmetic mean of its class probabilities. The implementation uses log-space accumulation for numerical stability.

Section 3.1 gives general defaults of Adam, fixed learning rate 0.1 and batch size 100. Algorithm 1 recommends five members. Section 3.4 describes the MNIST architecture and leaves the training duration unspecified. The 40 epochs in section 3.3 apply to real-world regression. Our PyTorch baseline uses LR 0.001, batch 100 and 10 epochs. Its saved optimizer has betas (0.9, 0.999), epsilon 1e-8, weight decay 0 and AMSGrad disabled. It uses a constant learning rate, float32 training, default linear initialization and zero dropout. BatchNorm placement, preprocessing and training duration are implementation choices. [Original paper, sections 3.1–3.4 and Algorithm 1](https://arxiv.org/pdf/1612.01474)

The completed M3 Pro Phase 3 run trained each member on all 60,000 training images. Its five-member test error was 1.380%, NLL 0.041338 and normalized Brier score 0.002035 across three seeds. The new OAT reference must be trained on the same 54,000 images as its alternatives. The full-data historical metrics have a different training population and evaluation set. [Historical test metrics](../results/mac_m3_pro/metrics/mnist/phase3_standard/mean_std.csv)

## Controlled comparisons

| Order | Factor | Values | Other settings |
|---|---|---|---|
| 1 | Learning rate | 0.0003, 0.001, 0.003, 0.01, 0.1 | Batch 100, 10 epochs |
| 2 | Batch size | 64, 100, 128, 256 | LR 0.001, 10 epochs |
| 3 | Epoch | 5, 10, 20, 30 | LR 0.001, batch 100 |
| 4, optional | Adam weight decay | 0, 0.00001, 0.0001 | LR 0.001, batch 100, 10 epochs |

Each primary comparison holds weight decay at zero. On the fixed 54,000-example training partition, batch sizes 64, 100, 128 and 256 give 844, 540, 422 and 211 optimizer updates per member per epoch. Changing batch size therefore changes compute and the number of parameter updates. The learning rate stays fixed during this comparison.

Only the official MNIST training dataset is opened. A CPU generator with split seed 42 partitions its fixed permutation into 54,000 training and 6,000 validation indices. The archive contains both ordered index arrays. The manifest identifies them by SHA-256 over their little-endian int64 concatenation and records the training dataset fingerprint. Every run checks that the index archive matches the deterministic partition. Each outer seed (42, 123, 2026) generates five initialization seeds using 1000 × outer seed + zero-based member index. The shuffle seed adds 10¹² to the initialization seed. These streams are paired across hyperparameter settings. Deterministic algorithms are enabled. PyTorch, platform and accelerator metadata scope checkpoint reuse. Cross-platform floating-point differences remain possible.

The learning-rate group needs at most 75 member trajectories. Batch size adds 45 new trajectories after sharing the 15-member OAT reference. Epoch comparisons extend those same 15 reference trajectories with their optimizer and RNG states and retain epochs 5, 10, 20 and 30. The first three groups together need 120 unique member training trajectories (eight sets of 15, with the same initialization seeds paired across sets). Optional weight decay adds 30 trajectories, bringing the total to 150. A single group or value can be requested independently.

## Running locally

Run commands from the deep-ensembles-reproduction repository with the Python environment used for MNIST. The official training data from Phase 3 is expected under data/. Use --data-root for another existing torchvision MNIST directory. Device selection defaults to CUDA, then MPS, then CPU. Use --device mps on the M3 Pro, --device cuda for NVIDIA, or --device cpu for a CPU check. The default is zero DataLoader workers. Set --workers consistently across paired comparisons. The M3 Pro uses results/mac_m3_pro/ for training and offline reporting. Other machines normally use results/. Use a new --results-dir for a fresh independent run.

~~~bash
python3 -m src.mnist.run_oat plan --group learning_rate
python3 -m src.mnist.run_oat probe --device mps
python3 -m src.mnist.run_oat smoke --device mps
python3 -m src.mnist.run_oat train --group learning_rate --device mps
~~~

The full command runs only the selected group. Running it again resumes at the last saved epoch and skips completed member trajectories. The 0.1 probe is checked automatically when that value is requested. The bounded probe uses the first 100 shuffled batches for outer seed 42, member index 0, with the same optimizer, preprocessing and full training partition. Every cross-entropy, gradient L2 norm and post-update weight must be finite. Mean loss over the last 20 batches must be lower than mean loss over the first 20. An unstable probe produces a recorded exclusion for LR 0.1. Passing establishes short-run feasibility. Longer-run stability and validation performance require full training.

~~~bash
python3 -m src.mnist.run_oat train --group learning_rate --value 0.003 --device mps
python3 -m src.mnist.run_oat evaluate --group learning_rate --device mps
python3 -m src.mnist.run_oat report --group learning_rate
python3 -m src.mnist.run_oat report --smoke-results --group epochs
~~~

Evaluate loads the requested epoch snapshots and recomputes validation scores. Report reads saved JSON and can run without GPU access, datasets or checkpoints. Specify --protocol-id when the results root contains several hardware/worker protocols. Once the corresponding phase is requested, use --group batch_size, --group epochs or --group weight_decay with the same train/evaluate commands. The report command without --group combines available groups.

## Outputs and interpretation

Under the chosen results root (results/mac_m3_pro/ on this Mac), each artifact category uses mnist/phase3_oat/. Short plumbing checks use the sibling phase3_oat_smoke/ namespace.

| Path beneath the results root | Contents |
|---|---|
| raw/mnist/phase3_oat/split_indices.npz | Immutable training and validation indices |
| raw/mnist/phase3_oat/PROTOCOL/TRAJECTORY/checkpoints/seed_N/ | Atomic latest member checkpoints, selected epoch snapshots and per-epoch training loss, samples and seconds |
| metrics/mnist/phase3_oat/PROTOCOL/ | Protocol, grid, bounded stability observations and criterion |
| metrics/mnist/phase3_oat/PROTOCOL/runs/EXPERIMENT/ | Resolved configuration, member records, individual validation metrics and raw per-seed prefix scores |
| metrics/mnist/phase3_oat/PROTOCOL/reports/GROUP/ | Combined per-seed CSV, means and sample SDs, seed-paired differences, short report text |
| figures/mnist/phase3_oat/PROTOCOL/GROUP/ | Separate error, NLL and normalized Brier plots, each in PNG and PDF |

Probability normalization is checked for every member. Accuracy is a fraction, classification error is a percentage, NLL uses the natural logarithm, and Brier score is divided by ten classes. Prefix training loss is the average member cross-entropy in the selected epoch. Training time and optimizer updates sum the actual member costs for each prefix. Timing covers training epochs and excludes checkpoint writes and validation inference. Ensemble prefixes share underlying members. Treat their runtime columns as overlapping costs.

Error bars use sample standard deviation across the three independent outer seeds. Paired absolute differences use candidate minus reference at the same outer seed and ensemble size. Error changes are percentage points. Relative differences are percentages of the matched reference. For final selection, compare mean five-member validation NLL first, then examine error, Brier, seed-level consistency and runtime. OAT estimates local sensitivity. Interactions, global optimality and statistical significance require further evidence. Final retraining and test evaluation are separate decisions.

## Initial verification on Apple M3 Pro

The bounded LR 0.1 probe passed all 100 steps. The first and last 20-batch mean cross-entropies were 1.26737 and 0.33487. The largest observed gradient L2 norm was 4.22741. The separate smoke run used the first 200 training and 100 validation indices of the same partition, trained 15 small-budget members and scored their epoch 1 and 2 checkpoints. Those smoke metrics are excluded from OAT model selection. All four full OAT groups subsequently completed on the M3 Pro. The 13 distinct configurations share reference checkpoints and cover 150 member trajectories. The lowest measured five-member mean validation NLL was 0.043920 at 20 epochs with LR 0.001, batch size 100 and zero weight decay. Its paired NLL was lower than the 10-epoch reference for one of three seeds. [Full validation tables and comparisons](../results/mac_m3_pro/metrics/mnist/phase3_oat/678c8f4612b74a8f7b4f49ce/reports/combined/summary.md) [Bounded stability measurements](../results/mac_m3_pro/metrics/mnist/phase3_oat/678c8f4612b74a8f7b4f49ce/lr_0.1_stability.json)

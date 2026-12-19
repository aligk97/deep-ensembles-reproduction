# Validation of the two-author release

Ali Gökmen Kudaş and Mehmet Atahan Külekçi share the work. The public report contains ten pages. The single English PowerPoint contains seven slides. All pages and slides were rendered and inspected in overview. The presentation was rendered with LibreOffice. The public copies omit student IDs.

The saved-result checks cover sample statistics across three seeds, source and result integrity, report values, slide metrics, the Overleaf archive, links and notebook structure. The three archived Colab executions are checked for completed code cells and errors. No training or checkpoint inference was repeated during this update.

See [delivery checks](validation/delivery_validation.json), [document review](validation/visual_review.json) and [negative controls](validation/negative_control_results.json). The other scientific audit records document the original runs. Course submission and oral delivery are outside these checks.

## Scientific outcome and limits


All primary findings use actual Colab T4 exports for all methods; local results are supplementary throughout. At M=5, MNIST accuracies are 98.54±0.11%, 98.47±0.21%, 98.61±0.09%, 97.32±0.22%; OOD AUROCs are 0.9653±0.0038, 0.9346±0.0118, 0.9668±0.0023, 0.7779±0.0736 in Ensemble/R/AT/MC Dropout order. SDs are across three seeds.

Toy regression is partial: all methods/seeds in both environments have zero left-OOD noisy 95% coverage. High exact-mixture NLLs and local Ensemble M=1 seed=123 AUROC≈0.3790 are retained. Main toy bands are ±3 SD; noisy coverage uses ±1.96 SD. AUROC/entropy gap are additions to original Figure 3(a). No significance test, universal calibration claim or causal proof of toy failure mechanisms is implied.

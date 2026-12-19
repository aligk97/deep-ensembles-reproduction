# Final submission checklist

Repository checks cover the published files. The team manages course registration, scheduling and submission separately.

| Course/project requirement | Status | Evidence / final action |
|---|---|---|
| Public GitHub repository | Verified | https://github.com/aligk97/deep-ensembles-reproduction |
| Reproduction source code | Prepared | Three original source folders; scientific Python/config hashes checked |
| Free GPU platform execution | Actual saved evidence present | Three executed T4 notebooks and completed manifests, not just local compatibility checks |
| Correct execution order | Documented | Toy, MNIST, OOD; OOD requires preceding MNIST Drive RUN_ID or complete ZIP |
| Three seeds | Verified | 42,123,2026 in all primary grids |
| Mean ± SD | Verified | Sample SD ddof=1, recomputed from raw seed tables |
| No cherry-picking | Preserved | Colab primary for all experiments; all local comparisons and unfavorable results retained |
| Toy partial reproduction | Explicit | All methods/seeds have zero left-OOD noisy 95% coverage in both environments |
| Plot bands versus coverage | Explicit | Main ±3 SD; separate ±1.96 SD noisy coverage; clean-curve diagnostics distinct |
| MNIST 48 checkpoints / 63 rows | Verified | Archive SHA anchors and complete grids |
| OOD no new training | Verified | Same classifier manifest/CSV and 48 hashes; new_training=false |
| OOD sample sizes and corrupt files | Verified | 10,000 / 18,724 valid; two excluded PNGs |
| Windows/Linux ordering | Actual correction evidence | 16,719 joint image/label/ID positions; pixels unchanged; both hashes required |
| Original course LaTeX template | Preserved | Preamble/section provenance; guides hidden |
| PDF report | Actually compiled | 10 pages at delivery; final log has no undefined refs/citations/overfull boxes |
| Report contains repository link | Verified | Included in the Code section. |
| Mathematical derivations | Present | Proper score/KL, Gaussian NLL, mixture/total variance, FGSM, Brier, entropy and AUROC |
| Reproduction differences | Explicit | docs/DIFFERENCES.md, report setup/discussion |
| Presentation | Reviewed | Single English PowerPoint, seven slides. The original guideline suggests roughly 8–10. |
| Timing | Suggested | 7.5 minutes speaking and 2.5 minutes for questions. |
| Defense | Available | Turkish guide, equations and 39 questions. |
| Numerical consistency | Automated | scripts/validate_delivery.py checks saved CSVs against README, LaTeX macros, PDF and PPTX |
| Raw result/source preservation | Verified by separate full snapshot | Final integrity report in evidence folder; no source experiment is rerun |
| Known secret patterns / private paths | Scanned | No recognized credential patterns; personal paths sanitized in metadata copies only |
| Clean repository / relative links | Automated | No environments, raw image sets, weights or bulk probability caches; links resolve |
| Team | Confirmed by team | Ali Gökmen Kudaş and Mehmet Atahan Külekçi jointly completed the work. The instructor knows about the two-person group. |
| Public copies | Checked | Student IDs omitted. Use the separate course PDF for submission. |
| AI disclosure | USER REVIEW | ChatGPT/Codex use disclosed; verify and approve independently |
| Later report page cap | USER CONFIRM | Supplied announcement says this will be announced later; no numerical limit supplied |
| Assigned presentation session | USER CONFIRM | 30 November or 7 December 2026; check current course announcements |
| Group registration/contact email | USER CONFIRM | Course Teams sign-up requirement cannot be verified from the project files |
| Delivery | External | The announced deadline was 13 December 2026 at 23:59. Check the course system for any updates and the submission receipt. |
| Oral defense | Course requirement | Both members should explain every experiment without reading notes. |

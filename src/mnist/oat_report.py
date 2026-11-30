"""Regenerate paired validation tables and individual metric figures from seed JSON."""

import json
from statistics import mean, stdev

from filelock import FileLock

from ..toy_regression.experiment_io import write_csv
from .ensemble import METRICS
from .oat_protocol import BASE, GRID, SEEDS, SIZES

AXES = dict(learning_rate="Adam learning rate", batch_size="Batch size (images)",
            epochs="Training duration (epochs)", weight_decay="Adam weight decay")
LABELS = dict(classification_error="Validation classification error (%)", nll="Validation NLL (nats)",
              brier_score="Validation Brier score (1/10 normalization)")
COST = ("training_loss", "training_time_seconds", "optimizer_updates")


def plot_group(rows, group, path, smoke):
    from matplotlib.figure import Figure

    path.mkdir(parents=True, exist_ok=True)
    for metric, ylabel in LABELS.items():
        fig = Figure(figsize=(6.2, 4), constrained_layout=True)
        ax = fig.subplots()
        for size, marker in zip(SIZES, ("o", "s", "^"), strict=True):
            points = sorted((r for r in rows if r["ensemble_size"] == size), key=lambda r: r["parameter_value"])
            ax.errorbar([r["parameter_value"] for r in points], [r[metric + "_mean"] for r in points],
                        yerr=[r[metric + "_std"] for r in points], marker=marker, capsize=3, label=f"M={size}")
        if group == "learning_rate":
            ax.set_xscale("log")
        ticks = sorted({r["parameter_value"] for r in rows})
        ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.set(xlabel=AXES[group], ylabel=ylabel, title=("Smoke test · " if smoke else "") + "Mean ± SD over 3 seeds")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        for ext in ("png", "pdf"):
            fig.savefig(path / f"{metric}.{ext}", dpi=300)


def export_report(metrics, figures, selected=None):
    manifest = json.loads((metrics / "protocol.json").read_text())
    common = manifest["protocol"]
    baseline = dict(BASE, epochs=1) if common["smoke"] else BASE
    reports = metrics / "reports" / (selected or "combined")
    reports.mkdir(parents=True, exist_ok=True)
    with FileLock(str(metrics / "export.lock")):
        raw = []
        pending = []
        for directory in sorted((metrics / "runs").glob("*")):
            files = [directory / f"seed_{s}.json" for s in SEEDS]
            if not all(p.is_file() for p in files):
                pending.append(directory.name)
                continue
            rows = [r for path in files for r in json.loads(path.read_text())["rows"]]
            pairs = {(r["outer_seed"], r["ensemble_size"]) for r in rows}
            if (len(rows) != len(SEEDS)*len(SIZES) or pairs != {(s, m) for s in SEEDS for m in SIZES}
                    or any(r["validation_split_id"] != common["validation_split_id"]
                           or r["experiment_id"] != directory.name for r in rows)):
                raise ValueError(f"Inconsistent seed results: {directory}")
            raw.extend(rows)
        if not raw:
            raise ValueError("No completed three-seed configuration to report")
        all_rows, summary, differences = [], [], []
        groups = (selected,) if selected else tuple(GRID)
        note = ["# Hyperparameter Sensitivity Analysis", "",
                "Smoke-test subset. Values validate the pipeline." if common["smoke"] else
                "Validation metrics use the fixed 54,000/6,000 partition. Error differences are percentage points.",
                "Error bars are sample standard deviations over outer seeds 42, 123 and 2026.",
                "Times sum training seconds for the members in each prefix.", ""]
        for group in groups:
            rows = [dict(r, parameter_name=group, parameter_value=r[group]) for r in raw
                    if all(r[k] == v for k, v in baseline.items() if k != group)]
            if not rows:
                continue
            reference = {(r["outer_seed"], r["ensemble_size"]): r for r in rows if r[group] == baseline[group]}
            all_rows.extend(rows)
            aggregates = []
            for value in sorted({r[group] for r in rows}):
                for size in SIZES:
                    matched = [r for r in rows if r[group] == value and r["ensemble_size"] == size]
                    if sorted(r["outer_seed"] for r in matched) != sorted(SEEDS):
                        raise ValueError("Expected exactly three paired experimental repetitions")
                    entry = {k: matched[0][k] for k in ("experiment_id", "parameter_name", "parameter_value",
                             "ensemble_size", "validation_split_id", "dataset_partition", "device", *BASE)}
                    entry["repetitions"] = len(matched)
                    for key in (*METRICS, *COST):
                        vals = [r[key] for r in matched]
                        entry[key + "_mean"], entry[key + "_std"] = mean(vals), stdev(vals)
                    if reference:
                        for r in matched:
                            ref = reference[r["outer_seed"], size]
                            diff = dict(parameter_name=group, parameter_value=value, outer_seed=r["outer_seed"],
                                        ensemble_size=size, reference_experiment_id=ref["experiment_id"])
                            for k in (*METRICS, *COST):
                                delta = r[k] - ref[k]
                                diff[k + "_delta"] = delta
                                diff[k + "_relative_pct"] = 100 * delta / ref[k] if ref[k] else None
                            differences.append(diff)
                        for k in METRICS:
                            entry[k + "_delta_mean"] = mean(r[k] - reference[r["outer_seed"], size][k] for r in matched)
                        entry["nll_lower_seeds"] = sum(r["nll"] < reference[r["outer_seed"], size]["nll"] for r in matched)
                    aggregates.append(entry)
            summary.extend(aggregates)
            plot_group(aggregates, group, figures / group, common["smoke"])
            measured = sorted({r[group] for r in rows})
            note.append(f"## {AXES[group]}")
            note.append("")
            note.append(f"Measured values: {measured}.")
            remaining = sorted(set(GRID[group]) - set(measured))
            if remaining and not common["smoke"]:
                note.append(f"Values without three completed repetitions: {remaining}.")
            if not reference:
                note.append("Paired differences require the validation reference configuration.")
            if len(measured) > 1 and not common["smoke"]:
                candidates = [r for r in aggregates if r["ensemble_size"] == 5]
                best = min(candidates, key=lambda r: r["nll_mean"])
                note.append(f"Lowest measured M=5 validation NLL: {best['nll_mean']:.5f} at {group}={best[group]}; "
                            f"error {best['classification_error_mean']:.3f}%, Brier {best['brier_score_mean']:.6f}, "
                            f"mean training time {best['training_time_seconds_mean']:.1f} s.")
                if reference:
                    note.append(f"Paired with the OAT reference, its mean NLL difference is "
                                f"{best['nll_delta_mean']:+.5f}, mean error difference "
                                f"{best['classification_error_delta_mean']:+.3f} percentage points, and mean Brier "
                                f"difference {best['brier_score_delta_mean']:+.6f}. "
                                f"NLL is strictly lower for {best['nll_lower_seeds']}/3 seeds.")
                highest_accuracy = max(candidates, key=lambda r: r["accuracy_mean"])
                cheapest = min(candidates, key=lambda r: r["training_time_seconds_mean"])
                note.append(f"Highest measured M=5 accuracy: {highest_accuracy['accuracy_mean']:.4f} at "
                            f"{group}={highest_accuracy[group]}. Shortest mean five-member training time: "
                            f"{cheapest['training_time_seconds_mean']:.1f} s at {group}={cheapest[group]}.")
                singles = {r[group]: r for r in aggregates if r["ensemble_size"] == 1}
                improved = sum(r["nll_mean"] < singles[r[group]]["nll_mean"] for r in candidates)
                note.append(f"Five members give lower mean NLL than one member at {improved}/{len(candidates)} "
                            "measured values. Per-seed values and all prefix sizes are in per_seed.csv.")
            note.append("")
        if not all_rows:
            raise ValueError("No completed configurations for the requested group")
        write_csv(reports / "per_seed.csv", all_rows)
        write_csv(reports / "mean_std.csv", summary)
        write_csv(reports / "paired_deltas.csv", differences)
        if pending:
            note.append("Incomplete configurations excluded: " + ", ".join(pending))
        note.append("OAT describes local one-factor changes. Interactions and global optimality remain untested.")
        (reports / "summary.md").write_text("\n".join(note) + "\n", encoding="utf-8")

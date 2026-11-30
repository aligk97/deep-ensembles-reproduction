"""Aggregate complete conditions over outer seeds and render report assets."""
from statistics import mean, stdev

from .models import CONDITIONS
from .plotting import CAPTION, figure_comparison, metrics_comparison
from .utils import read_json, write_csv, write_json


def aggregate(run, config):
    seed_dirs = [run / f"seed_{seed}" for seed in config["outer_seeds"]]
    by_seed = []
    for seed, directory in zip(config["outer_seeds"], seed_dirs):
        for condition in CONDITIONS:
            result = read_json(directory / condition / "metrics.json")
            if result["seed"] != seed or result["condition"] != condition:
                raise ValueError(f"Invalid seed/condition metadata in {directory / condition}")
            by_seed.append(result)
    rows = []
    for condition in CONDITIONS:
        subset = [row for row in by_seed if row["condition"] == condition]
        for key, sample in subset[0].items():
            if key in ("seed", "condition", "device", "metric_type", "coverage_type"):
                continue
            values = [row[key] for row in subset if row[key] is not None]
            if values and len(values) != len(subset):
                raise ValueError(f"Missing seed metrics for {condition}/{key}")
            rows.append(dict(condition=condition, metric=key, metric_type=subset[0]["metric_type"],
                             coverage_type=subset[0]["coverage_type"], n=len(values),
                             mean=mean(values) if values else None,
                             sample_std=stdev(values) if len(values) > 1 else None))
    folder = run / "aggregate"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "metrics_by_seed.csv", by_seed)
    write_csv(folder / "metrics_mean_std.csv", rows)
    write_json(folder / "metrics_mean_std.json", dict(
        outer_seeds=config["outer_seeds"], smoke=config["smoke"], ddof=1, metrics=rows))
    metrics_comparison(folder / "figures", rows)
    figure_comparison(seed_dirs, config, folder / "figures", "figure1_seed_comparison")
    (folder / "report_figure_caption.txt").write_text(CAPTION + "\n", encoding="utf-8")
    report_table(folder, rows, config)
    return rows


def report_table(folder, rows, config):
    lookup = {(r["condition"], r["metric"]): r for r in rows}

    def cell(condition, key, percent=False):
        row = lookup[condition, key]
        if row["mean"] is None:
            return "N/A"
        scale = 100 if percent else 1
        average = row["mean"] * scale
        std = row["sample_std"]
        return rf"${average:.2f} \pm {scale * std:.2f}$" if std is not None else f"${average:.2f}$"

    lines = [
        r"\begin{table}[ht]", r"\centering",
        rf"\caption{{Toy regression test results (mean $\pm$ sample SD, $n={len(config['outer_seeds'])}$ outer seeds). "
        r"NLL is a Gaussian proxy for MSE, Gaussian for both single models, and exact mixture for the NLL ensemble. "
        r"Coverage uses the corresponding central 95\% interval.}",
        r"\label{tab:toy-regression}", r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r" & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{NLL} & \multicolumn{2}{c}{Coverage (\%)} \\",
        r"Method & In & OOD & In & OOD & In & OOD \\", r"\midrule",
    ]
    table_rows = []
    for condition, title in CONDITIONS.items():
        cells = {f"{metric}_{region}": cell(condition, f"{metric}_{region}", metric == "coverage95")
                 for metric in ("rmse_noisy", "predictive_nll", "coverage95") for region in ("in", "ood")}
        lines.append(" & ".join([title, *cells.values()]) + r" \\")
        table_rows.append(dict(condition=condition, n_outer_seeds=len(config["outer_seeds"]),
                               **{key: value.strip("$").replace(r"\pm", "±") for key, value in cells.items()}))
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (folder / "report_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(folder / "report_table.csv", table_rows)

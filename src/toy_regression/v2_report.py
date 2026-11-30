"""Common-axis figures and Turkish interpretation of measured V2 ablations."""
import shlex

from .models import CONDITIONS
from .plotting import figure_row, plt, save_figure
from .v2_baseline import ARMS, SEEDS
from .v2_compare import BASELINE, CORE_METRICS, EXPERIMENTS

CONTRASTS = {
    "v2_lr_only": "Yalnız learning rate değişimi",
    "v2_batch_only": "Yalnız batch değişimi",
    "v2_paper_default_probe": "LR ve batch birlikte",
}
METRICS = ("RMSE iç", "RMSE OOD", "NLL iç", "NLL OOD", "Coverage iç (%)", "Coverage OOD (%)")


def figures(folder, run, baseline, config, summary, statuses):
    series = list(EXPERIMENTS)
    lookup = {(r["arm"], r["condition"], r["metric"]): r for r in summary}
    colors = ("#3e4b58", "#1763b2", "#cf7519", "#398364")
    for seed in SEEDS:
        fig, axes = plt.subplots(4, 4, sharey=True, figsize=(13, 12), layout="constrained")
        handles, labels = [], []
        for arm, row in zip(series, axes):
            root = baseline if arm == BASELINE else run / arm
            available = set(CONDITIONS) if arm == BASELINE else {
                c for c, result in statuses[arm][str(seed)].items() if result["status"] == "completed"}
            figure_row(row, root / f"seed_{seed}", config, available)
            row[0].set_ylabel(f"{EXPERIMENTS[arm]} · y")
            for axis in row:
                if not handles:
                    handles, labels = axis.get_legend_handles_labels()
        fig.suptitle(f"Figure 1 comparison · seed {seed} · common axes")
        fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.96))
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
        save_figure(fig, folder, f"v1_vs_v2_figure1_seed_{seed}")

    fig, axes = plt.subplots(4, 2, figsize=(12, 13), layout="constrained")
    plots = (
        ("rmse_noisy", "RMSE", list(CONDITIONS)),
        ("coverage95", "95% coverage (%)", list(CONDITIONS)),
        ("predictive_nll", "Gaussian / exact mixture NLL", list(CONDITIONS)[1:]),
        ("predictive_nll", "MSE Gaussian proxy NLL", ["mse_ensemble_5"]),
    )
    for row, (key, title, conditions) in zip(axes, plots):
        for axis, region, domain in zip(row, ("in", "ood"), ("In-domain", "OOD")):
            scale = 100 if key == "coverage95" else 1
            for i, (arm, color) in enumerate(zip(series, colors)):
                for j, condition in enumerate(conditions):
                    stat = lookup[arm, condition, f"{key}_{region}"]
                    if stat["mean"] is None:
                        continue
                    axis.errorbar(j + (i - 1.5) * .15, stat["mean"] * scale,
                                  yerr=(stat["sample_std"] or 0) * scale,
                                  fmt="o", capsize=3, color=color,
                                  label=EXPERIMENTS[arm] if j == 0 else None)
            if key == "coverage95":
                axis.axhline(95, color="0.5", linewidth=.8, linestyle="--")
                axis.set_ylim(-7, 112)
            if key == "predictive_nll":
                axis.set_yscale("symlog", linthresh=1)
            axis.set(title=f"{domain} · {title}", xticks=range(len(conditions)),
                     xticklabels=[CONDITIONS[c] + (" proxy" if c == "mse_ensemble_5" and key == "coverage95" else "")
                                  for c in conditions], xlim=(-.5, len(conditions) - .5))
            axis.tick_params(axis="x", labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0, 0, 1, .96))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    save_figure(fig, folder, "v1_vs_v2_metrics")


def report(folder, manifest, rows, summary, diagnostics, endpoints, stability, validation):
    lookup = {(r["arm"], r["condition"], r["metric"]): r for r in summary}
    measured = {(r["arm"], r["seed"], r["condition"]): r for r in rows}
    variance = {(r["arm"], r["seed"], r["condition"], r["region"], r["component"]): r for r in diagnostics}
    ensemble = "nll_ensemble_5"

    def stat(arm, condition, key, delta=False):
        row = lookup[arm, condition, key]
        return (row["mean_paired_delta"], row["sample_std_paired_delta"]) if delta else (row["mean"], row["sample_std"])

    def measure(arm, key, condition=ensemble, scale=1):
        value = stat(arm, condition, key)[0]
        return f"{value * scale:.2f}" if value is not None else "N/A"

    def cell(arm, condition, key, *, delta=False, latex=False):
        value, deviation = stat(arm, condition, key, delta)
        if value is None:
            return "N/A"
        scale = 100 if key.startswith("coverage") else 1
        average = f"{value * scale:+.2f}" if delta else f"{value * scale:.2f}"
        if deviation is None:
            return f"${average}$" if latex else average
        std = f"{deviation * scale:.2f}"
        return rf"${average} \pm {std}$" if latex else f"{average} ± {std}"

    lines = [
        "# Toy Regression · V1 ve V2 karşılaştırması", "",
        f"**V1** `{manifest['baseline_run_id']}` · **V2** `{manifest['run_id']}` · "
        f"**Aygıt** {manifest['selected_device']} · **Geçen süre** {manifest['elapsed_seconds']:.1f} sn.", "",
        f"{validation['completed_models']}/108 yeni model, seed 42, 123 ve 2026’da tamamlandı. "
        f"Her tamamlanan model 3000 epoch çalıştı. Tamamlanan modellerde "
        f"{validation['optimizer_updates_completed_models']} Adam güncellemesi doğrulandı. "
        "V1’in bütün dosyaları ilk SHA-256 envanteriyle "
        "eşleşti. V2 eğitim, test ve grid NPZ’leri V1 ile byte düzeyinde eşlendi. "
        "Her üyenin model/shuffle seed’i ve ilk ağırlık özeti V1 ile karşılaştırıldı.", "",
        "## Ayarlar ve fiilî eğitim bütçesi", "",
        "| Kol | LR | Ayarlanan batch | Efektif batch | Adım / epoch | Adım / model | Tamamlanan model | Durum |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        "| V1 | 0.001 | 5 | 5 | 4 | 12000 | 36 (arşiv) | completed |",
    ]
    for arm, (lr, batch) in ARMS.items():
        record = manifest["arms"][arm]
        steps = record["optimizer_steps_per_epoch"]
        lines.append(f"| {EXPERIMENTS[arm]} | {lr:g} | {batch} | {record['effective_batch_size']} | "
                     f"{steps} | {3000 * steps} | {validation['completed_models_by_arm'][arm]} | {record['status']} |")
    lines += [
        "", "Batch 100, 20 gözlemle tek full-batch demektir. V2-B ve V2-C her ağı epoch başına "
        "bir kez, V1 ve V2-A dört kez günceller. Ablasyon sabit veri geçişi sayısında yapıldı. "
        "V2-B için minibatch bileşimiyle birlikte güncelleme sayısı da değişti. Full-batch shuffle, "
        "farklı minibatch gradyan dizileri üretmez. Sabit Adam LR, clipping kapalı ve normalizasyon "
        "uygulanmadan çalışıldı. 0.1 ve batch 100 §3.1’in genel varsayılanlarıdır. Toy’a özgü "
        "eğitim takvimi §3.2’de verilmez. 3000 epoch ve üç seed bu çalışmanın seçimidir. "
        "[DE2017, §3.1–3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474v3#page=5).", "",
        "## Test metrikleri", "",
        "Değerler dış seed ortalaması ± örneklem standart sapmasıdır (ddof=1). Tek NLL ve AT, "
        "Gaussian NLL ve Gaussian kantil kullanır. NLL ensemble skorunda gerçek eşit ağırlıklı "
        "Gaussian karışım yoğunluğu, coverage’da sayısal karışım CDF kantilleri kullanıldı. "
        "MSE için varyans tabanlı Gaussian proxy ve 1e-6 tabanı uygulandı. Moment eşleştirmesi "
        "ayrı sütunlardadır. Coverage farkları yüzde puandır.", "",
        "| Koşul | Kol | n | " + " | ".join(METRICS) + " |",
        "|---|---|---:|" + "---:|" * len(METRICS),
    ]
    tex = [
        r"\begin{table}[ht]", r"\centering",
        r"\caption{Toy regression reference and ablations. Mean $\pm$ sample SD over the available outer seeds. "
        r"MSE uses a Gaussian proxy, single NLL models use Gaussian intervals, and the ensemble uses exact mixture "
        r"likelihood and quantiles. In/OOD denote the fixed in-domain and out-of-domain tests.}",
        r"\label{tab:toy-v2-ablation}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llrrrrrrr}",
        r"\toprule", r"Condition & Arm & $n$ & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{NLL} "
        r"& \multicolumn{2}{c}{Coverage (\%)} \\",
        r" & & & In & OOD & In & OOD & In & OOD \\", r"\midrule",
    ]
    for condition, title in CONDITIONS.items():
        for arm, label in EXPERIMENTS.items():
            n = lookup[arm, condition, CORE_METRICS[0]]["n"]
            prefix = [title, label, str(n)]
            lines.append("| " + " | ".join([*prefix, *(cell(arm, condition, k) for k in CORE_METRICS)]) + " |")
            tex.append(" & ".join([*prefix, *(cell(arm, condition, k, latex=True) for k in CORE_METRICS)]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (folder / "report_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    lines += ["", "## V2 − V1 eşlenik farkları", "",
              "| Koşul | Kol | n çift | " + " | ".join(METRICS) + " |",
              "|---|---|---:|" + "---:|" * len(METRICS)]
    for condition, title in CONDITIONS.items():
        for arm in ARMS:
            n = lookup[arm, condition, CORE_METRICS[0]]["n_paired"]
            values = [cell(arm, condition, key, delta=True) for key in CORE_METRICS]
            lines.append("| " + " | ".join([title, EXPERIMENTS[arm], str(n), *values]) + " |")
    lines += ["", "## Belirsizlik bantları ve Figure 1", "",
              "Dört panel aynı seed ve ortak x/y eksenleriyle çizildi. Mavi eğri x³, kırmızı noktalar "
              "20 eğitim gözlemi, gri bant tahmin ortalaması ±3σ. NLL ensemble için σ karışımın "
              "moment eşleştirilmiş toplam standart sapmasıdır. Aşağıdaki uç kontrolü temiz "
              "x³ değeriyle yapılır. Test coverage merkezi %95 tahmin aralıklarından hesaplanır.", "",
              "| NLL ensemble | Aleatorik iç (gerçek 9) | Epistemik grid iç | Epistemik grid OOD | Bant iç | Bant OOD | ±6 uç isabeti |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, label in EXPERIMENTS.items():
        point_rows = [r for r in endpoints if r["arm"] == arm and r["condition"] == ensemble]
        hits = f"{sum(row['clean_inside'] for row in point_rows)}/{len(point_rows)}"
        keys = ("mean_aleatoric_in", "mean_epistemic_train_region", "mean_epistemic_outside_region",
                "mean_band_width_train_region", "mean_band_width_outside_region")
        lines.append("| " + " | ".join([label, *(cell(arm, ensemble, key) for key in keys), hits]) + " |")
    lines += ["", "| NLL ensemble | Seed | OOD RMSE | OOD NLL | OOD %95 karışım coverage | OOD %95 moment coverage |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, label in EXPERIMENTS.items():
        for seed in SEEDS:
            result = measured[arm, seed, ensemble]
            specs = (("rmse_noisy_ood", 1), ("predictive_nll_ood", 1),
                     ("coverage95_ood", 100), ("moment_matched_coverage95_ood", 100))
            vals = [f"{result[k] * scale:.2f}" if result[k] is not None else "N/A" for k, scale in specs]
            lines.append("| " + " | ".join([label, str(seed), *vals]) + " |")
    lines += ["", "## Varyans çökmesi ve yüksek LR", ""]
    if validation["failures"]:
        for event in validation["failures"]:
            lines.append(f"- {EXPERIMENTS[event['arm']]} · seed {event['seed']} · {event['condition']} · "
                         f"son ortak tamamlanan epoch {event['actual_final_epoch']} · "
                         f"tanılar: {', '.join(event['failures'])}")
    else:
        lines.append("108 modelin tamamı bitirildi. LR 0.1 kollarında nonfinite kayıp, ağırlık veya "
                     "tahmin yüzünden duran koşu bulunmadı. Çok küçük varyans ve uç NLL değerleri aşağıda korunuyor.")
    if manifest["events"]:
        lines.append("Koşu/aygıt olayları: " + ", ".join(manifest["events"]) + ".")
    lines += ["", "| Kol | Seed | Model | En düşük OOD varyansı | ≤1e-4 (%) | OOD NLL |",
              "|---|---:|---|---:|---:|---:|"]
    for arm, label in EXPERIMENTS.items():
        for condition in ("nll_single", "nll_single_at"):
            candidates = [measured[arm, seed, condition] for seed in SEEDS
                          if measured[arm, seed, condition]["predictive_nll_ood"] is not None]
            if not candidates:
                continue
            worst = max(candidates, key=lambda row: row["predictive_nll_ood"])
            seed = worst["seed"]
            diag = variance[arm, seed, condition, "test_ood", "predictive_total"]
            lines.append(f"| {label} | {seed} | {CONDITIONS[condition]} | {diag['min_variance']:.3g} | "
                         f"{diag['percent_variance_le_1e4']:.2f} | {worst['predictive_nll_ood']:.2f} |")
    lines += ["", "### Eğitim kaybındaki sonlu sıçramalar", "",
              "| Kol | Koşul | Seed | Üye | 500 sonrası tepe | Epoch | Aynı üyenin medyanı |",
              "|---|---|---:|---|---:|---:|---:|"]
    for arm in EXPERIMENTS:
        peaks = [r for r in stability if r["arm"] == arm and r["condition"] != "mse_ensemble_5"]
        if peaks:
            peak = max(peaks, key=lambda row: row["max_loss_after_500"])
            lines.append(f"| {EXPERIMENTS[arm]} | {peak['condition']} | {peak['seed']} | {peak['member']} | "
                         f"{peak['max_loss_after_500']:.2f} | {peak['peak_epoch']} | {peak['median_loss_after_500']:.2f} |")
    lines += ["", "AT satırlarında eğitim kaybı temiz ve pertürbe NLL’nin toplamıdır. Tepe değerleri "
              "optimizasyon dalgalanmasını gösterir. Tam epoch sayısına ulaşıldığı ve değerler sonlu "
              "olduğu için bu sıçramalar başarısız eğitim olarak işaretlenmedi.", "",
              "## Üç ablasyonun yorumu", ""]
    for arm in ARMS:
        base_cov = measure(BASELINE, "coverage95_ood", scale=100)
        cur_cov = measure(arm, "coverage95_ood", scale=100)
        base_width = measure(BASELINE, "mean_band_width_outside_region")
        cur_width = measure(arm, "mean_band_width_outside_region")
        base_rmse, new_rmse = (measure(a, "rmse_noisy_ood") for a in (BASELINE, arm))
        base_nll, new_nll = (measure(a, "predictive_nll_ood") for a in (BASELINE, arm))
        lines.append(f"- **{EXPERIMENTS[arm]} · {CONTRASTS[arm]}.** NLL ensemble OOD bant genişliği "
                     f"{base_width} → {cur_width}, coverage %{base_cov} → %{cur_cov}, "
                     f"RMSE {base_rmse} → {new_rmse}, NLL {base_nll} → {new_nll}.")
    if validation["science_complete"]:
        a, b, c = ARMS
        reference_coverage = stat(BASELINE, ensemble, "coverage95_ood")[0]
        coverage = {arm: stat(arm, ensemble, "coverage95_ood")[0] for arm in ARMS}
        a_coverage = [measured[a, seed, ensemble]["coverage95_ood"] for seed in SEEDS]
        c_coverage = [measured[c, seed, ensemble]["coverage95_ood"] for seed in SEEDS]
        a_improved = sum(measured[a, seed, ensemble]["coverage95_ood"] >
                         measured[BASELINE, seed, ensemble]["coverage95_ood"] for seed in SEEDS)
        b_rmse_worse = sum(measured[b, seed, cond]["rmse_noisy_ood"] >
                           measured[BASELINE, seed, cond]["rmse_noisy_ood"]
                           for seed in SEEDS for cond in CONDITIONS)
        low, high = min(c_coverage) * 100, max(c_coverage) * 100
        a_low, a_high = min(a_coverage) * 100, max(a_coverage) * 100

        def direction(arm, metric):
            value, baseline = (stat(key, ensemble, metric)[0] for key in (arm, BASELINE))
            return "arttı" if value > baseline else "azaldı" if value < baseline else "aynı kaldı"

        def evidence(arm):
            closer = abs(coverage[arm] - .95) < abs(reference_coverage - .95)
            if (closer and direction(arm, "mean_band_width_outside_region") == "arttı"
                    and direction(arm, "predictive_nll_ood") == "azaldı"):
                return "V1’e göre daha güçlü"
            if not closer and direction(arm, "rmse_noisy_ood") == "arttı":
                return "V1’e göre daha zayıf"
            return "karışık"

        lines += [
            "",
            f"**Yalnız LR artışı.** V2-A’nın NLL ensemble coverage’ı {a_improved}/3 seed’de yükseldi "
            f"ve OOD değerleri %{a_low:.2f}–%{a_high:.2f} aralığına yayıldı. V1’e göre OOD RMSE "
            f"{direction(a, 'rmse_noisy_ood')}, karışım NLL {direction(a, 'predictive_nll_ood')}. "
            f"İç coverage %{measure(a, 'coverage95_in', scale=100)}, ortalama iç aleatorik varyans "
            f"{measure(a, 'mean_aleatoric_in')} (veri üretiminde 9).",
            f"**Yalnız batch artışı.** V2-B, {b_rmse_worse}/12 seed × koşul karşılaştırmasında OOD RMSE’yi "
            f"yükseltti. NLL ensemble’ın OOD bandı {direction(b, 'mean_band_width_outside_region')}, "
            f"coverage {direction(b, 'coverage95_ood')}. Eşit epoch’ta dört kat daha az "
            "Adam güncellemesi bu sonucun yorumuna dahildir.",
            f"**LR ve batch birlikte.** V2-C’de NLL ensemble’ın OOD bant genişliği V1’e göre "
            f"{direction(c, 'mean_band_width_outside_region')}. Coverage seed’e göre "
            f"%{low:.2f}–%{high:.2f} oldu. V2-A ve V2-C coverage ortalamaları sırasıyla "
            f"%{coverage[a]*100:.2f} ve %{coverage[c]*100:.2f}. V2-C’de iç aleatorik varyans "
            f"{measure(c, 'mean_aleatoric_in')}, iç coverage %{measure(c, 'coverage95_in', scale=100)}.",
            "",
            f"**Figure 1 sonucu.** OOD bant genişliği, coverage ve NLL birlikte değerlendirildiğinde "
            f"nitel bulgu V2-A’da {evidence(a)}, V2-B’de {evidence(b)}, V2-C’de {evidence(c)}. "
            + ("Üç kolda da NLL ensemble OOD coverage nominal %95’in altında kaldı. "
               if max(coverage.values()) < .95 else "")
            + "Uç tahminlerin ve bantların gerçek kübiğe uzaklığı ortak eksenli grafikler ve uç nokta "
            "tablosunda görülebilir. [Özgün Figure 1](https://arxiv.org/pdf/1612.01474v3#page=6).",
        ]
    else:
        lines += ["", "**Figure 1 sonucu.** Çalışma zamanı hataları nedeniyle tam üç-seed "
                  "ablasyon matrisi oluşmadı. Elde kalan eşlenik gözlemler kısmi sonuçtur."]
    lines += ["", "Bu sonuçlar seed’e göre değişir. Varyans tanıları toplam tahmini ve Gaussian bileşenlerini "
              "ayrı verir. Tek modele epistemik tahmin atanmadı. Üç seed betimsel karşılaştırma sağlar. "
              "NLL ve coverage için OOD etiketleri yalnız son değerlendirmede kullanıldı.", "",
              "## Yeniden çalıştırma", "",
              "Manifestte kaydedilen koşu komutu", "",
              f"    {manifest['command']}", "",
              "Güncel arşiv üzerinden yeniden doğrulama:", "",
              f"    python -m src.toy_regression.scripts.compare_toy_v1_v2 --run-dir {shlex.quote(str(folder.parent))}", ""]
    (folder / "findings_tr.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "interpretation_tr.md").write_text("\n".join(
        ["# Figure 1 yorumu", "", *lines[lines.index("## Üç ablasyonun yorumu"):lines.index("## Yeniden çalıştırma")]]
    ), encoding="utf-8")

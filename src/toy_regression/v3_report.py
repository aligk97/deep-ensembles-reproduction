"""Turkish V3 report assembled exclusively from validated measurements."""
from .models import CONDITIONS
from .v3_analysis import CORE, REFERENCE_ARMS
from .v3_figures import INTERVAL
from .v3_run import LABELS

ENSEMBLE = "nll_ensemble_5"
MSE = "mse_ensemble_5"
SINGLE = "nll_single"
AT = "nll_single_at"


def write_report(folder, manifest, validation, params, rows, summary, deltas, variances, endpoints, stability, members):
    lookup = {(r["label"], r["condition"], r["metric"]): r for r in summary}
    table_rows = {(r["label"], r["seed"], r["condition"]): r for r in rows}
    labels = [p["label"] for p in params]
    eligible = [label for label in LABELS if label != "N"]
    budget = {p["label"]: p for p in params}

    def average(arm, metric, condition=ENSEMBLE):
        return lookup[arm, condition, metric]["mean"]

    def measured(arm, metric, condition=ENSEMBLE, scale=1):
        value = average(arm, metric, condition)
        return "N/A" if value is None else f"{value*scale:.2f}"

    def stat(arm, condition, metric, latex=False, scale=1):
        row = lookup[arm, condition, metric]
        if row["mean"] is None:
            return "N/A"
        ms, sd = row["mean"] * scale, row["sample_sd"]
        if sd is None:
            return f"{ms:.2f} (n=1)"
        result = f"{ms:.2f} ± {sd*scale:.2f}"
        return "$" + result.replace("±", r"\pm") + "$" if latex else result

    lines = [
        "# Toy Regression V3 · GitHub parametre çalışması", "",
        f"Koşu **{manifest['run_id']}**, aygıt **{manifest['selected_device']}**, "
        f"eğitim süresi **{manifest['training_seconds']:.1f} saniye**. "
        f"**{validation['arms_completed']}/14 kol ve {validation['models_completed']}/504 yeni model** doğrulandı. "
        f"Tamamlanan modellerde **{validation['optimizer_steps_completed_models']:,}** Adam güncellemesi var. "
        "Seed’ler 42, 123 ve 2026. V1 ve V2 eğitim, değerlendirme ve çıktı dosyaları SHA-256 "
        "envanterleriyle doğrulandı.", "",
        "    " + manifest["command"], "",
        "## Deney matrisi ve kaynaklar", "",
        "LR, Adam güncellemesinin ölçeğini belirler. Batch, adımda kaç örnek kullanıldığını ve epoch başına "
        "adım sayısını değiştirir. Epoch, 20 veri noktasının kaç kez görüldüğüdür. Adam weight decay ağırlık "
        "gradyanına L2 terimi ekler ve hem ortalamayı hem varyans başlığını etkileyebilir. "
        "B1/B5/B20 sırasıyla epoch başına 20/4/1 adım. V2-B/C’de ayarlanan batch 100, efektif batch 20. "
        "Tek değişkenli yorumlar aşağıdaki eşlenik kontrollerle sınırlıdır.", "",
        "| Kol | Kaynak | Gaussian LR | MSE LR | Batch ayarlı/efektif | Epoch | Decay | Adım/model |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in params:
        lines.append(f"| {p['label']} | {p['source']} | {p['gaussian_lr']:g} | {p['mse_lr']:g} | "
                     f"{p['configured_batch']}/{p['effective_batch']} | {p['epochs']} | {p['weight_decay']:g} | "
                     f"{p['steps_per_model']} |")
    lines += [
        "", "A, B/C/N ve D/F/G sırasıyla Marco, Doug ve Mpritz kaynaklarındaki ayarlardan esinlenir. "
        "N keşifseldir. Kaynak kodu denetimi, sabit commit ve hücre/satır bilgileri "
        "repo içindeki docs/toy_v3_external_sources.md ve arşivdeki source_references.json dosyalarında. "
        "Makalenin §3.1’deki genel LR ve batch varsayılanları toy’a özgü bir zamanlama vermiyor. "
        "Figure 1 nitel sonuçlar verir. [Makale §3.1–3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474v3#page=5).", "",
        "## Sonuçlar (ortalama ± örneklem SD)", "",
        "Her satırdaki n, eşlenik dış seed sayısıdır. V1, V2 ve V3 aynı gürültülü 2000 ID ve 2000 OOD "
        "test örneğini kullanır. NLL tek modellerde Gaussian, NLL ensemble’da gerçek eşit ağırlıklı "
        "karışım, MSE’de 1e-6 tabanlı Gaussian proxy’dir. Aralıklar sırasıyla Gaussian, karışım "
        "CDF kantili ve Gaussian proxy ile elde edildi. %95, merkezi aralığı ifade eder. Figure 1’deki "
        "±3σ, karışımın momentleriyle oluşturulmuş ayrı bir görsel banttır.", "",
    ]
    tex = []
    for condition, title in CONDITIONS.items():
        lines += [f"### {title}", "",
                  "| Kol | n | RMSE ID | RMSE OOD | NLL ID | NLL OOD | %95 ID | %95 OOD |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        tex += [
            r"\begin{table}[ht]", r"\centering",
            rf"\caption{{{title}. Metrics over paired outer seeds (mean $\pm$ sample SD). "
            r"MSE uses a Gaussian proxy; the NLL ensemble uses exact mixture likelihood and intervals. "
            r"N is exploratory.}",
            r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
            r"Arm & $n$ & RMSE ID & RMSE OOD & NLL ID & NLL OOD & Cov. ID (\%) & Cov. OOD (\%) \\",
            r"\midrule",
        ]
        for label in labels:
            n = lookup[label, condition, CORE[0]]["n"]
            prefix = [label, str(n)]
            table = [stat(label, condition, k, scale=100 if k.startswith("coverage") else 1) for k in CORE]
            lines.append("| " + " | ".join([*prefix, *table]) + " |")
            tex.append(" & ".join([*prefix, *(stat(label, condition, k, latex=True,
                         scale=100 if k.startswith("coverage") else 1) for k in CORE)]) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
        lines.append("")
    (folder / "report_table.tex").write_text("\n".join(tex), encoding="utf-8")

    lines += [
        "## Parametrelerin eşlenik etkileri", "",
        "Aşağıdaki tablolar NLL ensemble’ı örnekler. Dört yöntem ve üç seed’in her biri için "
        "tüm eşlenik farklar paired_differences.csv dosyasında. Tablo karşılaştırmalarında pozitif "
        "coverage farkı daha çok kapsanan hedef demektir. Nominale uzaklık ayrıca değerlendirilir.", "",
        "| Kontrol | Sol − sağ | Δ RMSE ID | Δ RMSE OOD | Δ NLL ID | Δ NLL OOD | Δ coverage OOD (yp) | Δ aleatorik ID |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = [
        ("Epoch B5", "V2-A", "I"), ("Epoch B5", "A", "H"), ("Epoch B5", "V2-A", "K"),
        ("Batch E500", "C", "A"), ("Batch E500", "A", "J"), ("Batch E300", "B", "H"),
        ("Batch E200", "D", "I"), ("Batch E600", "G", "M"), ("Batch E3000", "E", "V2-A"),
        ("10.000 adım", "C", "K"), ("Decay B20", "F", "D"), ("Decay B5", "L", "V2-A"),
        ("Doug epoch", "C", "B"), ("Mpritz epoch", "G", "D"), ("Tarihsel LR", "V2-A", "V1"),
    ]
    for question, left, right in pairs:
        values = []
        for key in ("rmse_noisy_in", "rmse_noisy_ood", "predictive_nll_in", "predictive_nll_ood",
                    "coverage95_ood", "mean_aleatoric_in"):
            d = next((d for d in deltas if d["condition"] == ENSEMBLE and d["metric"] == key
                      and {d["left"], d["right"]} == {left, right}), None)
            if d is None or d["mean_delta"] is None:
                values.append("N/A")
            else:
                scale = 100 if key == "coverage95_ood" else 1
                delta = d["mean_delta"] * scale * (1 if d["left"] == left else -1)
                sd = d["sample_sd"]
                values.append(f"{delta:+.2f} ± {sd*scale:.2f}" if sd is not None else f"{delta:+.2f} (n=1)")
        lines.append("| " + " | ".join([question, f"{left} − {right}", *values]) + " |")

    def sequence(order, metric, scale=1):
        return " → ".join(f"{label} {measured(label, metric, scale=scale)}" for label in order)

    lines += [
        "", f"- **Epoch.** Batch 5’te 200/300/500/600/2500/3000 epoch sırasıyla in-domain RMSE "
        f"{sequence(('I', 'H', 'A', 'M', 'K', 'V2-A'), 'rmse_noisy_in')}. "
        f"OOD NLL dizisi {sequence(('I', 'H', 'A', 'M', 'K', 'V2-A'), 'predictive_nll_ood')}. "
        "Kayıp eğrileri epoch ve Adam güncellemesi eksenlerinde ayrı çizildi.",
        f"- **Batch.** 500 epoch’ta B1/B5/B20 için Adam adımı 10.000/2.000/500. "
        f"OOD RMSE {sequence(('C', 'A', 'J'), 'rmse_noisy_ood')}. "
        f"OOD coverage (%) {sequence(('C', 'A', 'J'), 'coverage95_ood', 100)}. "
        f"10.000 adım eşlemesinde C/K OOD NLL "
        f"{sequence(('C', 'K'), 'predictive_nll_ood')}. C 500, K 2500 veri geçişi yapar.",
        f"- **Decay.** B20 E200’de D → F iç aleatorik varyansı "
        f"{sequence(('D', 'F'), 'mean_aleatoric_in')}, OOD karışım NLL "
        f"{sequence(('D', 'F'), 'predictive_nll_ood')}. B5 E3000’de V2-A → L için "
        f"aynı iki ölçüm {sequence(('V2-A', 'L'), 'mean_aleatoric_in')} ve "
        f"{sequence(('V2-A', 'L'), 'predictive_nll_ood')}. Gerçek veri gürültüsü varyansı 9.",
        f"- **En uzun B1 koşusu.** E ile V2-A 3000 veri geçişini paylaşır. Adam adımları "
        f"{budget['E']['steps_per_model']:,} ve {budget['V2-A']['steps_per_model']:,}. "
        f"E → V2-A OOD coverage (%) {sequence(('E', 'V2-A'), 'coverage95_ood', 100)}.",
        f"- **Karma LR kontrolü.** C → N MSE ID RMSE {measured('C','rmse_noisy_in',MSE)} → "
        f"{measured('N','rmse_noisy_in',MSE)}, OOD RMSE {measured('C','rmse_noisy_ood',MSE)} → "
        f"{measured('N','rmse_noisy_ood',MSE)}. Gaussian modellerin 9 seed × yöntem "
        f"eşinin {validation['mixed_lr_gaussian_conditions_identical']}/9’u grid, ID ve OOD "
        "tahminlerinde birebir eşleşti. N dört yöntemin ortak LR karşılaştırmasına katılmaz.",
        "",
        "## Coverage, genişlik ve gürültü tahmini", "",
        "| NLL ensemble | ID ort. aleatorik | ID medyan aleatorik | ID %95 genişlik | OOD %95 genişlik | OOD 50/80/90/95 (%) | OOD 4 düzey MAE (yp) | grid epistemik ID/OOD | uç isabeti |",
        "|---|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    for label in labels:
        points = [r for r in endpoints if r["label"] == label and r["condition"] == ENSEMBLE]
        methods = [
            measured(label, "aleatoric_mean_in"), measured(label, "aleatoric_median_in"),
            measured(label, "exact_mixture_width95_in"), measured(label, "exact_mixture_width95_ood"),
            "/".join(measured(label, f"coverage{level}_ood", scale=100) for level in (50,80,90,95)),
            measured(label, "exact_mixture_calibration_mae_pp_ood"),
            measured(label, "mean_epistemic_train_region") + "/" + measured(label, "mean_epistemic_outside_region"),
            f"{sum(p['truth_inside'] for p in points)}/{len(points)}",
        ]
        lines.append("| " + " | ".join([label, *methods]) + " |")

    lines += [
        "", "V1 NLL ensemble’da ID/OOD %95 coverage "
        f"%{measured('V1','coverage95_in',scale=100)}/%{measured('V1','coverage95_ood',scale=100)}. "
        f"V2-A’da %{measured('V2-A','coverage95_in',scale=100)}/%{measured('V2-A','coverage95_ood',scale=100)}. "
        f"V2-A ID aleatorik ortalaması {measured('V2-A','mean_aleatoric_in')}. "
        "Aralık kapsaması, aralık genişliği ve gerçek gürültü varyansından sapma ayrı göstergeler. "
        "±6 isabetleri endpoint_bands.csv içinde temiz ±216 hedefiyle karşılaştırılır. "
        "Sol ve sağ OOD coverage ayrı ölçülür. Aleatorik std, medyan ve 4,5 altı/18 üstü "
        "oranları seed bazındaki metriklerde.", "",
        "## Metrik bazında betimsel sıralama", "",
        "Yalnız A–M ve n=3 kullanıldı. RMSE/NLL için minimum, %95 için nominale en yakın, "
        "dört coverage düzeyi için ortalama mutlak calibration error minimumu kullanıldı. "
        "OOD sıralaması test sonrası betimseldir. Aynı dağılım ailesi içinde karşılaştırıldı.", "",
        "| Yöntem | Bölge | RMSE en düşük | NLL en düşük | %95’e en yakın | 4 düzey coverage MAE en düşük |",
        "|---|---|---|---|---|---|",
    ]

    def best(method, metric, ranking, scale=1):
        candidates = [label for label in eligible if lookup[label, method, metric]["n"] == 3]
        if not candidates:
            return "N/A"
        label = min(candidates, key=lambda arm: ranking(average(arm, metric, method)))
        return f"{label} ({measured(label, metric, method, scale)})"

    for condition, title in CONDITIONS.items():
        for region in ("in", "ood"):
            choices = [
                best(condition, f"rmse_noisy_{region}", lambda a: a),
                best(condition, f"predictive_nll_{region}", lambda a: a),
                best(condition, f"coverage95_{region}", lambda a: abs(a-.95), 100),
                best(condition, f"{INTERVAL[condition]}_calibration_mae_pp_{region}", lambda a: a),
            ]
            lines.append("| " + " | ".join([title, region, *choices]) + " |")

    def viable(metric, *conditions):
        return [label for label in eligible if all(lookup[label, c, metric]["n"] == 3 for c in conditions)]

    covered = viable("coverage95_ood", ENSEMBLE, MSE)
    better_mse = sum(abs(.95-average(label,"coverage95_ood")) <
                     abs(.95-average(label,"coverage95_ood",MSE)) for label in covered)
    ranked = viable("predictive_nll_ood", ENSEMBLE, SINGLE)
    better_single = sum(average(label,"predictive_nll_ood") < average(label,"predictive_nll_ood",SINGLE)
                        for label in ranked)
    at_labels = viable("predictive_nll_ood", AT, SINGLE)
    better_at = sum(average(label,"predictive_nll_ood",AT) < average(label,"predictive_nll_ood",SINGLE)
                    for label in at_labels)
    dispersions = viable("mean_epistemic_outside_region", ENSEMBLE)
    expanded = sum(average(label,"mean_epistemic_outside_region") > average(label,"mean_epistemic_train_region")
                   for label in dispersions)
    label = best(ENSEMBLE, "coverage95_ood", lambda a: abs(a-.95), 100)
    against_v2 = viable("coverage95_ood", ENSEMBLE)
    v2_target_error = abs(.95 - average("V2-A", "coverage95_ood"))
    closer_to_95 = [a for a in against_v2 if abs(.95-average(a,"coverage95_ood")) < v2_target_error]
    v2_nll = average("V2-A", "predictive_nll_ood")
    lower_nll = [a for a in against_v2 if average(a,"predictive_nll_ood") < v2_nll]
    v2_rmse = average("V2-A", "rmse_noisy_ood")
    lower_rmse = [a for a in against_v2 if average(a,"rmse_noisy_ood") < v2_rmse]
    empirical_calibration = any(average(a, "exact_mixture_calibration_mae_pp_ood") <= 5 for a in against_v2)
    criteria = (better_mse > len(covered)/2, better_single > len(ranked)/2, expanded > len(dispersions)/2)
    conclusion = ("desteklendi" if all(criteria) and empirical_calibration else
                  "kısmen desteklendi" if any(criteria) else "bu ölçütlerde desteklenmedi")

    def listed(items):
        return ", ".join(items) if items else "yok"

    lines += [
        "", "## Figure 1’in hangi bulguları yeniden görüldü?", "",
        f"- **Öğrenilmiş varyans.** NLL ensemble’ın OOD coverage’ı MSE proxy’den "
        f"{better_mse}/{len(covered)} birincil kolda nominal %95’e daha yakındı. MSE nokta tahmininin "
        "RMSE’si ile tahmin aralığının kapsaması farklı soruları yanıtlıyor.",
        f"- **Ensemble ve AT.** Ensemble OOD karışım NLL’si tek Gaussian NLL’den "
        f"{better_single}/{len(ranked)} tam birincil kolda daha düşüktü. FGSM AT, tek NLL’ye göre "
        f"{better_at}/{len(at_labels)} kolda OOD NLL’yi düşürdü. Bu karşılaştırmalarda her dağılım için "
        "kendi yoğunluğunun log skoru kullanıldı.",
        f"- **Eğitim desteği dışında epistemik bileşen.** NLL ensemble ayrışması "
        f"{expanded}/{len(dispersions)} tam birincil kolda grid OOD’de grid ID’den büyüktü. "
        f"Nominal OOD %95’e en yakın V3 ensemble sonucu {label}. Uç nokta hataları ve ±3σ "
        "kapsaması ortak eksenli grafiklerde görünür. ReLU MLP’nin uç parçaları doğrusaldır.",
        f"- **V2-A’ya göre ilerleme.** Ensemble OOD %95 hedefine daha yakın kollar {listed(closer_to_95)}. "
        f"Daha düşük OOD NLL olanlar {listed(lower_nll)}. Daha düşük OOD RMSE olanlar {listed(lower_rmse)}. "
        "Bu listeler aynı performans ölçütünü temsil etmez.",
        f"- **Coverage ile varyans şişmesi.** V2-A → L için OOD %95 coverage "
        f"%{measured('V2-A','coverage95_ood',scale=100)} → %{measured('L','coverage95_ood',scale=100)}, "
        f"%95 genişlik {measured('V2-A','exact_mixture_width95_ood')} → {measured('L','exact_mixture_width95_ood')}, "
        f"RMSE {measured('V2-A','rmse_noisy_ood')} → {measured('L','rmse_noisy_ood')}. "
        f"L’nin ID aleatorik varyansı {measured('L','mean_aleatoric_in')} (gerçek 9) ve ID nominal %50 "
        f"coverage’ı %{measured('L','coverage50_in',scale=100)}. Nominal %95’e tek başına yakınlık "
        "bu davranışı saklayabilir.",
        f"- **Genel hüküm.** Figure 1’in nitel bulgusu **{conclusion}**. "
        + ("Hiçbir tam birincil kolun dört nominal düzeyde ortalama mutlak OOD coverage hatası "
           "5 yüzde puan veya altına inemedi. "
           if against_v2 and not empirical_calibration else "")
        + "Coverage artışı, aleatorik varyans ve genişlikle birlikte okunmalı. Makalede aynı test "
        "splitleri için sayısal Figure 1 tablosu yoktur.",
        "",
        "## Sonlu sıçramalar, çökme ve gerçek başarısızlıklar", "",
    ]
    failed = validation["failed_conditions"]
    if failed:
        lines.extend(f"- {r['label']} · seed {r['seed']} · {r['condition']}: başarısız. "
                     "Üye durumu, checkpoint ve kayıp izi ilgili koşul dizininde." for r in failed)
    else:
        lines.append("Tüm kollar tamamlandı. Başarısız V3 koşulu yok. Aşağıda sonlu kayıp sıçramaları "
                     "ve tahmin varyansının tabana yaklaştığı durumlar gösteriliyor.")
    lines += ["", "| Örnek | Seed | Koşul | OOD NLL | 3-seed medyan | 3-seed ortalaması |",
              "|---|---:|---|---:|---:|---:|"]
    for historical in (True, False):
        candidates = [r for r in rows if (r["label"] in REFERENCE_ARMS) == historical and r["condition"] != MSE
                      and r.get("predictive_nll_ood") is not None]
        for row in sorted(candidates,key=lambda r:r["predictive_nll_ood"],reverse=True)[:3]:
            label, condition = row["label"], row["condition"]
            group = lookup[label, condition, "predictive_nll_ood"]
            lines.append(f"| {label} | {row['seed']} | {condition} | {row['predictive_nll_ood']:.2f} | "
                         f"{group['median']:.2f} | {group['mean']:.2f} |")
    total_close = [r for r in variances if r["label"] in LABELS and r["region"] in ("in", "ood_left", "ood_right")
                   and r["component"] != "epistemic" and r["count_le_10x_floor"]]
    if total_close:
        r = max(total_close, key=lambda row: row["fraction_le_10x_floor"])
        lines += ["", f"10× taban toleransına giren en büyük oran %{100*r['fraction_le_10x_floor']:.2f}, "
                  f"{r['label']} seed {r['seed']} {r['condition']} {r['region']} "
                  f"({r['component']}, minimum {r['minimum']:.4g}). Tüm bölge ve bileşenler "
                  "variance_diagnostics.csv dosyasındadır."]
    if stability:
        peak = max((r for r in stability if r["condition"] != MSE),key=lambda r:r["maximum_loss_after_50"])
        lines += ["", f"50. epoch sonrası en büyük sonlu Gaussian eğitim kaybı "
                  f"{peak['maximum_loss_after_50']:.2f}, {peak['label']} seed {peak['seed']}, "
                  f"{peak['condition']} üye {peak['member']} epoch {peak['peak_epoch']}. "
                  f"Aynı geçmişin medyanı {peak['median_loss_after_50']:.2f}. "
                  "AT eğitimi iki kaybın toplamını kaydeder."]
    ensemble_members = [r for r in members if r["label"] in LABELS and r["condition"] == ENSEMBLE and r["region"] == "in"]
    if ensemble_members:
        outlier = max(ensemble_members, key=lambda r: r["rmse_noisy"])
        label, seed = outlier["label"], outlier["seed"]
        group = [r for r in ensemble_members if r["label"] == label and r["seed"] == seed
                 and r["member"] != outlier["member"]]
        measures = table_rows[label, seed, ENSEMBLE]
        lines += ["", f"En yüksek V3 ensemble üye ID RMSE’si {outlier['rmse_noisy']:.2f} "
                  f"({label}, seed {seed}, üye {outlier['member']}). "
                  f"Üyenin ortalama aleatorik varyansı {outlier['mean_aleatoric']:.2f}. "
                  + (f"Diğer üyelerin RMSE’leri {min(r['rmse_noisy'] for r in group):.2f} ile "
                     f"{max(r['rmse_noisy'] for r in group):.2f} arasında. " if group else "")
                  + f"Ensemble ortalamasının RMSE’si {measures['rmse_noisy_in']:.2f}, "
                  f"karışımın NLL’si {measures['predictive_nll_in']:.2f}. Karışım yoğunluğunda diğer "
                  "üyeler hedefe olasılık verebilir. Tahmin ortalamasında aykırı üyenin ağırlığı 1/5’tir."]
    lines += [
        "", "## Dosyalar ve okuma sırası", "",
        "all_arms_metrics_by_seed.csv üç tekil değeri, all_arms_mean_std.csv ortalama, örneklem SD "
        "ve medyanı, paired_differences.csv eşlenik farkları verir. Epoch ve adım grafikleri eğitim "
        "bütçesini, coverage_vs_width ve coverage_by_region aralıkları karşılaştırır. "
        "Ortak eksenli Figure 1 grafiklerinde tüm bantlar görünür. Ek zoom panellerinin kuyrukları "
        "açıkça kırpma etiketiyle gösterilir. limitations_tr.md yorum sınırlarını özetler.", "",
    ]
    (folder / "findings_tr.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "limitations_tr.md").write_text(
        "# Yorum sınırları\n\n"
        "- Üç dış seed betimsel tekrar sağlar. Ensemble üyeleri bağımsız dış tekrar sayılmaz.\n"
        "- Sabit epoch batch karşılaştırması adım bütçesini değiştirir. C/K eşit adım kontrolü veri "
        "geçişi sayısını değiştirir.\n"
        "- %95 nominal kapsama yakınlığı geniş aralıklar veya şişmiş aleatorik varyansla birlikte görülebilir. "
        "Bileşen tahmini ve karışım momentleri ayrı raporlanır.\n"
        "- OOD hedefleri model ayarı, erken durdurma veya başka veri seçimi için kullanılmadı. "
        "Test skorlarına göre sıralama geçmişe dönük betimlemedir.\n"
        "- MSE Gaussian proxy fiziksel veri gürültüsü ölçümü değildir. LR karışımı N ayrı bir kontroldür.\n"
        "- MPS ve CPU arasında birebir yeniden üretilebilirlik garanti edilmez. Model/Adam ayarları "
        "ve cihaz sonuç arşivinde kayıtlıdır.\n"
        "- Figure 1 nitel karşılaştırmadır. Kaynak GitHub parametreleri makalenin toy tarifini kanıtlamaz.\n",
        encoding="utf-8")

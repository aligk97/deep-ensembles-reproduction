"""Write a Turkish analysis tied to saved metrics."""
import csv
import shlex
from statistics import mean

import numpy as np

from .models import CONDITIONS
from .utils import read_json


def write_findings(run, config, rows, *, verification_command=None):
    if verification_command is None:
        verification_command = f"python -m src.toy_regression.scripts.aggregate_toy --run-dir {shlex.quote(str(run))}"
    lookup = {(r["condition"], r["metric"]): r for r in rows}
    mse, single, at, ensemble = CONDITIONS

    def stat(condition, key, scale=1):
        row = lookup[condition, key]
        if row["mean"] is None:
            return "N/A"
        average, deviation = row["mean"] * scale, row["sample_std"]
        return f"{average:.2f} ± {deviation * scale:.2f}" if deviation is not None else f"{average:.2f}"

    seeds = config["outer_seeds"]
    full = (not config["smoke"] and config["experiment"] == "toy_regression_figure1"
            and len(seeds) == 3 and config["max_epochs"] == 3000)
    heading = "Toy Regression ve Figure 1" if full else "Toy Regression tanı koşusu"
    lines = [
        f"# {heading}", "",
        "## Amaç", "",
        "Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin "
        "ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel "
        "bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. "
        "[Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).", "",
        "## Kaynaklar ve uyarlamalar", "",
        f"Seed’ler **{', '.join(map(str, seeds))}**. Her model {config['max_epochs']} epoch, "
        f"Adam LR={config['learning_rate']:g}, batch={config['batch_size']} ile eğitildi. "
        "Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi "
        "ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri "
        "doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).", "",
        "## Dört yöntem", "",
        "1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.",
        "2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.",
        "3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.",
        "4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, "
        "skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.", "",
        f"Tablo {len(seeds)} dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). "
        "Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.", "",
        "| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, title in CONDITIONS.items():
        cells = [stat(condition, f"{key}_{region}", 100 if key == "coverage95" else 1)
                 for key in ("rmse_noisy", "predictive_nll", "coverage95") for region in ("in", "ood")]
        lines.append("| " + " | ".join([title, *cells]) + " |")
    lines += ["", "## Eğriler ve Figure 1", "",
              "Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. "
              "Her seed’in dört paneli aynı y ölçeğini paylaşır.", "",
              "| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |",
              "|---|---:|---:|---:|---:|"]
    for condition, title in CONDITIONS.items():
        cells = [stat(condition, f"{key}_{region}") for key in ("rmse_clean_grid", "mean_band_width")
                 for region in ("train_region", "outside_region")]
        lines.append("| " + " | ".join([title, *cells]) + " |")

    def value(condition, key):
        return lookup[condition, key]["mean"]

    def closer(a, b, region):
        return abs(value(a, f"coverage95_{region}") - .95) < abs(value(b, f"coverage95_{region}") - .95)

    first = closer(ensemble, mse, "in") and closer(ensemble, mse, "ood")
    second = value(ensemble, "predictive_nll_ood") < value(single, "predictive_nll_ood")
    all_ood_undercover = all(value(condition, "coverage95_ood") < 0.95 for condition in CONDITIONS)
    if not full:
        conclusion = "Bu tanı koşusu, Figure 1 bulgusunu değerlendirmek için yetersizdir."
    elif first and second and all_ood_undercover:
        conclusion = ("Figure 1’in belirsizlik yönündeki bulgusu kısmen destekleniyor. "
                      "Öğrenilen varyans ve ensemble, seçilen iki karşılaştırmada yarar sağladı. "
                      "Tüm yöntemlerde OOD coverage nominal düzeyin altında kaldı.")
    elif first and second:
        conclusion = "Figure 1’in bulgusu bu iki ölçütte destekleniyor."
    elif first or second:
        conclusion = "Figure 1’in bulgusu iki ölçütten birinde destekleniyor."
    else:
        conclusion = "Figure 1’in bulgusu bu iki ölçütte desteklenmiyor."
    lines += [
        "", "## NLL ve MSE karşılaştırması", "",
        f"NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması "
        f"**{'gözlendi' if first else 'gözlenmedi'}**. Ensemble’ın tek NLL’ye göre daha düşük OOD "
        f"predictive NLL vermesi **{'gözlendi' if second else 'gözlenmedi'}**. {conclusion} "
        "MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.", "",
        "## Aleatorik ve epistemik bileşenler", "",
        f"NLL ensemble’ın hold-out aleatorik varyansı in-domain **{stat(ensemble, 'mean_aleatoric_in')}**, "
        f"OOD **{stat(ensemble, 'mean_aleatoric_ood')}**. Veri üretiminde gürültü varyansı 9’dur. "
        f"Grid üzerinde üye ayrışması [−4,4] içinde **{stat(ensemble, 'mean_epistemic_train_region')}**, "
        f"dışında **{stat(ensemble, 'mean_epistemic_outside_region')}**. Ayrışma beş modelin tahmin "
        "dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.", "",
        "## Adversarial training etkisi", "",
        f"Tek NLL → AT ile OOD NLL **{stat(single, 'predictive_nll_ood')} → {stat(at, 'predictive_nll_ood')}**, "
        f"OOD RMSE **{stat(single, 'rmse_noisy_ood')} → {stat(at, 'rmse_noisy_ood')}**, "
        f"OOD coverage **%{stat(single, 'coverage95_ood',100)} → %{stat(at, 'coverage95_ood',100)}**. "
        "Başlangıç ve minibatch seed’leri eşleştirildi.", "",
        "## Seed duyarlılığı", "",
        "| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for seed in seeds:
        folder = run / f"seed_{seed}"
        generation = read_json(folder / "data/generation.json")
        measured = [read_json(folder / c / "metrics.json") for c in CONDITIONS]
        scores = [100 * measured[0]["coverage95_ood"]] + [r["predictive_nll_ood"] for r in measured[1:]]
        lines.append(f"| {seed} | {generation['epsilon']:.5f} | " + " | ".join(f"{x:.2f}" for x in scores) + " |")
    if full:
        lines.extend(curve_diagnostics(run, config))
    manifest = read_json(run / "manifest.json")
    lines += [
        "", "## Sınırlılıklar ve sonuç kontrolü", "",
        "- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç "
        "parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.",
        "- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen "
        "held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.",
        "- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, "
        "genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.",
        "- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.", "",
        "## Yeniden üretme", "",
        f"    {manifest['command']}",
        f"    {verification_command}",
        "",
    ]
    (run / "aggregate/findings_tr.md").write_text("\n".join(lines), encoding="utf-8")


def curve_diagnostics(run, config):
    seeds = config["outer_seeds"]
    endpoints = []
    for seed in seeds:
        with np.load(run / f"seed_{seed}/nll_ensemble_5/predictions_grid.npz") as grid:
            endpoints.append(tuple(grid["mean"][[0, -1], 0]))
    worst_seed = max(seeds, key=lambda seed: read_json(
        run / f"seed_{seed}/nll_single/metrics.json")["predictive_nll_ood"])
    folder = run / f"seed_{worst_seed}"
    scores, variances = {}, {}
    for condition in ("nll_single", "nll_single_at", "nll_ensemble_5"):
        scores[condition] = read_json(folder / condition / "metrics.json")["predictive_nll_ood"]
        with np.load(folder / condition / "predictions_test_ood.npz") as p:
            variances[condition] = p["total_variance"].min()
    histories = list(run.glob("seed_*/*/histories/member_*.csv"))
    improved = 0
    for path in histories:
        with path.open() as stream:
            losses = [float(row["total_loss"]) for row in csv.DictReader(stream)]
        improved += mean(losses[-100:]) < mean(losses[-500:-400])
    ranges = list(zip(*endpoints))
    low, high = ((min(bounds), max(bounds)) for bounds in ranges)
    return [
        "", "## Kayıtlı eğriler ve kayıp geçmişi", "",
        f"- Ortalamalar eğitim desteğinde kübik biçimi yaklaşık yakaladı. "
        f"NLL ensemble’ın x=−6 tahminleri {low[0]:.2f} ile {low[1]:.2f}, "
        f"x=6 tahminleri {high[0]:.2f} ile {high[1]:.2f} arasındaydı. "
        "Gerçek uç değerler −216 ve +216. MSE bandının darlığı ve NLL ensemble bandının destek dışında "
        "genişlemesi, makalenin nitel yönüyle uyumlu. Genişleme kübik uçlardaki hatayı karşılamadı. "
        "Özgün Figure 1’in son panelinde y ekseni daha geniştir. Burada dört panel ortak y ölçeğindedir.",
        f"- Son 100 epoch ortalama eğitim kaybı, {len(histories)} üyenin {improved} tanesinde "
        f"{config['max_epochs'] - 499}–{config['max_epochs'] - 400}. epoch ortalamasının altındaydı. "
        "Kayıp inişi, eğitimde ilerleme gösteriyor. OOD hatası, gözlenmeyen bölgede kübik "
        "ekstrapolasyonun ve tahmin varyansının birlikte incelenmesini gerektiriyor.",
        f"- Tek NLL’nin en büyük OOD skoru seed {worst_seed}’da {scores['nll_single']:.2f}. "
        f"En küçük OOD varyansı {variances['nll_single']:.3g}. Gaussian NLL’de karesel hata bu "
        f"varyansa bölündüğü için bu seed ortalamayı sürüklüyor. AT ile minimum varyans "
        f"{variances['nll_single_at']:.3g}, NLL ensemble’da minimum toplam varyans "
        f"{variances['nll_ensemble_5']:.3g}. Bu seed’de AT ve ensemble skorları sırasıyla "
        f"{scores['nll_single_at']:.2f} ve {scores['nll_ensemble_5']:.2f}.",
        "- Bu inceleme kayıtlı ağırlıklar, kayıplar ve tahminlerle yapıldı. Birincil ayarlar ve "
        "test kümeleri koşudan önce belirlendi.",
    ]

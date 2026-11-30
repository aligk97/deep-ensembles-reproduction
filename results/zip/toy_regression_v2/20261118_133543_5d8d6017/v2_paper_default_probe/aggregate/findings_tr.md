# Toy Regression tanı koşusu

## Amaç

Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. [Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).

## Kaynaklar ve uyarlamalar

Seed’ler **42, 123, 2026**. Her model 3000 epoch, Adam LR=0.1, batch=100 ile eğitildi. Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).

## Dört yöntem

1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.
2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.
3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.
4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.

Tablo 3 dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.

| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |
|---|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | 4.60 ± 0.45 | 53.10 ± 4.37 | 111.06 ± 49.36 | 560.05 ± 577.39 | 18.93 ± 2.21 | 4.02 ± 3.02 |
| Single NLL | 5.65 ± 1.26 | 63.37 ± 9.63 | 24.82 ± 37.43 | 48.55 ± 20.01 | 81.17 ± 16.51 | 12.82 ± 11.35 |
| Single NLL + AT | 4.80 ± 0.99 | 58.20 ± 5.72 | 40.99 ± 65.00 | 40.25 ± 11.29 | 79.15 ± 20.03 | 11.98 ± 2.72 |
| NLL ensemble (5) | 5.86 ± 1.34 | 61.21 ± 3.45 | 3.15 ± 0.21 | 17.08 ± 14.30 | 98.00 ± 2.51 | 36.52 ± 35.02 |

## Eğriler ve Figure 1

Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. Her seed’in dört paneli aynı y ölçeğini paylaşır.

| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |
|---|---:|---:|---:|---:|
| MSE ensemble (5) | 3.54 ± 0.64 | 54.35 ± 4.91 | 3.58 ± 0.88 | 16.19 ± 1.95 |
| Single NLL | 4.67 ± 1.29 | 64.32 ± 9.71 | 27.46 ± 9.36 | 44.90 ± 5.64 |
| Single NLL + AT | 3.79 ± 1.26 | 59.31 ± 5.46 | 22.55 ± 10.83 | 41.45 ± 6.05 |
| NLL ensemble (5) | 5.03 ± 1.64 | 62.32 ± 3.22 | 51.33 ± 23.41 | 113.81 ± 63.05 |

## NLL ve MSE karşılaştırması

NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması **gözlendi**. Ensemble’ın tek NLL’ye göre daha düşük OOD predictive NLL vermesi **gözlendi**. Bu tanı koşusu, Figure 1 bulgusunu değerlendirmek için yetersizdir. MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.

## Aleatorik ve epistemik bileşenler

NLL ensemble’ın hold-out aleatorik varyansı in-domain **82.78 ± 71.36**, OOD **183.92 ± 163.83**. Veri üretiminde gürültü varyansı 9’dur. Grid üzerinde üye ayrışması [−4,4] içinde **19.03 ± 21.08**, dışında **370.99 ± 450.60**. Ayrışma beş modelin tahmin dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.

## Adversarial training etkisi

Tek NLL → AT ile OOD NLL **48.55 ± 20.01 → 40.25 ± 11.29**, OOD RMSE **63.37 ± 9.63 → 58.20 ± 5.72**, OOD coverage **%12.82 ± 11.35 → %11.98 ± 2.72**. Başlangıç ve minibatch seed’leri eşleştirildi.

## Seed duyarlılığı

| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |
|---|---:|---:|---:|---:|---:|
| 42 | 0.06609 | 2.35 | 25.47 | 37.35 | 5.57 |
| 123 | 0.06340 | 2.20 | 58.98 | 52.71 | 33.08 |
| 2026 | 0.07472 | 7.50 | 61.19 | 30.69 | 12.57 |

## Sınırlılıklar ve sonuç kontrolü

- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.
- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.
- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.
- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.

## Yeniden üretme

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy_v2.py --baseline-run outputs/toy_regression/20261118_010343_f310f644 --config-dir configs --output-root outputs/toy_regression_v2 --device auto --run-all-arms
    python scripts/compare_toy_v1_v2.py --run-dir results/toy_regression_v2/20261118_133543_5d8d6017

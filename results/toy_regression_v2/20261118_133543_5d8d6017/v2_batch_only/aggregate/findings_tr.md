# Toy Regression tanı koşusu

## Amaç

Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. [Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).

## Kaynaklar ve uyarlamalar

Seed’ler **42, 123, 2026**. Her model 3000 epoch, Adam LR=0.001, batch=100 ile eğitildi. Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).

## Dört yöntem

1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.
2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.
3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.
4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.

Tablo 3 dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.

| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |
|---|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | 5.61 ± 0.69 | 68.20 ± 8.12 | 892.53 ± 542.81 | 1965.10 ± 1544.60 | 12.22 ± 1.08 | 0.13 ± 0.23 |
| Single NLL | 10.41 ± 0.63 | 91.71 ± 3.61 | 4.85 ± 0.44 | 125.95 ± 15.58 | 67.33 ± 9.57 | 0.00 ± 0.00 |
| Single NLL + AT | 10.52 ± 0.68 | 92.24 ± 3.55 | 4.79 ± 0.48 | 121.81 ± 17.12 | 68.48 ± 9.42 | 0.00 ± 0.00 |
| NLL ensemble (5) | 10.29 ± 0.95 | 91.37 ± 6.48 | 4.52 ± 0.44 | 98.49 ± 29.08 | 70.80 ± 8.28 | 0.02 ± 0.03 |

## Eğriler ve Figure 1

Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. Her seed’in dört paneli aynı y ölçeğini paylaşır.

| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |
|---|---:|---:|---:|---:|
| MSE ensemble (5) | 4.70 ± 0.78 | 69.36 ± 7.97 | 2.21 ± 0.32 | 9.79 ± 7.26 |
| Single NLL | 9.84 ± 0.45 | 93.07 ± 3.41 | 24.91 ± 0.85 | 34.17 ± 1.63 |
| Single NLL + AT | 9.95 ± 0.51 | 93.60 ± 3.37 | 25.55 ± 0.97 | 34.96 ± 1.87 |
| NLL ensemble (5) | 9.71 ± 0.74 | 92.71 ± 6.28 | 26.15 ± 2.28 | 40.33 ± 1.01 |

## NLL ve MSE karşılaştırması

NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması **gözlenmedi**. Ensemble’ın tek NLL’ye göre daha düşük OOD predictive NLL vermesi **gözlendi**. Bu tanı koşusu, Figure 1 bulgusunu değerlendirmek için yetersizdir. MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.

## Aleatorik ve epistemik bileşenler

NLL ensemble’ın hold-out aleatorik varyansı in-domain **18.85 ± 3.65**, OOD **34.95 ± 5.30**. Veri üretiminde gürültü varyansı 9’dur. Grid üzerinde üye ayrışması [−4,4] içinde **0.84 ± 0.25**, dışında **10.67 ± 4.23**. Ayrışma beş modelin tahmin dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.

## Adversarial training etkisi

Tek NLL → AT ile OOD NLL **125.95 ± 15.58 → 121.81 ± 17.12**, OOD RMSE **91.71 ± 3.61 → 92.24 ± 3.55**, OOD coverage **%0.00 ± 0.00 → %0.00 ± 0.00**. Başlangıç ve minibatch seed’leri eşleştirildi.

## Seed duyarlılığı

| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |
|---|---:|---:|---:|---:|---:|
| 42 | 0.06609 | 0.00 | 111.93 | 105.33 | 90.63 |
| 123 | 0.06340 | 0.00 | 142.72 | 139.51 | 130.70 |
| 2026 | 0.07472 | 0.40 | 123.20 | 120.58 | 74.15 |

## Sınırlılıklar ve sonuç kontrolü

- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.
- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.
- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.
- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.

## Yeniden üretme

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy_v2.py --baseline-run outputs/toy_regression/20261118_010343_f310f644 --config-dir configs --output-root outputs/toy_regression_v2 --device auto --run-all-arms
    python scripts/compare_toy_v1_v2.py --run-dir results/toy_regression_v2/20261118_133543_5d8d6017

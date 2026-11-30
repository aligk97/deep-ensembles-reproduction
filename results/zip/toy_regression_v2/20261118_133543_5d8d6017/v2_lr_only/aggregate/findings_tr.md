# Toy Regression tanı koşusu

## Amaç

Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. [Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).

## Kaynaklar ve uyarlamalar

Seed’ler **42, 123, 2026**. Her model 3000 epoch, Adam LR=0.1, batch=5 ile eğitildi. Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).

## Dört yöntem

1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.
2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.
3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.
4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.

Tablo 3 dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.

| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |
|---|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | 4.42 ± 0.77 | 49.36 ± 3.02 | 1378.72 ± 2067.66 | 394.00 ± 414.72 | 18.25 ± 8.88 | 24.38 ± 16.63 |
| Single NLL | 7.02 ± 3.85 | 59.17 ± 20.23 | 37.90 ± 59.16 | 31.60 ± 14.26 | 67.72 ± 16.86 | 22.73 ± 5.94 |
| Single NLL + AT | 4.78 ± 0.93 | 52.31 ± 3.54 | 11.83 ± 13.53 | 24.72 ± 9.30 | 74.00 ± 13.41 | 21.43 ± 6.38 |
| NLL ensemble (5) | 5.40 ± 0.53 | 50.92 ± 6.40 | 3.13 ± 0.08 | 9.64 ± 4.03 | 95.80 ± 1.12 | 51.88 ± 22.94 |

## Eğriler ve Figure 1

Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. Her seed’in dört paneli aynı y ölçeğini paylaşır.

| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |
|---|---:|---:|---:|---:|
| MSE ensemble (5) | 3.26 ± 1.05 | 50.61 ± 2.47 | 3.53 ± 1.57 | 25.95 ± 16.15 |
| Single NLL | 6.24 ± 4.32 | 60.55 ± 19.74 | 21.87 ± 14.94 | 45.93 ± 27.86 |
| Single NLL + AT | 3.73 ± 1.23 | 53.53 ± 4.11 | 20.23 ± 3.92 | 50.43 ± 11.39 |
| NLL ensemble (5) | 4.47 ± 0.54 | 52.14 ± 6.70 | 42.93 ± 16.48 | 136.22 ± 45.38 |

## NLL ve MSE karşılaştırması

NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması **gözlendi**. Ensemble’ın tek NLL’ye göre daha düşük OOD predictive NLL vermesi **gözlendi**. Bu tanı koşusu, Figure 1 bulgusunu değerlendirmek için yetersizdir. MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.

## Aleatorik ve epistemik bileşenler

NLL ensemble’ın hold-out aleatorik varyansı in-domain **43.28 ± 24.60**, OOD **121.96 ± 70.43**. Veri üretiminde gürültü varyansı 9’dur. Grid üzerinde üye ayrışması [−4,4] içinde **42.74 ± 51.53**, dışında **698.15 ± 526.30**. Ayrışma beş modelin tahmin dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.

## Adversarial training etkisi

Tek NLL → AT ile OOD NLL **31.60 ± 14.26 → 24.72 ± 9.30**, OOD RMSE **59.17 ± 20.23 → 52.31 ± 3.54**, OOD coverage **%22.73 ± 5.94 → %21.43 ± 6.38**. Başlangıç ve minibatch seed’leri eşleştirildi.

## Seed duyarlılığı

| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |
|---|---:|---:|---:|---:|---:|
| 42 | 0.06609 | 30.30 | 15.84 | 14.01 | 6.24 |
| 123 | 0.06340 | 37.25 | 43.60 | 29.29 | 14.10 |
| 2026 | 0.07472 | 5.60 | 35.35 | 30.85 | 8.57 |

## Sınırlılıklar ve sonuç kontrolü

- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.
- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.
- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.
- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.

## Yeniden üretme

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy_v2.py --baseline-run outputs/toy_regression/20261118_010343_f310f644 --config-dir configs --output-root outputs/toy_regression_v2 --device auto --run-all-arms
    python scripts/compare_toy_v1_v2.py --run-dir results/toy_regression_v2/20261118_133543_5d8d6017

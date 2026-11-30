# Toy Regression tanı koşusu

## Amaç

Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. [Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).

## Kaynaklar ve uyarlamalar

Seed’ler **42**. Her model 3 epoch, Adam LR=0.001, batch=5 ile eğitildi. Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).

## Dört yöntem

1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.
2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.
3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.
4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.

Tablo 1 dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.

| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |
|---|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | 21.56 | 132.64 | 343.21 | 7372.20 | 7.50 | 0.00 |
| Single NLL | 21.80 | 133.27 | 149.28 | 5229.08 | 25.00 | 0.00 |
| Single NLL + AT | 21.80 | 133.27 | 149.26 | 5226.68 | 25.00 | 0.00 |
| NLL ensemble (5) | 21.61 | 132.77 | 112.28 | 3182.84 | 27.50 | 0.00 |

## Eğriler ve Figure 1

Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. Her seed’in dört paneli aynı y ölçeğini paylaşır.

| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |
|---|---:|---:|---:|---:|
| MSE ensemble (5) | 23.72 | 136.48 | 3.29 | 6.65 |
| Single NLL | 24.02 | 137.12 | 6.40 | 8.38 |
| Single NLL + AT | 24.02 | 137.12 | 6.40 | 8.38 |
| NLL ensemble (5) | 23.78 | 136.61 | 7.00 | 10.26 |

## NLL ve MSE karşılaştırması

NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması **gözlenmedi**. Ensemble’ın tek NLL’ye göre daha düşük OOD predictive NLL vermesi **gözlendi**. Figure 1 iddiası bu tanı koşusundan değerlendirilemez. MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.

## Aleatorik ve epistemik bileşenler

NLL ensemble’ın hold-out aleatorik varyansı in-domain **1.06**, OOD **1.72**. Veri üretiminde gürültü varyansı 9’dur. Grid üzerinde üye ayrışması [−4,4] içinde **0.32**, dışında **1.23**. Ayrışma beş modelin tahmin dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.

## Adversarial training etkisi

Tek NLL → AT ile OOD NLL **5229.08 → 5226.68**, OOD RMSE **133.27 → 133.27**, OOD coverage **%0.00 → %0.00**. Başlangıç ve minibatch seed’leri eşleştirildi.

## Seed duyarlılığı

| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |
|---|---:|---:|---:|---:|---:|
| 42 | 0.06609 | 0.00 | 5229.08 | 5226.68 | 3182.84 |

## Sınırlılıklar ve sonuç kontrolü

- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.
- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.
- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.
- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.

## Yeniden üretme

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy.py --config configs/toy_smoke.yaml --smoke --device cpu
    python scripts/aggregate_toy.py --run-dir outputs/toy_regression/20261118_010340_f1e4bf52

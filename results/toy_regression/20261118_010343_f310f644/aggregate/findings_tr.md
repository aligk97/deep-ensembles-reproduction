# Toy Regression ve Figure 1

## Amaç

Figure 1’in dört panelini yeniden oluşturup öğrenilen Gaussian varyansını MSE üyelerinin ayrışmasıyla ve NLL ensemble’ını tek NLL modeliyle karşılaştırdık. Makaledeki dört panel nitel bir karşılaştırmadır. Sayısal testler bu çalışmanın ek değerlendirmesidir. [Deep Ensembles, §3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474#page=6).

## Kaynaklar ve uyarlamalar

Seed’ler **42, 123, 2026**. Her model 3000 epoch, Adam LR=0.001, batch=5 ile eğitildi. Bu optimizasyon ayarları koşu konfigürasyonundan gelir. Kaynak zinciri tek ReLU katmanında 100 birimi ve x’in Uniform(−4,4) dağılımını destekler. PyTorch başlangıcı kullanıldı ve eğitim hedefleri doğal ölçeklerinde tutuldu. [PBP, §5.3](https://proceedings.mlr.press/v37/hernandez-lobatoc15.pdf#page=7).

## Dört yöntem

1. **MSE ensemble (5)** nokta tahmini öğrenir. Bant, beş üyenin popülasyon varyansına dayanır.
2. **Single NLL** Gaussian ortalaması ve koşullu varyansı öğrenir.
3. **Single NLL + AT** temiz ve FGSM ile pertürbe edilmiş girdilerdeki NLL’lerin toplamıyla eğitilir.
4. **NLL ensemble (5)** eşit ağırlıklı Gaussian karışımıdır. Grafikte ortalama ve moment varyansı, skor ve coverage için karışım yoğunluğu ve CDF kantilleri kullanılır.

Tablo 3 dış seed üzerinden ortalama ± örneklem standart sapması verir (ddof=1). Coverage yüzde olarak verilmiştir. MSE NLL ve coverage değerleri Gaussian proxy’ye dayanır.

| Yöntem | RMSE in | RMSE OOD | NLL in | NLL OOD | %95 coverage in | %95 coverage OOD |
|---|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | 5.22 ± 0.59 | 62.19 ± 4.42 | 2988.54 ± 518.32 | 36649.14 ± 32858.57 | 6.92 ± 2.97 | 0.55 ± 0.91 |
| Single NLL | 6.21 ± 0.90 | 69.46 ± 6.73 | 45.01 ± 70.65 | 31793902.09 ± 55068427.36 | 72.67 ± 0.42 | 3.73 ± 3.50 |
| Single NLL + AT | 6.20 ± 1.20 | 69.85 ± 7.65 | 3.82 ± 0.27 | 398.13 ± 544.93 | 78.43 ± 0.95 | 3.98 ± 3.35 |
| NLL ensemble (5) | 6.06 ± 1.06 | 68.91 ± 8.44 | 3.57 ± 0.31 | 99.38 ± 80.77 | 76.25 ± 4.54 | 3.43 ± 3.53 |

## Eğriler ve Figure 1

Mavi x³ eğrisi, kırmızı gözlemler ve gri ±3σ bantları özgün panel sırasını izler. Her seed’in dört paneli aynı y ölçeğini paylaşır.

| Yöntem | Temiz RMSE in | Temiz RMSE OOD | ±3σ bant genişliği in | ±3σ bant genişliği OOD |
|---|---:|---:|---:|---:|
| MSE ensemble (5) | 4.25 ± 0.82 | 63.28 ± 4.19 | 1.39 ± 0.78 | 8.62 ± 9.19 |
| Single NLL | 5.37 ± 0.89 | 70.51 ± 6.50 | 19.27 ± 2.93 | 26.75 ± 9.00 |
| Single NLL + AT | 5.34 ± 1.21 | 70.88 ± 7.42 | 21.05 ± 2.00 | 31.15 ± 9.02 |
| NLL ensemble (5) | 5.18 ± 1.14 | 69.98 ± 8.20 | 18.09 ± 2.74 | 32.28 ± 10.16 |

## NLL ve MSE karşılaştırması

NLL ensemble’ın nominal %95 coverage’a MSE proxy’den iki bölgede birden daha yakın olması **gözlendi**. Ensemble’ın tek NLL’ye göre daha düşük OOD predictive NLL vermesi **gözlendi**. Figure 1’in belirsizlik yönündeki bulgusu kısmen destekleniyor. Öğrenilen varyans ve ensemble, seçilen iki karşılaştırmada yarar sağladı. Tüm yöntemlerde OOD coverage nominal düzeyin altında kaldı. MSE proxy skorunun küçük varyansa duyarlılığı coverage ile birlikte okunmalıdır.

## Aleatorik ve epistemik bileşenler

NLL ensemble’ın hold-out aleatorik varyansı in-domain **9.43 ± 3.08**, OOD **23.79 ± 11.48**. Veri üretiminde gürültü varyansı 9’dur. Grid üzerinde üye ayrışması [−4,4] içinde **0.55 ± 0.42**, dışında **8.60 ± 6.78**. Ayrışma beş modelin tahmin dağılımını özetler. Tek modeller için epistemik ölçüm bulunmuyor.

## Adversarial training etkisi

Tek NLL → AT ile OOD NLL **31793902.09 ± 55068427.36 → 398.13 ± 544.93**, OOD RMSE **69.46 ± 6.73 → 69.85 ± 7.65**, OOD coverage **%3.73 ± 3.50 → %3.98 ± 3.35**. Başlangıç ve minibatch seed’leri eşleştirildi.

## Seed duyarlılığı

| Seed | FGSM ε | MSE proxy OOD coverage (%) | Single NLL OOD | NLL+AT OOD | Ensemble OOD NLL |
|---|---:|---:|---:|---:|---:|
| 42 | 0.06609 | 1.60 | 62.14 | 54.80 | 56.14 |
| 123 | 0.06340 | 0.00 | 199.32 | 113.14 | 192.56 |
| 2026 | 0.07472 | 0.05 | 95381444.81 | 1026.46 | 49.44 |

## Kayıtlı eğriler ve kayıp geçmişi

- Ortalamalar eğitim desteğinde kübik biçimi yaklaşık yakaladı. NLL ensemble’ın x=−6 tahminleri -114.93 ile -66.08, x=6 tahminleri 64.53 ile 106.16 arasındaydı. Gerçek uç değerler −216 ve +216. MSE bandının darlığı ve NLL ensemble bandının destek dışında genişlemesi, makalenin nitel yönüyle uyumlu. Genişleme kübik uçlardaki hatayı karşılamadı. Özgün Figure 1’in son panelinde y ekseni daha geniştir. Burada dört panel ortak y ölçeğindedir.
- Son 100 epoch ortalama eğitim kaybı, 36 üyenin 36 tanesinde 2501–2600. epoch ortalamasının altındaydı. Kayıp inişi, eğitimde ilerleme gösteriyor. OOD hatası, gözlenmeyen bölgede kübik ekstrapolasyonun ve tahmin varyansının birlikte incelenmesini gerektiriyor.
- Tek NLL’nin en büyük OOD skoru seed 2026’da 95381444.81. En küçük OOD varyansı 4.3e-06. Gaussian NLL’de karesel hata bu varyansa bölündüğü için bu seed ortalamayı sürüklüyor. AT ile minimum varyans 0.849, NLL ensemble’da minimum toplam varyans 10.7. Bu seed’de AT ve ensemble skorları sırasıyla 1026.46 ve 49.44.
- Bu inceleme kayıtlı ağırlıklar, kayıplar ve tahminlerle yapıldı. Birincil ayarlar ve test kümeleri koşudan önce belirlendi.

## Sınırlılıklar ve sonuç kontrolü

- Temiz in-domain RMSE ile kayıp eğrilerini birlikte okuyun. ReLU MLP’nin destek dışındaki uç parçaları doğrusaldır ve x³ büyümesi bu ekstrapolasyonu aşabilir.
- Coverage’ı nominal düzey ve bant genişliğiyle beraber, NLL ensemble’ı tek NLL ile eşlenen held-out noktalarında değerlendirin. Moment eşleştirmesi ayrı bir metriktir.
- Seed’ler eğitim örneklerini ve değerlendirme noktalarını değiştirir. Üç tekrar, genel OOD kalibrasyonu veya istatistiksel anlamlılık çıkarmak için yetersizdir.
- Figure 1 için ortak sayısal test sonuçları yayımlanmadı. OOD burada x’in eğitim desteği dışıdır.

## Yeniden üretme

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy.py --config configs/toy_default.yaml --output-dir outputs/toy_regression --device auto
    python scripts/aggregate_toy.py --run-dir outputs/toy_regression/20261118_010343_f310f644

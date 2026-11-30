# Toy Regression · V1 ve V2 karşılaştırması

**V1** `20261118_010343_f310f644` · **V2** `20261118_133543_5d8d6017` · **Aygıt** cpu · **Geçen süre** 163.0 sn.

108/108 yeni model, seed 42, 123 ve 2026’da tamamlandı. Her tamamlanan model 3000 epoch çalıştı. Tamamlanan modellerde 648000 Adam güncellemesi doğrulandı. V1’in bütün dosyaları ilk SHA-256 envanteriyle eşleşti. V2 eğitim, test ve grid NPZ’leri V1 ile byte düzeyinde eşlendi. Her üyenin model/shuffle seed’i ve ilk ağırlık özeti V1 ile karşılaştırıldı.

## Ayarlar ve fiilî eğitim bütçesi

| Kol | LR | Ayarlanan batch | Efektif batch | Adım / epoch | Adım / model | Tamamlanan model | Durum |
|---|---:|---:|---:|---:|---:|---:|---|
| V1 | 0.001 | 5 | 5 | 4 | 12000 | 36 (arşiv) | completed |
| V2-A | 0.1 | 5 | 5 | 4 | 12000 | 36 | completed |
| V2-B | 0.001 | 100 | 20 | 1 | 3000 | 36 | completed |
| V2-C | 0.1 | 100 | 20 | 1 | 3000 | 36 | completed |

Batch 100, 20 gözlemle tek full-batch demektir. V2-B ve V2-C her ağı epoch başına bir kez, V1 ve V2-A dört kez günceller. Ablasyon sabit veri geçişi sayısında yapıldı. V2-B için minibatch bileşimiyle birlikte güncelleme sayısı da değişti. Full-batch shuffle, farklı minibatch gradyan dizileri üretmez. Sabit Adam LR, clipping kapalı ve normalizasyon uygulanmadan çalışıldı. 0.1 ve batch 100 §3.1’in genel varsayılanlarıdır. Toy’a özgü eğitim takvimi §3.2’de verilmez. 3000 epoch ve üç seed bu çalışmanın seçimidir. [DE2017, §3.1–3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474v3#page=5).

## Test metrikleri

Değerler dış seed ortalaması ± örneklem standart sapmasıdır (ddof=1). Tek NLL ve AT, Gaussian NLL ve Gaussian kantil kullanır. NLL ensemble skorunda gerçek eşit ağırlıklı Gaussian karışım yoğunluğu, coverage’da sayısal karışım CDF kantilleri kullanıldı. MSE için varyans tabanlı Gaussian proxy ve 1e-6 tabanı uygulandı. Moment eşleştirmesi ayrı sütunlardadır. Coverage farkları yüzde puandır.

| Koşul | Kol | n | RMSE iç | RMSE OOD | NLL iç | NLL OOD | Coverage iç (%) | Coverage OOD (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | V1 | 3 | 5.22 ± 0.59 | 62.19 ± 4.42 | 2988.54 ± 518.32 | 36649.14 ± 32858.57 | 6.92 ± 2.97 | 0.55 ± 0.91 |
| MSE ensemble (5) | V2-A | 3 | 4.42 ± 0.77 | 49.36 ± 3.02 | 1378.72 ± 2067.66 | 394.00 ± 414.72 | 18.25 ± 8.88 | 24.38 ± 16.63 |
| MSE ensemble (5) | V2-B | 3 | 5.61 ± 0.69 | 68.20 ± 8.12 | 892.53 ± 542.81 | 1965.10 ± 1544.60 | 12.22 ± 1.08 | 0.13 ± 0.23 |
| MSE ensemble (5) | V2-C | 3 | 4.60 ± 0.45 | 53.10 ± 4.37 | 111.06 ± 49.36 | 560.05 ± 577.39 | 18.93 ± 2.21 | 4.02 ± 3.02 |
| Single NLL | V1 | 3 | 6.21 ± 0.90 | 69.46 ± 6.73 | 45.01 ± 70.65 | 31793902.09 ± 55068427.36 | 72.67 ± 0.42 | 3.73 ± 3.50 |
| Single NLL | V2-A | 3 | 7.02 ± 3.85 | 59.17 ± 20.23 | 37.90 ± 59.16 | 31.60 ± 14.26 | 67.72 ± 16.86 | 22.73 ± 5.94 |
| Single NLL | V2-B | 3 | 10.41 ± 0.63 | 91.71 ± 3.61 | 4.85 ± 0.44 | 125.95 ± 15.58 | 67.33 ± 9.57 | 0.00 ± 0.00 |
| Single NLL | V2-C | 3 | 5.65 ± 1.26 | 63.37 ± 9.63 | 24.82 ± 37.43 | 48.55 ± 20.01 | 81.17 ± 16.51 | 12.82 ± 11.35 |
| Single NLL + AT | V1 | 3 | 6.20 ± 1.20 | 69.85 ± 7.65 | 3.82 ± 0.27 | 398.13 ± 544.93 | 78.43 ± 0.95 | 3.98 ± 3.35 |
| Single NLL + AT | V2-A | 3 | 4.78 ± 0.93 | 52.31 ± 3.54 | 11.83 ± 13.53 | 24.72 ± 9.30 | 74.00 ± 13.41 | 21.43 ± 6.38 |
| Single NLL + AT | V2-B | 3 | 10.52 ± 0.68 | 92.24 ± 3.55 | 4.79 ± 0.48 | 121.81 ± 17.12 | 68.48 ± 9.42 | 0.00 ± 0.00 |
| Single NLL + AT | V2-C | 3 | 4.80 ± 0.99 | 58.20 ± 5.72 | 40.99 ± 65.00 | 40.25 ± 11.29 | 79.15 ± 20.03 | 11.98 ± 2.72 |
| NLL ensemble (5) | V1 | 3 | 6.06 ± 1.06 | 68.91 ± 8.44 | 3.57 ± 0.31 | 99.38 ± 80.77 | 76.25 ± 4.54 | 3.43 ± 3.53 |
| NLL ensemble (5) | V2-A | 3 | 5.40 ± 0.53 | 50.92 ± 6.40 | 3.13 ± 0.08 | 9.64 ± 4.03 | 95.80 ± 1.12 | 51.88 ± 22.94 |
| NLL ensemble (5) | V2-B | 3 | 10.29 ± 0.95 | 91.37 ± 6.48 | 4.52 ± 0.44 | 98.49 ± 29.08 | 70.80 ± 8.28 | 0.02 ± 0.03 |
| NLL ensemble (5) | V2-C | 3 | 5.86 ± 1.34 | 61.21 ± 3.45 | 3.15 ± 0.21 | 17.08 ± 14.30 | 98.00 ± 2.51 | 36.52 ± 35.02 |

## V2 − V1 eşlenik farkları

| Koşul | Kol | n çift | RMSE iç | RMSE OOD | NLL iç | NLL OOD | Coverage iç (%) | Coverage OOD (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MSE ensemble (5) | V2-A | 3 | -0.80 ± 0.26 | -12.83 ± 5.60 | -1609.81 ± 1562.79 | -36255.14 ± 32925.86 | +11.33 ± 6.94 | +23.83 ± 16.40 |
| MSE ensemble (5) | V2-B | 3 | +0.39 ± 0.56 | +6.01 ± 3.75 | -2096.01 ± 126.14 | -34684.04 ± 31334.52 | +5.30 ± 2.38 | -0.42 ± 1.04 |
| MSE ensemble (5) | V2-C | 3 | -0.61 ± 0.19 | -9.09 ± 4.99 | -2877.48 ± 532.64 | -36089.09 ± 32909.10 | +12.02 ± 4.79 | +3.47 ± 3.53 |
| Single NLL | V2-A | 3 | +0.81 ± 3.84 | -10.29 ± 22.04 | -7.10 ± 11.50 | -31793870.50 ± 55068424.11 | -4.95 ± 17.20 | +19.00 ± 8.50 |
| Single NLL | V2-B | 3 | +4.20 ± 0.80 | +22.25 ± 3.47 | -40.16 ± 70.46 | -31793776.14 ± 55068429.74 | -5.33 ± 9.96 | -3.73 ± 3.50 |
| Single NLL | V2-C | 3 | -0.56 ± 0.68 | -6.10 ± 8.88 | -20.18 ± 94.99 | -31793853.55 ± 55068416.41 | +8.50 ± 16.28 | +9.08 ± 9.56 |
| Single NLL + AT | V2-A | 3 | -1.43 ± 1.80 | -17.53 ± 8.23 | +8.01 ± 13.27 | -373.41 ± 539.26 | -4.43 ± 14.36 | +17.45 ± 6.60 |
| Single NLL + AT | V2-B | 3 | +4.32 ± 1.03 | +22.40 ± 4.65 | +0.98 ± 0.45 | -276.33 ± 545.34 | -9.95 ± 10.09 | -3.98 ± 3.35 |
| Single NLL + AT | V2-C | 3 | -1.40 ± 1.51 | -11.64 ± 12.27 | +37.18 ± 65.14 | -357.88 ± 552.84 | +0.72 ± 19.08 | +8.00 ± 1.04 |
| NLL ensemble (5) | V2-A | 3 | -0.66 ± 0.89 | -17.99 ± 14.84 | -0.44 ± 0.38 | -89.74 ± 76.97 | +19.55 ± 3.54 | +48.45 ± 25.16 |
| NLL ensemble (5) | V2-B | 3 | +4.23 ± 0.47 | +22.46 ± 2.30 | +0.95 ± 0.14 | -0.89 ± 53.04 | -5.45 ± 6.08 | -3.42 ± 3.50 |
| NLL ensemble (5) | V2-C | 3 | -0.20 ± 1.29 | -7.70 ± 9.74 | -0.42 ± 0.51 | -82.31 ± 67.18 | +21.75 ± 2.98 | +33.08 ± 35.10 |

## Belirsizlik bantları ve Figure 1

Dört panel aynı seed ve ortak x/y eksenleriyle çizildi. Mavi eğri x³, kırmızı noktalar 20 eğitim gözlemi, gri bant tahmin ortalaması ±3σ. NLL ensemble için σ karışımın moment eşleştirilmiş toplam standart sapmasıdır. Aşağıdaki uç kontrolü temiz x³ değeriyle yapılır. Test coverage merkezi %95 tahmin aralıklarından hesaplanır.

| NLL ensemble | Aleatorik iç (gerçek 9) | Epistemik grid iç | Epistemik grid OOD | Bant iç | Bant OOD | ±6 uç isabeti |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 9.43 ± 3.08 | 0.55 ± 0.42 | 8.60 ± 6.78 | 18.09 ± 2.74 | 32.28 ± 10.16 | 0/6 |
| V2-A | 43.28 ± 24.60 | 42.74 ± 51.53 | 698.15 ± 526.30 | 42.93 ± 16.48 | 136.22 ± 45.38 | 2/6 |
| V2-B | 18.85 ± 3.65 | 0.84 ± 0.25 | 10.67 ± 4.23 | 26.15 ± 2.28 | 40.33 ± 1.01 | 0/6 |
| V2-C | 82.78 ± 71.36 | 19.03 ± 21.08 | 370.99 ± 450.60 | 51.33 ± 23.41 | 113.81 ± 63.05 | 2/6 |

| NLL ensemble | Seed | OOD RMSE | OOD NLL | OOD %95 karışım coverage | OOD %95 moment coverage |
|---|---:|---:|---:|---:|---:|
| V1 | 42 | 72.62 | 56.14 | 3.25 | 3.30 |
| V1 | 123 | 74.86 | 192.56 | 0.00 | 0.00 |
| V1 | 2026 | 59.24 | 49.44 | 7.05 | 7.75 |
| V2-A | 42 | 48.01 | 6.24 | 74.05 | 74.60 |
| V2-A | 123 | 46.49 | 14.10 | 53.35 | 51.45 |
| V2-A | 2026 | 58.25 | 8.57 | 28.25 | 29.85 |
| V2-B | 42 | 93.06 | 90.63 | 0.00 | 0.00 |
| V2-B | 123 | 96.83 | 130.70 | 0.00 | 0.00 |
| V2-B | 2026 | 84.21 | 74.15 | 0.05 | 0.00 |
| V2-C | 42 | 64.52 | 5.57 | 76.85 | 74.70 |
| V2-C | 123 | 57.63 | 33.08 | 13.80 | 19.20 |
| V2-C | 2026 | 61.47 | 12.57 | 18.90 | 21.35 |

## Varyans çökmesi ve yüksek LR

108 modelin tamamı bitirildi. LR 0.1 kollarında nonfinite kayıp, ağırlık veya tahmin yüzünden duran koşu bulunmadı. Çok küçük varyans ve uç NLL değerleri aşağıda korunuyor.

| Kol | Seed | Model | En düşük OOD varyansı | ≤1e-4 (%) | OOD NLL |
|---|---:|---|---:|---:|---:|
| V1 | 2026 | Single NLL | 4.3e-06 | 19.05 | 95381444.81 |
| V1 | 2026 | Single NLL + AT | 0.849 | 0.00 | 1026.46 |
| V2-A | 123 | Single NLL | 9.9 | 0.00 | 43.60 |
| V2-A | 2026 | Single NLL + AT | 26 | 0.00 | 30.85 |
| V2-B | 123 | Single NLL | 24.9 | 0.00 | 142.72 |
| V2-B | 123 | Single NLL + AT | 26 | 0.00 | 139.51 |
| V2-C | 2026 | Single NLL | 8.02 | 0.00 | 61.19 |
| V2-C | 123 | Single NLL + AT | 12.3 | 0.00 | 52.71 |

### Eğitim kaybındaki sonlu sıçramalar

| Kol | Koşul | Seed | Üye | 500 sonrası tepe | Epoch | Aynı üyenin medyanı |
|---|---|---:|---|---:|---:|---:|
| V1 | nll_single_at | 2026 | member_0 | 16.25 | 501 | 6.83 |
| V2-A | nll_single | 42 | member_0 | 103.23 | 1513 | 2.76 |
| V2-B | nll_single_at | 2026 | member_0 | 67.27 | 501 | 15.49 |
| V2-C | nll_ensemble_5 | 42 | member_3 | 56.13 | 2943 | 2.51 |

AT satırlarında eğitim kaybı temiz ve pertürbe NLL’nin toplamıdır. Tepe değerleri optimizasyon dalgalanmasını gösterir. Tam epoch sayısına ulaşıldığı ve değerler sonlu olduğu için bu sıçramalar başarısız eğitim olarak işaretlenmedi.

## Üç ablasyonun yorumu

- **V2-A · Yalnız learning rate değişimi.** NLL ensemble OOD bant genişliği 32.28 → 136.22, coverage %3.43 → %51.88, RMSE 68.91 → 50.92, NLL 99.38 → 9.64.
- **V2-B · Yalnız batch değişimi.** NLL ensemble OOD bant genişliği 32.28 → 40.33, coverage %3.43 → %0.02, RMSE 68.91 → 91.37, NLL 99.38 → 98.49.
- **V2-C · LR ve batch birlikte.** NLL ensemble OOD bant genişliği 32.28 → 113.81, coverage %3.43 → %36.52, RMSE 68.91 → 61.21, NLL 99.38 → 17.08.

**Yalnız LR artışı.** V2-A’nın NLL ensemble coverage’ı 3/3 seed’de yükseldi ve OOD değerleri %28.25–%74.05 aralığına yayıldı. V1’e göre OOD RMSE azaldı, karışım NLL azaldı. İç coverage %95.80, ortalama iç aleatorik varyans 43.28 (veri üretiminde 9).
**Yalnız batch artışı.** V2-B, 12/12 seed × koşul karşılaştırmasında OOD RMSE’yi yükseltti. NLL ensemble’ın OOD bandı arttı, coverage azaldı. Eşit epoch’ta dört kat daha az Adam güncellemesi bu sonucun yorumuna dahildir.
**LR ve batch birlikte.** V2-C’de NLL ensemble’ın OOD bant genişliği V1’e göre arttı. Coverage seed’e göre %13.80–%76.85 oldu. V2-A ve V2-C coverage ortalamaları sırasıyla %51.88 ve %36.52. V2-C’de iç aleatorik varyans 82.78, iç coverage %98.00.

**Figure 1 sonucu.** OOD bant genişliği, coverage ve NLL birlikte değerlendirildiğinde nitel bulgu V2-A’da V1’e göre daha güçlü, V2-B’de V1’e göre daha zayıf, V2-C’de V1’e göre daha güçlü. Üç kolda da NLL ensemble OOD coverage nominal %95’in altında kaldı. Uç tahminlerin ve bantların gerçek kübiğe uzaklığı ortak eksenli grafikler ve uç nokta tablosunda görülebilir. [Özgün Figure 1](https://arxiv.org/pdf/1612.01474v3#page=6).

Bu sonuçlar seed’e göre değişir. Varyans tanıları toplam tahmini ve Gaussian bileşenlerini ayrı verir. Tek modele epistemik tahmin atanmadı. Üç seed betimsel karşılaştırma sağlar. NLL ve coverage için OOD etiketleri yalnız son değerlendirmede kullanıldı.

## Yeniden çalıştırma

Gerçekte çalıştırılan komut (arşiv daha sonra mevcut results dizinine alındı):

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 scripts/run_toy_v2.py --baseline-run outputs/toy_regression/20261118_010343_f310f644 --config-dir configs --output-root outputs/toy_regression_v2 --device auto --run-all-arms

Güncel arşiv üzerinden yeniden doğrulama:

    python scripts/compare_toy_v1_v2.py --run-dir results/toy_regression_v2/20261118_133543_5d8d6017

# Toy Regression V3 · GitHub parametre çalışması

Koşu **20261118_203659_bb6b3a0d**, aygıt **cpu**, eğitim süresi **690.3 saniye**. **14/14 kol ve 504/504 yeni model** doğrulandı. Tamamlanan modellerde **4,172,400** Adam güncellemesi var. Seed’ler 42, 123 ve 2026. V1 ve V2 eğitim, değerlendirme ve çıktı dosyaları SHA-256 envanterleriyle doğrulandı.

    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m src.toy_regression.scripts.run_toy_v3 --config src/toy_regression/configs/toy_v3.yaml --all --device auto

## Deney matrisi ve kaynaklar

LR, Adam güncellemesinin ölçeğini belirler. Batch, adımda kaç örnek kullanıldığını ve epoch başına adım sayısını değiştirir. Epoch, 20 veri noktasının kaç kez görüldüğüdür. Adam weight decay ağırlık gradyanına L2 terimi ekler ve hem ortalamayı hem varyans başlığını etkileyebilir. B1/B5/B20 sırasıyla epoch başına 20/4/1 adım. V2-B/C’de ayarlanan batch 100, efektif batch 20. Tek değişkenli yorumlar aşağıdaki eşlenik kontrollerle sınırlıdır.

| Kol | Kaynak | Gaussian LR | MSE LR | Batch ayarlı/efektif | Epoch | Decay | Adım/model |
|---|---|---:|---:|---:|---:|---:|---:|
| V1 | historical | 0.001 | 0.001 | 5/5 | 3000 | 0 | 12000 |
| V2-A | historical | 0.1 | 0.1 | 5/5 | 3000 | 0 | 12000 |
| V2-B | historical | 0.001 | 0.001 | 100/20 | 3000 | 0 | 3000 |
| V2-C | historical | 0.1 | 0.1 | 100/20 | 3000 | 0 | 3000 |
| A | R2 | 0.1 | 0.1 | 5/5 | 500 | 0 | 2000 |
| B | R1 | 0.1 | 0.1 | 1/1 | 300 | 0 | 6000 |
| C | R1 | 0.1 | 0.1 | 1/1 | 500 | 0 | 10000 |
| D | R3 | 0.1 | 0.1 | 20/20 | 200 | 0 | 200 |
| E | control | 0.1 | 0.1 | 1/1 | 3000 | 0 | 60000 |
| F | R3 | 0.1 | 0.1 | 20/20 | 200 | 4e-05 | 200 |
| G | R3 | 0.1 | 0.1 | 20/20 | 600 | 0 | 600 |
| H | control | 0.1 | 0.1 | 5/5 | 300 | 0 | 1200 |
| I | control | 0.1 | 0.1 | 5/5 | 200 | 0 | 800 |
| J | control | 0.1 | 0.1 | 20/20 | 500 | 0 | 500 |
| K | control | 0.1 | 0.1 | 5/5 | 2500 | 0 | 10000 |
| L | control | 0.1 | 0.1 | 5/5 | 3000 | 4e-05 | 12000 |
| M | control | 0.1 | 0.1 | 5/5 | 600 | 0 | 2400 |
| N | R1 | 0.1 | 0.01 | 1/1 | 500 | 0 | 10000 |

A, B/C/N ve D/F/G sırasıyla Marco, Doug ve Mpritz kaynaklarındaki ayarlardan esinlenir. N keşifseldir. Kaynak kodu denetimi, sabit commit ve hücre/satır bilgileri repo içindeki docs/toy_v3_external_sources.md ve arşivdeki source_references.json dosyalarında. Makalenin §3.1’deki genel LR ve batch varsayılanları toy’a özgü bir zamanlama vermiyor. Figure 1 nitel sonuçlar verir. [Makale §3.1–3.2 ve Figure 1](https://arxiv.org/pdf/1612.01474v3#page=5).

## Sonuçlar (ortalama ± örneklem SD)

Her satırdaki n, eşlenik dış seed sayısıdır. V1, V2 ve V3 aynı gürültülü 2000 ID ve 2000 OOD test örneğini kullanır. NLL tek modellerde Gaussian, NLL ensemble’da gerçek eşit ağırlıklı karışım, MSE’de 1e-6 tabanlı Gaussian proxy’dir. Aralıklar sırasıyla Gaussian, karışım CDF kantili ve Gaussian proxy ile elde edildi. %95, merkezi aralığı ifade eder. Figure 1’deki ±3σ, karışımın momentleriyle oluşturulmuş ayrı bir görsel banttır.

### MSE ensemble (5)

| Kol | n | RMSE ID | RMSE OOD | NLL ID | NLL OOD | %95 ID | %95 OOD |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 3 | 5.22 ± 0.59 | 62.19 ± 4.42 | 2988.54 ± 518.32 | 36649.14 ± 32858.57 | 6.92 ± 2.97 | 0.55 ± 0.91 |
| V2-A | 3 | 4.42 ± 0.77 | 49.36 ± 3.02 | 1378.72 ± 2067.66 | 394.00 ± 414.72 | 18.25 ± 8.88 | 24.38 ± 16.63 |
| V2-B | 3 | 5.61 ± 0.69 | 68.20 ± 8.12 | 892.53 ± 542.81 | 1965.10 ± 1544.60 | 12.22 ± 1.08 | 0.13 ± 0.23 |
| V2-C | 3 | 4.60 ± 0.45 | 53.10 ± 4.37 | 111.06 ± 49.36 | 560.05 ± 577.39 | 18.93 ± 2.21 | 4.02 ± 3.02 |
| A | 3 | 4.51 ± 0.94 | 53.03 ± 4.06 | 48.72 ± 9.81 | 53.27 ± 22.39 | 42.82 ± 12.83 | 23.07 ± 16.45 |
| B | 3 | 4.79 ± 0.34 | 56.41 ± 5.27 | 135.19 ± 192.82 | 59.41 ± 33.59 | 34.90 ± 5.04 | 5.50 ± 4.75 |
| C | 3 | 4.61 ± 0.74 | 54.95 ± 0.37 | 47.37 ± 39.02 | 54.38 ± 13.76 | 49.20 ± 19.69 | 11.72 ± 15.19 |
| D | 3 | 4.64 ± 1.08 | 55.55 ± 3.66 | 4093.05 ± 4251.66 | 6759.07 ± 8056.58 | 11.27 ± 6.00 | 1.42 ± 1.35 |
| E | 3 | 5.95 ± 1.05 | 57.05 ± 6.75 | 123.30 ± 189.55 | 126.85 ± 136.31 | 47.57 ± 19.52 | 22.62 ± 7.29 |
| F | 3 | 4.57 ± 0.95 | 54.84 ± 3.61 | 2891.95 ± 4397.21 | 5358.60 ± 8957.94 | 12.92 ± 8.94 | 3.25 ± 3.70 |
| G | 3 | 4.69 ± 0.98 | 52.88 ± 2.88 | 1766.27 ± 2488.32 | 8000.13 ± 12587.44 | 12.33 ± 2.76 | 1.60 ± 1.04 |
| H | 3 | 4.77 ± 1.16 | 55.15 ± 3.86 | 137.15 ± 150.19 | 166.14 ± 168.18 | 29.87 ± 7.11 | 6.55 ± 5.28 |
| I | 3 | 4.94 ± 0.70 | 59.24 ± 4.59 | 164.91 ± 44.22 | 131.78 ± 66.18 | 29.08 ± 6.90 | 8.67 ± 3.02 |
| J | 3 | 4.61 ± 0.85 | 52.83 ± 2.99 | 14141.58 ± 23823.73 | 3383.35 ± 2887.41 | 10.65 ± 6.45 | 1.72 ± 2.01 |
| K | 3 | 4.42 ± 0.86 | 50.28 ± 2.25 | 238.20 ± 289.76 | 330.68 ± 462.60 | 25.97 ± 14.20 | 28.60 ± 20.21 |
| L | 3 | 4.35 ± 0.70 | 49.49 ± 2.28 | 313.25 ± 254.89 | 76.94 ± 50.51 | 19.17 ± 2.63 | 19.93 ± 15.67 |
| M | 3 | 4.50 ± 0.91 | 52.79 ± 5.33 | 213.17 ± 212.04 | 96.34 ± 32.42 | 28.87 ± 9.07 | 20.38 ± 21.25 |
| N | 3 | 4.47 ± 0.95 | 54.34 ± 6.41 | 400.99 ± 270.06 | 1259.65 ± 260.09 | 19.78 ± 10.43 | 8.78 ± 6.98 |

### Single NLL

| Kol | n | RMSE ID | RMSE OOD | NLL ID | NLL OOD | %95 ID | %95 OOD |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 3 | 6.21 ± 0.90 | 69.46 ± 6.73 | 45.01 ± 70.65 | 31793902.09 ± 55068427.36 | 72.67 ± 0.42 | 3.73 ± 3.50 |
| V2-A | 3 | 7.02 ± 3.85 | 59.17 ± 20.23 | 37.90 ± 59.16 | 31.60 ± 14.26 | 67.72 ± 16.86 | 22.73 ± 5.94 |
| V2-B | 3 | 10.41 ± 0.63 | 91.71 ± 3.61 | 4.85 ± 0.44 | 125.95 ± 15.58 | 67.33 ± 9.57 | 0.00 ± 0.00 |
| V2-C | 3 | 5.65 ± 1.26 | 63.37 ± 9.63 | 24.82 ± 37.43 | 48.55 ± 20.01 | 81.17 ± 16.51 | 12.82 ± 11.35 |
| A | 3 | 6.40 ± 2.26 | 64.71 ± 13.84 | 4.06 ± 1.18 | 36.12 ± 22.61 | 81.32 ± 16.45 | 16.65 ± 4.89 |
| B | 3 | 7.51 ± 1.27 | 69.38 ± 5.85 | 4.07 ± 0.79 | 13.55 ± 5.14 | 88.98 ± 10.09 | 24.00 ± 19.79 |
| C | 3 | 9.45 ± 6.40 | 60.82 ± 4.46 | 6.84 ± 4.95 | 16.26 ± 2.90 | 78.17 ± 20.16 | 24.48 ± 5.42 |
| D | 3 | 8.34 ± 0.49 | 82.74 ± 5.39 | 3.47 ± 0.07 | 36.50 ± 7.66 | 91.57 ± 2.60 | 2.07 ± 1.58 |
| E | 3 | 173.62 ± 277.72 | 139.22 ± 118.23 | 31.99 ± 47.86 | 57.23 ± 51.71 | 53.68 ± 42.48 | 22.92 ± 23.06 |
| F | 3 | 12.60 ± 2.84 | 81.59 ± 30.50 | 3.79 ± 0.20 | 30.63 ± 21.77 | 95.67 ± 6.36 | 18.90 ± 29.46 |
| G | 3 | 5.25 ± 1.51 | 58.81 ± 10.83 | 4.10 ± 1.63 | 36.44 ± 15.88 | 85.17 ± 13.84 | 16.63 ± 4.25 |
| H | 3 | 5.75 ± 1.23 | 60.01 ± 7.34 | 3.69 ± 0.50 | 37.04 ± 5.19 | 77.97 ± 3.97 | 14.05 ± 7.20 |
| I | 3 | 6.14 ± 1.08 | 66.07 ± 0.58 | 3.44 ± 0.45 | 54.29 ± 25.99 | 83.50 ± 13.74 | 8.07 ± 7.08 |
| J | 3 | 5.22 ± 1.64 | 61.27 ± 10.30 | 3.36 ± 0.48 | 34.02 ± 5.32 | 86.42 ± 3.28 | 12.87 ± 3.02 |
| K | 3 | 7.35 ± 3.80 | 58.44 ± 21.88 | 18.17 ± 24.95 | 22.89 ± 10.12 | 73.30 ± 16.72 | 21.52 ± 3.84 |
| L | 3 | 109.06 ± 143.30 | 267.23 ± 212.37 | 13.12 ± 14.43 | 32.26 ± 38.24 | 66.37 ± 49.08 | 35.77 ± 31.18 |
| M | 3 | 5.82 ± 2.05 | 60.16 ± 13.65 | 3.49 ± 0.21 | 42.36 ± 26.41 | 81.98 ± 15.46 | 19.67 ± 4.31 |
| N | 3 | 9.45 ± 6.40 | 60.82 ± 4.46 | 6.84 ± 4.95 | 16.26 ± 2.90 | 78.17 ± 20.16 | 24.48 ± 5.42 |

### Single NLL + AT

| Kol | n | RMSE ID | RMSE OOD | NLL ID | NLL OOD | %95 ID | %95 OOD |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 3 | 6.20 ± 1.20 | 69.85 ± 7.65 | 3.82 ± 0.27 | 398.13 ± 544.93 | 78.43 ± 0.95 | 3.98 ± 3.35 |
| V2-A | 3 | 4.78 ± 0.93 | 52.31 ± 3.54 | 11.83 ± 13.53 | 24.72 ± 9.30 | 74.00 ± 13.41 | 21.43 ± 6.38 |
| V2-B | 3 | 10.52 ± 0.68 | 92.24 ± 3.55 | 4.79 ± 0.48 | 121.81 ± 17.12 | 68.48 ± 9.42 | 0.00 ± 0.00 |
| V2-C | 3 | 4.80 ± 0.99 | 58.20 ± 5.72 | 40.99 ± 65.00 | 40.25 ± 11.29 | 79.15 ± 20.03 | 11.98 ± 2.72 |
| A | 3 | 5.40 ± 1.28 | 58.27 ± 1.70 | 3.64 ± 0.36 | 40.67 ± 12.28 | 79.90 ± 2.56 | 12.30 ± 10.38 |
| B | 3 | 5.72 ± 1.28 | 58.29 ± 10.11 | 3.49 ± 0.07 | 16.82 ± 4.15 | 81.78 ± 2.30 | 14.87 ± 5.97 |
| C | 3 | 7.52 ± 4.49 | 57.43 ± 7.72 | 4.26 ± 1.05 | 15.69 ± 0.88 | 77.83 ± 2.61 | 27.98 ± 19.19 |
| D | 3 | 8.43 ± 0.65 | 83.05 ± 5.91 | 3.48 ± 0.09 | 36.03 ± 7.99 | 91.78 ± 2.85 | 2.25 ± 1.69 |
| E | 3 | 5.32 ± 0.78 | 53.28 ± 10.88 | 3.30 ± 0.22 | 17.81 ± 1.08 | 85.00 ± 5.22 | 22.55 ± 12.08 |
| F | 3 | 9.73 ± 6.97 | 73.00 ± 18.75 | 27.78 ± 42.13 | 362167820.19 ± 478907511.54 | 91.65 ± 3.77 | 5.35 ± 3.43 |
| G | 3 | 5.00 ± 1.29 | 58.99 ± 9.66 | 4.33 ± 2.01 | 37.75 ± 7.44 | 84.90 ± 10.25 | 14.03 ± 2.27 |
| H | 3 | 4.74 ± 0.21 | 58.65 ± 1.56 | 3.07 ± 0.07 | 39.45 ± 11.81 | 86.55 ± 4.96 | 11.60 ± 8.62 |
| I | 3 | 5.81 ± 1.21 | 65.42 ± 3.74 | 3.44 ± 0.60 | 47.37 ± 24.42 | 84.38 ± 13.01 | 8.82 ± 5.69 |
| J | 3 | 5.03 ± 1.36 | 60.45 ± 9.75 | 7.18 ± 6.81 | 35.88 ± 3.23 | 83.27 ± 3.65 | 12.68 ± 2.31 |
| K | 3 | 5.12 ± 1.71 | 51.84 ± 2.12 | 12.52 ± 10.01 | 22.82 ± 0.35 | 72.53 ± 9.26 | 22.83 ± 2.43 |
| L | 3 | 66.30 ± 103.67 | 466.78 ± 689.00 | 10.31 ± 8.04 | 52.13 ± 30.09 | 83.10 ± 19.72 | 33.83 ± 16.35 |
| M | 3 | 5.14 ± 1.55 | 56.47 ± 4.40 | 5.03 ± 2.92 | 40.20 ± 14.61 | 78.13 ± 3.19 | 11.82 ± 7.10 |
| N | 3 | 7.52 ± 4.49 | 57.43 ± 7.72 | 4.26 ± 1.05 | 15.69 ± 0.88 | 77.83 ± 2.61 | 27.98 ± 19.19 |

### NLL ensemble (5)

| Kol | n | RMSE ID | RMSE OOD | NLL ID | NLL OOD | %95 ID | %95 OOD |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 3 | 6.06 ± 1.06 | 68.91 ± 8.44 | 3.57 ± 0.31 | 99.38 ± 80.77 | 76.25 ± 4.54 | 3.43 ± 3.53 |
| V2-A | 3 | 5.40 ± 0.53 | 50.92 ± 6.40 | 3.13 ± 0.08 | 9.64 ± 4.03 | 95.80 ± 1.12 | 51.88 ± 22.94 |
| V2-B | 3 | 10.29 ± 0.95 | 91.37 ± 6.48 | 4.52 ± 0.44 | 98.49 ± 29.08 | 70.80 ± 8.28 | 0.02 ± 0.03 |
| V2-C | 3 | 5.86 ± 1.34 | 61.21 ± 3.45 | 3.15 ± 0.21 | 17.08 ± 14.30 | 98.00 ± 2.51 | 36.52 ± 35.02 |
| A | 3 | 5.10 ± 0.75 | 60.09 ± 7.39 | 3.15 ± 0.09 | 20.15 ± 7.54 | 92.32 ± 8.73 | 16.53 ± 8.00 |
| B | 3 | 5.48 ± 0.90 | 59.43 ± 2.84 | 3.12 ± 0.10 | 11.92 ± 2.48 | 92.03 ± 7.06 | 22.90 ± 7.12 |
| C | 3 | 5.63 ± 1.52 | 55.37 ± 3.37 | 3.14 ± 0.09 | 12.35 ± 1.78 | 92.78 ± 6.49 | 34.53 ± 13.79 |
| D | 3 | 8.71 ± 0.75 | 85.16 ± 4.84 | 3.46 ± 0.12 | 31.13 ± 8.04 | 93.08 ± 4.16 | 2.77 ± 1.89 |
| E | 3 | 39.06 ± 51.26 | 74.65 ± 12.13 | 3.42 ± 0.31 | 13.06 ± 3.68 | 92.97 ± 1.48 | 28.22 ± 22.46 |
| F | 3 | 10.01 ± 2.21 | 73.79 ± 16.94 | 3.50 ± 0.25 | 16.89 ± 9.98 | 96.77 ± 3.28 | 29.33 ± 40.78 |
| G | 3 | 5.36 ± 1.40 | 64.32 ± 7.89 | 3.08 ± 0.13 | 24.52 ± 10.76 | 94.08 ± 6.01 | 13.42 ± 6.10 |
| H | 3 | 4.67 ± 0.51 | 58.39 ± 4.88 | 3.04 ± 0.06 | 17.53 ± 5.35 | 93.18 ± 8.23 | 20.13 ± 9.76 |
| I | 3 | 5.46 ± 0.91 | 65.19 ± 5.22 | 3.10 ± 0.11 | 18.86 ± 9.37 | 92.85 ± 10.29 | 12.32 ± 11.18 |
| J | 3 | 5.92 ± 1.45 | 68.99 ± 8.54 | 3.08 ± 0.14 | 23.57 ± 10.25 | 94.22 ± 4.65 | 10.73 ± 5.02 |
| K | 3 | 6.65 ± 0.62 | 57.77 ± 7.24 | 3.12 ± 0.05 | 8.66 ± 1.30 | 97.07 ± 2.92 | 43.33 ± 10.95 |
| L | 3 | 62.38 ± 7.22 | 173.32 ± 80.85 | 5.03 ± 0.16 | 6.92 ± 0.73 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| M | 3 | 5.13 ± 1.36 | 57.36 ± 9.80 | 3.13 ± 0.04 | 21.31 ± 9.95 | 90.28 ± 6.59 | 21.05 ± 5.64 |
| N | 3 | 5.63 ± 1.52 | 55.37 ± 3.37 | 3.14 ± 0.09 | 12.35 ± 1.78 | 92.78 ± 6.49 | 34.53 ± 13.79 |

## Parametrelerin eşlenik etkileri

Aşağıdaki tablolar NLL ensemble’ı örnekler. Dört yöntem ve üç seed’in her biri için tüm eşlenik farklar paired_differences.csv dosyasında. Tablo karşılaştırmalarında pozitif coverage farkı daha çok kapsanan hedef demektir. Nominale uzaklık ayrıca değerlendirilir.

| Kontrol | Sol − sağ | Δ RMSE ID | Δ RMSE OOD | Δ NLL ID | Δ NLL OOD | Δ coverage OOD (yp) | Δ aleatorik ID |
|---|---|---:|---:|---:|---:|---:|---:|
| Epoch B5 | V2-A − I | -0.06 ± 1.13 | -14.27 ± 10.95 | +0.03 ± 0.19 | -9.23 ± 6.53 | +39.57 ± 31.21 | -8.29 ± 41.79 |
| Epoch B5 | A − H | +0.43 ± 0.25 | +1.70 ± 5.49 | +0.11 ± 0.03 | +2.61 ± 5.61 | -3.60 ± 3.23 | +8.91 ± 9.52 |
| Epoch B5 | V2-A − K | -1.25 ± 0.45 | -6.85 ± 5.71 | +0.01 ± 0.11 | +0.97 ± 4.31 | +8.55 ± 23.15 | -20.18 ± 56.17 |
| Batch E500 | C − A | +0.53 ± 0.98 | -4.71 ± 6.22 | -0.02 ± 0.11 | -7.79 ± 5.81 | +18.00 ± 14.19 | -21.06 ± 43.85 |
| Batch E500 | A − J | -0.82 ± 0.97 | -8.90 ± 7.48 | +0.08 ± 0.18 | -3.42 ± 4.51 | +5.80 ± 4.70 | +18.02 ± 47.08 |
| Batch E300 | B − H | +0.81 ± 0.40 | +1.04 ± 2.09 | +0.08 ± 0.15 | -5.61 ± 3.81 | +2.77 ± 3.61 | +11.87 ± 11.02 |
| Batch E200 | D − I | +3.24 ± 1.05 | +19.97 ± 3.96 | +0.35 ± 0.02 | +12.27 ± 1.51 | -9.55 ± 9.30 | -0.64 ± 44.21 |
| Batch E600 | G − M | +0.23 ± 0.62 | +6.96 ± 6.18 | -0.05 ± 0.12 | +3.21 ± 1.37 | -7.63 ± 1.23 | -14.62 ± 41.87 |
| Batch E3000 | E − V2-A | +33.65 ± 51.43 | +23.73 ± 8.53 | +0.28 ± 0.35 | +3.43 ± 4.05 | -23.67 ± 43.14 | +300.26 ± 480.57 |
| 10.000 adım | C − K | -1.02 ± 1.48 | -2.39 ± 7.52 | +0.02 ± 0.12 | +3.69 ± 2.08 | -8.80 ± 19.07 | -32.54 ± 50.75 |
| Decay B20 | F − D | +1.30 ± 2.96 | -11.37 ± 13.20 | +0.05 ± 0.37 | -14.24 ± 2.88 | +26.57 ± 38.93 | +51.20 ± 47.73 |
| Decay B5 | L − V2-A | +56.97 ± 6.92 | +122.40 ± 84.07 | +1.90 ± 0.13 | -2.72 ± 4.28 | +48.12 ± 22.94 | +4665.23 ± 2001.26 |
| Doug epoch | C − B | +0.15 ± 0.73 | -4.05 ± 1.02 | +0.01 ± 0.11 | +0.43 ± 2.68 | +11.63 ± 17.62 | -24.02 ± 45.65 |
| Mpritz epoch | G − D | -3.35 ± 1.76 | -20.84 ± 7.15 | -0.38 ± 0.19 | -6.61 ± 2.73 | +10.65 ± 4.39 | -20.24 ± 8.25 |
| Tarihsel LR | V2-A − V1 | -0.66 ± 0.89 | -17.99 ± 14.84 | -0.44 ± 0.38 | -89.74 ± 76.97 | +48.45 ± 25.16 | +33.84 ± 22.20 |

- **Epoch.** Batch 5’te 200/300/500/600/2500/3000 epoch sırasıyla in-domain RMSE I 5.46 → H 4.67 → A 5.10 → M 5.13 → K 6.65 → V2-A 5.40. OOD NLL dizisi I 18.86 → H 17.53 → A 20.15 → M 21.31 → K 8.66 → V2-A 9.64. Kayıp eğrileri epoch ve Adam güncellemesi eksenlerinde ayrı çizildi.
- **Batch.** 500 epoch’ta B1/B5/B20 için Adam adımı 10.000/2.000/500. OOD RMSE C 55.37 → A 60.09 → J 68.99. OOD coverage (%) C 34.53 → A 16.53 → J 10.73. 10.000 adım eşlemesinde C/K OOD NLL C 12.35 → K 8.66. C 500, K 2500 veri geçişi yapar.
- **Decay.** B20 E200’de D → F iç aleatorik varyansı D 50.92 → F 102.13, OOD karışım NLL D 31.13 → F 16.89. B5 E3000’de V2-A → L için aynı iki ölçüm V2-A 43.28 → L 4708.51 ve V2-A 9.64 → L 6.92. Gerçek veri gürültüsü varyansı 9.
- **En uzun B1 koşusu.** E ile V2-A 3000 veri geçişini paylaşır. Adam adımları 60,000 ve 12,000. E → V2-A OOD coverage (%) E 28.22 → V2-A 51.88.
- **Karma LR kontrolü.** C → N MSE ID RMSE 4.61 → 4.47, OOD RMSE 54.95 → 54.34. Gaussian modellerin 9 seed × yöntem eşinin 9/9’u grid, ID ve OOD tahminlerinde birebir eşleşti. N dört yöntemin ortak LR karşılaştırmasına katılmaz.

## Coverage, genişlik ve gürültü tahmini

| NLL ensemble | ID ort. aleatorik | ID medyan aleatorik | ID %95 genişlik | OOD %95 genişlik | OOD 50/80/90/95 (%) | OOD 4 düzey MAE (yp) | grid epistemik ID/OOD | uç isabeti |
|---|---:|---:|---:|---:|---|---:|---|---:|
| V1 | 9.43 | 8.00 | 12.08 | 21.49 | 0.48/1.55/2.43/3.43 | 76.78 | 0.55/8.60 | 0/6 |
| V2-A | 43.28 | 20.89 | 28.75 | 81.13 | 21.20/39.70/46.67/51.88 | 38.89 | 42.74/698.15 | 2/6 |
| V2-B | 18.85 | 18.13 | 17.19 | 26.19 | 0.00/0.00/0.00/0.02 | 78.75 | 0.84/10.67 | 0/6 |
| V2-C | 82.78 | 41.32 | 37.00 | 77.72 | 6.25/16.23/28.88/36.52 | 56.78 | 19.03/370.99 | 2/6 |
| A | 51.98 | 28.36 | 27.14 | 50.77 | 1.83/6.07/10.52/16.53 | 70.01 | 7.90/113.35 | 0/6 |
| B | 54.94 | 41.11 | 29.39 | 58.01 | 4.40/10.62/16.55/22.90 | 65.13 | 6.25/82.22 | 0/6 |
| C | 30.92 | 25.08 | 27.00 | 59.60 | 12.10/25.23/29.87/34.53 | 53.32 | 22.38/161.36 | 1/6 |
| D | 50.92 | 48.08 | 27.86 | 45.81 | 0.00/0.15/0.92/2.77 | 77.79 | 2.34/32.60 | 0/6 |
| E | 343.54 | 299.33 | 205.97 | 152.77 | 2.40/13.08/21.52/28.22 | 62.45 | 13172.92/3519.20 | 3/6 |
| F | 102.13 | 89.62 | 53.71 | 95.83 | 9.22/22.43/25.78/29.33 | 57.06 | 168.55/726.54 | 2/6 |
| G | 30.69 | 25.85 | 22.89 | 49.78 | 2.18/6.72/10.20/13.42 | 70.62 | 4.17/125.72 | 0/6 |
| H | 43.07 | 25.18 | 25.96 | 53.42 | 4.10/9.08/13.32/20.13 | 67.09 | 6.00/136.90 | 0/6 |
| I | 51.56 | 32.23 | 27.90 | 52.80 | 0.88/3.92/7.87/12.32 | 72.50 | 4.77/97.65 | 0/6 |
| J | 33.96 | 29.69 | 24.04 | 51.58 | 1.17/4.50/7.28/10.73 | 72.83 | 5.90/125.24 | 0/6 |
| K | 63.46 | 33.49 | 32.08 | 75.27 | 18.60/30.55/35.70/43.33 | 46.70 | 21.00/434.71 | 1/6 |
| L | 4708.51 | 4428.09 | 485.27 | 1296.44 | 59.92/98.10/100.00/100.00 | 14.42 | 19860.92/342521.52 | 6/6 |
| M | 45.31 | 24.86 | 24.99 | 50.57 | 5.58/11.62/16.35/21.05 | 65.10 | 5.31/112.12 | 0/6 |
| N | 30.92 | 25.08 | 27.00 | 59.60 | 12.10/25.23/29.87/34.53 | 53.32 | 22.38/161.36 | 1/6 |

V1 NLL ensemble’da ID/OOD %95 coverage %76.25/%3.43. V2-A’da %95.80/%51.88. V2-A ID aleatorik ortalaması 43.28. Aralık kapsaması, aralık genişliği ve gerçek gürültü varyansından sapma ayrı göstergeler. ±6 isabetleri endpoint_bands.csv içinde temiz ±216 hedefiyle karşılaştırılır. Sol ve sağ OOD coverage ayrı ölçülür. Aleatorik std, medyan ve 4,5 altı/18 üstü oranları seed bazındaki metriklerde.

## Metrik bazında betimsel sıralama

Yalnız A–M ve n=3 kullanıldı. RMSE/NLL için minimum, %95 için nominale en yakın, dört coverage düzeyi için ortalama mutlak calibration error minimumu kullanıldı. OOD sıralaması test sonrası betimseldir. Aynı dağılım ailesi içinde karşılaştırıldı.

| Yöntem | Bölge | RMSE en düşük | NLL en düşük | %95’e en yakın | 4 düzey coverage MAE en düşük |
|---|---|---|---|---|---|
| MSE ensemble (5) | in | L (4.35) | C (47.37) | C (49.20) | C (40.90) |
| MSE ensemble (5) | ood | L (49.49) | A (53.27) | K (28.60) | K (58.20) |
| Single NLL | in | J (5.22) | J (3.36) | F (95.67) | D (4.20) |
| Single NLL | ood | K (58.44) | B (13.55) | L (35.77) | L (55.76) |
| Single NLL + AT | in | H (4.74) | H (3.07) | D (91.78) | D (4.10) |
| Single NLL + AT | ood | K (51.84) | C (15.69) | L (33.83) | L (54.10) |
| NLL ensemble (5) | in | H (4.67) | H (3.04) | J (94.22) | E (2.80) |
| NLL ensemble (5) | ood | C (55.37) | L (6.92) | L (100.00) | L (14.42) |

## Figure 1’in hangi bulguları yeniden görüldü?

- **Öğrenilmiş varyans.** NLL ensemble’ın OOD coverage’ı MSE proxy’den 12/13 birincil kolda nominal %95’e daha yakındı. MSE nokta tahmininin RMSE’si ile tahmin aralığının kapsaması farklı soruları yanıtlıyor.
- **Ensemble ve AT.** Ensemble OOD karışım NLL’si tek Gaussian NLL’den 13/13 tam birincil kolda daha düşüktü. FGSM AT, tek NLL’ye göre 6/13 kolda OOD NLL’yi düşürdü. Bu karşılaştırmalarda her dağılım için kendi yoğunluğunun log skoru kullanıldı.
- **Eğitim desteği dışında epistemik bileşen.** NLL ensemble ayrışması 12/13 tam birincil kolda grid OOD’de grid ID’den büyüktü. Nominal OOD %95’e en yakın V3 ensemble sonucu L (100.00). Uç nokta hataları ve ±3σ kapsaması ortak eksenli grafiklerde görünür. ReLU MLP’nin uç parçaları doğrusaldır.
- **V2-A’ya göre ilerleme.** Ensemble OOD %95 hedefine daha yakın kollar L. Daha düşük OOD NLL olanlar K, L. Daha düşük OOD RMSE olanlar yok. Bu listeler aynı performans ölçütünü temsil etmez.
- **Coverage ile varyans şişmesi.** V2-A → L için OOD %95 coverage %51.88 → %100.00, %95 genişlik 81.13 → 1296.44, RMSE 50.92 → 173.32. L’nin ID aleatorik varyansı 4708.51 (gerçek 9) ve ID nominal %50 coverage’ı %96.22. Nominal %95’e tek başına yakınlık bu davranışı saklayabilir.
- **Genel hüküm.** Figure 1’in nitel bulgusu **kısmen desteklendi**. Hiçbir tam birincil kolun dört nominal düzeyde ortalama mutlak OOD coverage hatası 5 yüzde puan veya altına inemedi. Coverage artışı, aleatorik varyans ve genişlikle birlikte okunmalı. Makalede aynı test splitleri için sayısal Figure 1 tablosu yoktur.

## Sonlu sıçramalar, çökme ve gerçek başarısızlıklar

Tüm kollar tamamlandı. Başarısız V3 koşulu yok. Aşağıda sonlu kayıp sıçramaları ve tahmin varyansının tabana yaklaştığı durumlar gösteriliyor.

| Örnek | Seed | Koşul | OOD NLL | 3-seed medyan | 3-seed ortalaması |
|---|---:|---|---:|---:|---:|
| V1 | 2026 | nll_single | 95381444.81 | 199.32 | 31793902.09 |
| V1 | 2026 | nll_single_at | 1026.46 | 113.14 | 398.13 |
| V1 | 123 | nll_single | 199.32 | 199.32 | 31793902.09 |
| F | 123 | nll_single_at | 905160945.26 | 181342389.80 | 362167820.19 |
| F | 42 | nll_single_at | 181342389.80 | 181342389.80 | 362167820.19 |
| F | 2026 | nll_single_at | 125.52 | 181342389.80 | 362167820.19 |

10× taban toleransına giren en büyük oran %84.30, F seed 123 nll_single_at ood_left (predictive_total, minimum 1e-06). Tüm bölge ve bileşenler variance_diagnostics.csv dosyasındadır.

50. epoch sonrası en büyük sonlu Gaussian eğitim kaybı 79198142464.00, L seed 42, nll_single_at üye 0 epoch 2708. Aynı geçmişin medyanı 10.26. AT eğitimi iki kaybın toplamını kaydeder.

En yüksek V3 ensemble üye ID RMSE’si 494.18 (E, seed 2026, üye 0). Üyenin ortalama aleatorik varyansı 4449.60. Diğer üyelerin RMSE’leri 4.93 ile 6.03 arasında. Ensemble ortalamasının RMSE’si 98.12, karışımın NLL’si 3.65. Karışım yoğunluğunda diğer üyeler hedefe olasılık verebilir. Tahmin ortalamasında aykırı üyenin ağırlığı 1/5’tir.

## Dosyalar ve okuma sırası

all_arms_metrics_by_seed.csv üç tekil değeri, all_arms_mean_std.csv ortalama, örneklem SD ve medyanı, paired_differences.csv eşlenik farkları verir. Epoch ve adım grafikleri eğitim bütçesini, coverage_vs_width ve coverage_by_region aralıkları karşılaştırır. Ortak eksenli Figure 1 grafiklerinde tüm bantlar görünür. Ek zoom panellerinin kuyrukları açıkça kırpma etiketiyle gösterilir. limitations_tr.md yorum sınırlarını özetler.

# Deney sonuçları

| Dizin | İçerik |
|---|---|
| [figures/](figures/) | V1 Figure 1 çizimi, V1–V2 karşılaştırmaları ve seçili V3 grafikleri |
| [metrics/](metrics/) | Seçili CSV ve LaTeX tabloları |
| `toy_regression/` | V1 tam koşusu, smoke koşusu ve mevcut `Arşiv.zip` |
| `toy_regression_v2/` | V2’nin üç kolu, ham kayıtlar ve Türkçe karşılaştırma |
| `toy_regression_v3/` | V3’ün 14 kolu, preflight ve V1–V2–V3 karşılaştırması |

V1 referansı `toy_regression/20261118_010343_f310f644/`, V2 koşusu
`toy_regression_v2/20261118_133543_5d8d6017/`, V3 koşusu
`toy_regression_v3/20261118_203659_bb6b3a0d/` dizinindedir. Tam koşu
arşivleri yereldir. Seçili rapor çıktıları ilk repo yapısındaki
`figures/` ve `metrics/` dizinlerindedir. LaTeX şablonuna ekleme yolları
[V1 rapor dosyaları](toy_v1_report_assets.md) sayfasında yer alır.

Eski manifest ve loglarda çalıştırma anındaki yollar korunur. Güncel
doğrulama komutları [ana README](../README.md) dosyasındadır. V2 doğrulayıcısı
taşınan V1 arşivini koşu kimliğine göre bulur ve SHA-256 envanterini kontrol eder.

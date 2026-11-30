# Deney sonuçları

| Dizin | İçerik |
|---|---|
| [figures/](figures/) | V1’in Figure 1 çizimi ve V1–V2 ortak eksenli karşılaştırmalar |
| [metrics/](metrics/) | CSV, LaTeX, seed bazlı metrikler ve eşlenik farklar |
| `toy_regression/` | V1 tam koşusu, smoke koşusu ve mevcut `Arşiv.zip` |
| `toy_regression_v2/` | V2’nin üç kolu, ham kayıtlar ve Türkçe karşılaştırma |

V1 referansı `toy_regression/20261118_010343_f310f644/`, V2 koşusu
`toy_regression_v2/20261118_133543_5d8d6017/` dizinindedir. Tam koşu
arşivleri yereldir. Seçili rapor çıktıları ilk repo yapısındaki
`figures/` ve `metrics/` dizinlerindedir. LaTeX şablonuna ekleme yolları
[V1 rapor dosyaları](toy_v1_report_assets.md) sayfasında yer alır.

Eski manifest ve loglarda çalıştırma anındaki yollar korunur. Güncel
doğrulama komutları [ana README](../README.md) dosyasındadır. V2 doğrulayıcısı
taşınan V1 arşivini koşu kimliğine göre bulur ve SHA-256 envanterini kontrol eder.

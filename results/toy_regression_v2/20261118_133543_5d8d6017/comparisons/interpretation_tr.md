# Figure 1 yorumu

## Üç ablasyonun yorumu

- **V2-A · Yalnız learning rate değişimi.** NLL ensemble OOD bant genişliği 32.28 → 136.22, coverage %3.43 → %51.88, RMSE 68.91 → 50.92, NLL 99.38 → 9.64.
- **V2-B · Yalnız batch değişimi.** NLL ensemble OOD bant genişliği 32.28 → 40.33, coverage %3.43 → %0.02, RMSE 68.91 → 91.37, NLL 99.38 → 98.49.
- **V2-C · LR ve batch birlikte.** NLL ensemble OOD bant genişliği 32.28 → 113.81, coverage %3.43 → %36.52, RMSE 68.91 → 61.21, NLL 99.38 → 17.08.

**Yalnız LR artışı.** V2-A’nın NLL ensemble coverage’ı 3/3 seed’de yükseldi ve OOD değerleri %28.25–%74.05 aralığına yayıldı. V1’e göre OOD RMSE azaldı, karışım NLL azaldı. İç coverage %95.80, ortalama iç aleatorik varyans 43.28 (veri üretiminde 9).
**Yalnız batch artışı.** V2-B, 12/12 seed × koşul karşılaştırmasında OOD RMSE’yi yükseltti. NLL ensemble’ın OOD bandı arttı, coverage azaldı. Eşit epoch’ta dört kat daha az Adam güncellemesi bu sonucun yorumuna dahildir.
**LR ve batch birlikte.** V2-C’de NLL ensemble’ın OOD bant genişliği V1’e göre arttı. Coverage seed’e göre %13.80–%76.85 oldu. V2-A ve V2-C coverage ortalamaları sırasıyla %51.88 ve %36.52. V2-C’de iç aleatorik varyans 82.78, iç coverage %98.00.

**Figure 1 sonucu.** OOD bant genişliği, coverage ve NLL birlikte değerlendirildiğinde nitel bulgu V2-A’da V1’e göre daha güçlü, V2-B’de V1’e göre daha zayıf, V2-C’de V1’e göre daha güçlü. Üç kolda da NLL ensemble OOD coverage nominal %95’in altında kaldı. Uç tahminlerin ve bantların gerçek kübiğe uzaklığı ortak eksenli grafikler ve uç nokta tablosunda görülebilir. [Özgün Figure 1](https://arxiv.org/pdf/1612.01474v3#page=6).

Bu sonuçlar seed’e göre değişir. Varyans tanıları toplam tahmini ve Gaussian bileşenlerini ayrı verir. Tek modele epistemik tahmin atanmadı. Üç seed betimsel karşılaştırma sağlar. NLL ve coverage için OOD etiketleri yalnız son değerlendirmede kullanıldı.

# Yorum sınırları

- Üç dış seed betimsel tekrar sağlar. Ensemble üyeleri bağımsız dış tekrar sayılmaz.
- Sabit epoch batch karşılaştırması adım bütçesini değiştirir. C/K eşit adım kontrolü veri geçişi sayısını değiştirir.
- %95 nominal kapsama yakınlığı geniş aralıklar veya şişmiş aleatorik varyansla birlikte görülebilir. Bileşen tahmini ve karışım momentleri ayrı raporlanır.
- OOD hedefleri model ayarı, erken durdurma veya başka veri seçimi için kullanılmadı. Test skorlarına göre sıralama geçmişe dönük betimlemedir.
- MSE Gaussian proxy fiziksel veri gürültüsü ölçümü değildir. LR karışımı N ayrı bir kontroldür.
- MPS ve CPU arasında birebir yeniden üretilebilirlik garanti edilmez. Model/Adam ayarları ve cihaz sonuç arşivinde kayıtlıdır.
- Figure 1 nitel karşılaştırmadır. Kaynak GitHub parametreleri makalenin toy tarifini kanıtlamaz.

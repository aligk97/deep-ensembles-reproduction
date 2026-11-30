# Toy Regression kaynak ve uyarlama kaydı

| Seçim | Kaynak | Gerçek değer | Uyarlama? | Gerekçe |
|---|---|---|---|---|
| Eğitim verisi | DE2017 §3.2 ve PBP §5.3 | 20 çift, x³ + Gaussian gürültü, std=3.0, varyans=9.0, Uniform(-4.0, 4.0) | x dağılımı referanstan | 20 gözlem ve kübik veri üretimi |
| Mimari | DE2017 §3.2 → PBP §5.3 | 1 ReLU katmanı, 100 birim | Genişlik referanstan | Toy veri mimarisi |
| Varyans başlığı | DE2017 §2.2.1 | Softplus + 1e-06 | Sayısal tercih | Pozitif varyans |
| FGSM | DE2017 §2.3 | Aralığın 0.01 katı | Hayır | Yalnız üçüncü panelde temiz ve pertürbe NLL |
| Ensemble | DE2017 §2.4 ve Figure 1 | 5 bağımsız üye, aynı tam eğitim kümesi | Hayır | Popülasyon varyansı ve karışım momentleri |
| Optimizasyon | DE2017 §3.1 genel Adam varsayılanı | LR=0.001, batch=100, 3000 epoch, weight decay=0.0, clip=None | Evet | Birincil preset 5/20 minibatch kullanır. Batch ≥ veri sayısı ise shuffling farklı minibatch gradyan dizileri üretmez. |
| Başlangıç | DE2017 §3.1 | Varsayılan PyTorch Linear | Evet | Özgün Torch (Lua) başlangıcının PyTorch karşılığı |
| Ölçek | Bu çalışma | x ve y özgün birimlerinde | Tercih | Doğrudan Figure 1 karşılaştırması |
| Grid | Figure 1 | [-6.0, 6.0], 601 nokta, ±3.0σ | Grid ve ortak y ekseni | Mavi gerçek eğri, kırmızı veri, gri bant |
| Split ve skorlar | Bu çalışma | 2000 in / 2000 OOD, seed+100000 | Ek değerlendirme | Test etiketi ayarı yapılmadı |
| Tekrarlar | CMP4509 | [42, 123, 2026], üye seed’i dış seed × 1000 + indeks | Evet | Dış seed başına aynı veri ve eşlenen model başlangıçları |
| Determinizm | Bu çalışma | deterministic=False | Ortam tercihi | CPU/MPS/CUDA arasında birebir aynı sonuç beklenmez |

- DE2017 · https://arxiv.org/abs/1612.01474
- PBP 2015 · https://proceedings.mlr.press/v37/hernandez-lobatoc15.html

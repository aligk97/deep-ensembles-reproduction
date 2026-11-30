# V2 kontrollü Toy Regression ablasyonu

DE2017 §3.1: “Unless otherwise specified”, Adam için LR 0.1 ve batch 100. §3.2’de toy deneyine özgü LR, batch, epoch ve seed sayısı doğrulanamıyor. [Makale, §3.1–3.2](https://arxiv.org/pdf/1612.01474v3#page=5).

V1 referansı 20261118_010343_f310f644, LR 0.001 ve batch 5. V2-A yalnız LR 0.1, V2-B yalnız batch 100, V2-C her ikisini uygular. Batch 100 ile efektif batch 20. Her kol 3000 epoch, 42/123/2026 seed’leri, sabit Adam LR, kapalı gradient clipping ve early stopping. V1 veri ve değerlendirme dosyaları byte düzeyinde eşlenir. Üye başlangıçları, shuffle seed’leri ve kayıplar V1 ile ortaktır.

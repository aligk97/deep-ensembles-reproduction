# Toy Regression rapor varlıkları

- `toy_v1_figure1_seed_comparison.pdf` üç seed’i ayrı satırlarda gösteren vektör şekildir.
  `report/main.tex` içinden `\includegraphics[width=\linewidth]{../results/figures/toy_v1_figure1_seed_comparison.pdf}`
  ile çağrılabilir. Şekil açıklaması `metrics/toy_v1_report_figure_caption.txt` dosyasındadır.
- `toy_v1_report_table.tex`, rapor şablonundaki `graphicx` ve `booktabs` paketleriyle
  `\input{../results/metrics/toy_v1_report_table.tex}` üzerinden çağrılabilir.
  Aynı tablonun CSV’si ve dış seed özeti [metrics/](metrics/) dizinindedir.

Overleaf’e yüklerken iki dizinin göreli konumlarını koruyun veya LaTeX
yollarını yüklenen dosya konumlarına göre ayarlayın.

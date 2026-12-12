# Hava Kalitesi Verisinde CO(GT) Tahmini (Tabular Regresyon)

Yapay Zeka dersi dönem projesi. UCI Air Quality veri setinde referans CO konsantrasyonu `CO(GT)` tahmin edilir.

## Ne yapar?
- Eksik veriyi regresyon öğrenicileriyle (IterativeImputer + ExtraTrees) doldurur; klasik ortalama/medyan ile kıyaslar.
- Aykırı değer baskılama ve çarpıklık dönüşümlerini GroupKFold ile sınar, RobustScaler ile birim farkını giderir, VIF inceler.
- OLS, Ridge, Lasso, Random Forest, XGBoost, CatBoost (Optuna) ve PyTorch ANN modellerini optimize edip karşılaştırır.
- ANN nöron sayısını 11 mimari x 5 tohumla, 1-SE kuralıyla seçer.
- SHAP, Permutation Importance ve Spearman ile öznitelik önemini açıklar.
- Tüm ön işleme adımları yalnızca eğitim verisinde fit edilir (veri sızıntısı yok); bölme gün bazlıdır.

## Ana sonuç (test kümesi)
| Model | RMSE | R² |
|---|---|---|
| XGBoost | 0.5227 | 0.8752 |
| CatBoost | 0.5472 | 0.8633 |
| Random Forest | 0.5473 | 0.8632 |
| ANN (5 tohum ort.) | 0.5616 ± 0.0187 | 0.8559 |
| OLS / Ridge / Lasso | ≈ 0.583 | 0.8447 |

En etkili öznitelikler: `C6H6(GT)`, `NOx(GT)`, `PT08.S2(NMHC)`.
Ayrıntılı yorum için `docs/Yapay_Zeka_Projesi_Teknik_Rapor.pdf`.

## Klasör yapısı
- `data/` ham veri (UCI Air Quality)
- `src/` modüler kaynak kod (veri, ön işleme, modeller, metrikler, hata analizi, açıklanabilirlik)
- `tests/` tutarlılık testleri
- `outputs/` tablolar, grafikler, `bulgular.json`, `run_log.txt`
- `docs/` teknik rapor (PDF)

## Çalıştırma
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                   # ~20-25 dk (CPU)
pytest tests/
```
Tüm rastgelelik `random_state=42` (ANN için 42, 101, 202, 303, 404 tohumları) ile sabitlenmiştir.

## Veri kaynağı
De Vito ve ark. (2008), UCI Machine Learning Repository, Air Quality Data Set.

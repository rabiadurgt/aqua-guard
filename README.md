# Aqua-Guard — Anomali Tahmini & Sensör Sağlığı Analizi

Bu proje, su ürünleri / kafes yetiştiriciliği gibi ortamlarda sensör verileri üzerinden:
- **Anomali tespiti** (olay/point bazlı risk skorları)
- **Sensör sağlığı / veri kalitesi analizi** (hatalı/eksik/tutarsız ölçüm tespiti)
yapmayı hedefler.

Repo yalnızca **kod + yapılandırma** içerir. Büyük veri dosyaları ve çıktı dosyaları GitHub’a eklenmemiştir.

---

## Proje Yapısı (özet)

- `src/`
  - `api/` → API (route’lar: anomaly/dashboard/sensor)
  - `ui/` → Arayüz/ekranlar (dashboard, timeline, compare vb.)
  - `data/` → Veri okuma/merge/validasyon
  - `features/` → Feature engineering
  - `inference/` → Skorlama / event çıkarımı / sensör sağlık kontrolü
  - `pipeline/` → Uçtan uca akış scriptleri
- `requirements.txt` → Bağımlılıklar
- `read_parquet.py` → (isteğe bağlı) parquet okuma yardımcı script

---

## Kurulum (Windows / PowerShell)

### 1) Sanal ortam oluştur 
```powershell
cd C:\python\aqua-guard
python -m venv .venv
.venv\Scripts\activate

### 2) Bağımlılıklaı oluştur
pip install -r requirements.txt


### 3) Çalıştırma 
1) Hazırlık / doğrulama → python -m src.pipeline.run_prepare
2) Feature üretimi → python -m src.pipeline.run_features
3) Inference (anomali + sensör sağlık) → python -m src.pipeline.run_inference
4) Event çıkarımı → python -m src.pipeline.run_events
5) Değerlendirme → python -m src.pipeline.run_eval_points
                   python -m src.pipeline.run_eval_events











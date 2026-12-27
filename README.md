# UAS Bengkel Koding Data Science 2026/2027
## Prediksi Keinginan Pindah Kerja Peserta Pelatihan

- **Nama:** Ariawan Soffan F
- **NIM:** A11.2022.14112
- **Dataset:** `UAS_DS_BENGKOD.csv` (25.000 baris, 27 kolom) — [Kaggle](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja)

## Ringkasan Proyek

Proyek ini membangun dan membandingkan **9 model klasifikasi** (3 kategori model × 3 skenario eksperimen) untuk memprediksi kolom target `ingin_pindah_kerja`, lalu men-deploy model terbaik ke **Streamlit Cloud**.

### Ringkasan Performa 9 Model

| Model | Skenario | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Direct | 0.7592 | 0.5538 | 0.2011 | 0.2951 |
| Logistic Regression | Preprocessing | 0.8103 | 0.5878 | 0.7990 | 0.6773 |
| Logistic Regression | Tuning | 0.8361 | 0.6510 | 0.7382 | 0.6919 |
| Random Forest | Direct* | 0.9452 | 0.9117 | 0.8651 | 0.8878 |
| Random Forest | Preprocessing | 0.8601 | 0.7782 | 0.6136 | 0.6862 |
| **Random Forest** | **Tuning (Terpilih)** | **0.8489** | **0.6731** | **0.7654** | **0.7163** |
| Voting (LR + KNN + DT) | Direct | 0.7796 | 0.7188 | 0.1979 | 0.3104 |
| Voting (LR + KNN + DT) | Preprocessing | 0.8400 | 0.6703 | 0.7047 | 0.6871 |
| Voting (LR + KNN + DT) | Tuning | 0.8473 | 0.6807 | 0.7298 | 0.7044 |

*\*Skor Direct Random Forest terinflasi oleh 35,6% baris duplikat tersembunyi di data uji dan fitur data leakage `sudah_ajukan_resign`.*

## Struktur File

- `UAS_Bengkod_Prediksi_Pindah_Kerja.ipynb` — Notebook lengkap Tahap 1–6 (EDA, Direct Modeling, Preprocessing, Hyperparameter Tuning, Perbandingan 9 Model & Interpretasi, Penyimpanan Model)
- `app.py` — Aplikasi web Streamlit untuk prediksi interaktif dan visualisasi evaluasi model
- `model_terbaik.joblib` — Pipeline terbaik (`ColumnTransformer` + `RandomForestClassifier` hasil tuning)
- `model_metadata.json` — Metadata fitur, statistik, metrik 9 model, dan feature importance
- `requirements.txt` — Daftar dependensi untuk Streamlit Cloud
- `data/UAS_DS_BENGKOD.csv` — Dataset sumber

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

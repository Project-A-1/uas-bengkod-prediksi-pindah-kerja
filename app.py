import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_terbaik.joblib"
META_PATH = BASE_DIR / "model_metadata.json"

BIRU = "#257de0"
ORANYE = "#f47230"
TEKS = "#191919"
ABU = "#666666"

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkel Koding DS",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def muat_metadata():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


LABEL_KATEGORI = {
    "tidak_diketahui": "Tidak diisi / Tidak diketahui",
    "laki-laki": "Laki-laki",
    "perempuan": "Perempuan",
    "lainnya": "Lainnya",
    "ada": "Ada",
    "tidak ada": "Tidak ada",
    "tidak kuliah": "Tidak kuliah",
    "kuliah penuh waktu": "Kuliah penuh waktu",
    "kuliah paruh waktu": "Kuliah paruh waktu",
    "sd": "SD",
    "sma": "SMA",
    "s1": "S1",
    "s2": "S2",
    "s3": "S3",
    "stem": "STEM",
    "bisnis": "Bisnis",
    "humaniora": "Humaniora",
    "seni": "Seni",
    "tanpa jurusan": "Tanpa jurusan",
    "swasta (pt)": "Swasta (PT)",
    "startup berpendanaan": "Startup berpendanaan",
    "startup tahap awal": "Startup tahap awal",
    "sektor publik": "Sektor publik",
    "lsm": "LSM",
    "tidak pernah": "Tidak pernah",
    "kadang": "Kadang",
    "sering": "Sering",
    "data science bootcamp": "Data Science Bootcamp",
    "sertifikasi lainnya": "Sertifikasi lainnya",
}

PRESET_PROFIL = {
    "Default (Median)": {
        "indeks_pembangunan_kota": 0.903,
        "jenis_kelamin": "laki-laki",
        "pengalaman_relevan": "ada",
        "status_kuliah": "tidak kuliah",
        "pendidikan": "s1",
        "jurusan": "stem",
        "lama_pengalaman_thn": 9,
        "ukuran_perusahaan": "50-99",
        "tipe_perusahaan": "swasta (pt)",
        "jeda_pindah_kerja_thn": 1,
        "jam_pelatihan": 47,
        "jumlah_modul_selesai": 6,
        "skor_kepuasan_kerja": 69.3,
        "persentase_kenaikan_gaji": 11.4,
        "akses_lamaran_linkedin": "tidak pernah",
        "estimasi_gaji_bulanan_juta": 17.9,
        "sertifikasi_it": "tidak ada",
    },
    "Contoh Risiko Tinggi": {
        "indeks_pembangunan_kota": 0.624,
        "jenis_kelamin": "laki-laki",
        "pengalaman_relevan": "tidak ada",
        "status_kuliah": "kuliah penuh waktu",
        "pendidikan": "s1",
        "jurusan": "stem",
        "lama_pengalaman_thn": 2,
        "ukuran_perusahaan": "tidak_diketahui",
        "tipe_perusahaan": "tidak_diketahui",
        "jeda_pindah_kerja_thn": 1,
        "jam_pelatihan": 65,
        "jumlah_modul_selesai": 9,
        "skor_kepuasan_kerja": 42.0,
        "persentase_kenaikan_gaji": 3.5,
        "akses_lamaran_linkedin": "sering",
        "estimasi_gaji_bulanan_juta": 7.5,
        "sertifikasi_it": "data science bootcamp",
    },
    "Contoh Risiko Rendah": {
        "indeks_pembangunan_kota": 0.920,
        "jenis_kelamin": "perempuan",
        "pengalaman_relevan": "ada",
        "status_kuliah": "tidak kuliah",
        "pendidikan": "s2",
        "jurusan": "stem",
        "lama_pengalaman_thn": 12,
        "ukuran_perusahaan": "1000-4999",
        "tipe_perusahaan": "swasta (pt)",
        "jeda_pindah_kerja_thn": 4,
        "jam_pelatihan": 50,
        "jumlah_modul_selesai": 8,
        "skor_kepuasan_kerja": 84.0,
        "persentase_kenaikan_gaji": 16.5,
        "akses_lamaran_linkedin": "tidak pernah",
        "estimasi_gaji_bulanan_juta": 28.0,
        "sertifikasi_it": "tidak ada",
    },
}


def format_opsi(val):
    return LABEL_KATEGORI.get(val, val)


def inisialisasi_state(preset_nama="Default (Median)"):
    data = PRESET_PROFIL[preset_nama]
    for k, v in data.items():
        st.session_state[f"inp_{k}"] = v


def main():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error(
            "File `model_terbaik.joblib` atau `model_metadata.json` belum ditemukan. "
            "Jalankan seluruh sel pada notebook `UAS_Bengkod_Prediksi_Pindah_Kerja.ipynb` terlebih dahulu."
        )
        st.stop()

    model = muat_model()
    meta = muat_metadata()

    if "inp_indeks_pembangunan_kota" not in st.session_state:
        inisialisasi_state("Default (Median)")

    # Sidebar informasi proyek & preset cepat
    with st.sidebar:
        st.title("UAS Bengkel Koding")
        st.caption("Data Science 2026/2027 — UDINUS")
        st.markdown("**Ariawan Soffan F**  \nNIM: `A11.2022.14112`")
        st.divider()

        st.subheader("Model Aktif")
        st.markdown(f"**{meta['nama_model']}**")
        m = meta["metrik_terbaik"]
        c1, c2 = st.columns(2)
        c1.metric("F1-score", f"{m['F1-score']:.4f}")
        c2.metric("Accuracy", f"{m['Accuracy']:.4f}")
        c3, c4 = st.columns(2)
        c3.metric("Precision", f"{m['Precision']:.4f}")
        c4.metric("Recall", f"{m['Recall']:.4f}")

        st.divider()
        st.subheader("Preset Uji Cepat")
        st.caption("Isi otomatis form dengan contoh profil untuk simulasi cepat.")
        for nama_preset in PRESET_PROFIL:
            if st.button(nama_preset, width="stretch"):
                inisialisasi_state(nama_preset)
                st.rerun()

    # Header utama
    st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
    st.markdown(
        "Aplikasi klasifikasi berbasis **Machine Learning** untuk memprediksi potensi peserta pelatihan "
        "Big Data & Data Science yang sedang mencari pekerjaan baru (`ingin_pindah_kerja`)."
    )

    tab_pred, tab_eval, tab_info = st.tabs([
        "Prediksi Peserta",
        "Perbandingan 9 Model & Feature Importance",
        "Penjelasan Fitur & Metodologi",
    ])

    # ==================== TAB 1: PREDIKSI ====================
    with tab_pred:
        opsi = meta["opsi_kategori"]
        urutan_pendidikan = ["sd", "sma", "s1", "s2", "s3", "tidak_diketahui"]
        urutan_ukuran = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "tidak_diketahui"]
        opsi_dengan_kosong = {
            "jenis_kelamin": ["laki-laki", "perempuan", "lainnya", "tidak_diketahui"],
            "status_kuliah": ["tidak kuliah", "kuliah penuh waktu", "kuliah paruh waktu", "tidak_diketahui"],
            "pendidikan": urutan_pendidikan,
            "jurusan": ["stem", "bisnis", "humaniora", "seni", "tanpa jurusan", "lainnya", "tidak_diketahui"],
            "ukuran_perusahaan": urutan_ukuran,
            "tipe_perusahaan": [
                "swasta (pt)", "startup berpendanaan", "startup tahap awal",
                "sektor publik", "lsm", "lainnya", "tidak_diketahui",
            ],
            "pengalaman_relevan": ["ada", "tidak ada"],
            "akses_lamaran_linkedin": ["tidak pernah", "kadang", "sering"],
            "sertifikasi_it": ["tidak ada", "data science bootcamp", "sertifikasi lainnya"],
        }

        with st.form("form_prediksi"):
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                st.subheader("1. Profil & Pendidikan")
                indeks_kota = st.slider(
                    "Indeks Pembangunan Kota (0–1)",
                    min_value=0.40, max_value=1.00, step=0.001,
                    key="inp_indeks_pembangunan_kota",
                    help="Skala pembangunan kota tempat tinggal peserta (0,448 – 0,949 pada dataset).",
                )
                jenis_kelamin = st.selectbox(
                    "Jenis Kelamin",
                    options=opsi_dengan_kosong["jenis_kelamin"],
                    format_func=format_opsi,
                    key="inp_jenis_kelamin",
                )
                pendidikan = st.selectbox(
                    "Jenjang Pendidikan",
                    options=opsi_dengan_kosong["pendidikan"],
                    format_func=format_opsi,
                    key="inp_pendidikan",
                )
                jurusan = st.selectbox(
                    "Bidang Jurusan",
                    options=opsi_dengan_kosong["jurusan"],
                    format_func=format_opsi,
                    key="inp_jurusan",
                )
                status_kuliah = st.selectbox(
                    "Status Perkuliahan",
                    options=opsi_dengan_kosong["status_kuliah"],
                    format_func=format_opsi,
                    key="inp_status_kuliah",
                )

            with col_b:
                st.subheader("2. Pekerjaan & Kompensasi")
                pengalaman_relevan = st.selectbox(
                    "Pengalaman Relevan",
                    options=opsi_dengan_kosong["pengalaman_relevan"],
                    format_func=format_opsi,
                    key="inp_pengalaman_relevan",
                )
                lama_pengalaman = st.slider(
                    "Lama Pengalaman Kerja (tahun)",
                    min_value=0, max_value=21, step=1,
                    key="inp_lama_pengalaman_thn",
                    help="0 mewakili <1 tahun, 21 mewakili >20 tahun.",
                )
                jeda_pindah = st.slider(
                    "Jeda Pindah Kerja Terakhir (tahun)",
                    min_value=0, max_value=5, step=1,
                    key="inp_jeda_pindah_kerja_thn",
                    help="0 = belum pernah pindah, 5 = >4 tahun.",
                )
                ukuran_perusahaan = st.selectbox(
                    "Ukuran Perusahaan Saat Ini",
                    options=opsi_dengan_kosong["ukuran_perusahaan"],
                    format_func=format_opsi,
                    key="inp_ukuran_perusahaan",
                )
                tipe_perusahaan = st.selectbox(
                    "Tipe Perusahaan Saat Ini",
                    options=opsi_dengan_kosong["tipe_perusahaan"],
                    format_func=format_opsi,
                    key="inp_tipe_perusahaan",
                )
                gaji = st.slider(
                    "Estimasi Gaji Bulanan (Juta Rp)",
                    min_value=1.0, max_value=45.0, step=0.5,
                    key="inp_estimasi_gaji_bulanan_juta",
                )

            with col_c:
                st.subheader("3. Kepuasan & Pelatihan")
                kepuasan = st.slider(
                    "Skor Kepuasan Kerja (30–90)",
                    min_value=30.0, max_value=90.0, step=0.5,
                    key="inp_skor_kepuasan_kerja",
                )
                kenaikan_gaji = st.slider(
                    "Persentase Kenaikan Gaji (%)",
                    min_value=0.0, max_value=20.0, step=0.5,
                    key="inp_persentase_kenaikan_gaji",
                )
                linkedin = st.selectbox(
                    "Frekuensi Akses Lamaran LinkedIn",
                    options=opsi_dengan_kosong["akses_lamaran_linkedin"],
                    format_func=format_opsi,
                    key="inp_akses_lamaran_linkedin",
                )
                jam_pelatihan = st.number_input(
                    "Jumlah Jam Pelatihan",
                    min_value=1, max_value=940, step=1,
                    key="inp_jam_pelatihan",
                )
                modul_selesai = st.slider(
                    "Jumlah Modul Selesai",
                    min_value=0, max_value=44, step=1,
                    key="inp_jumlah_modul_selesai",
                )
                sertifikasi = st.selectbox(
                    "Sertifikasi IT",
                    options=opsi_dengan_kosong["sertifikasi_it"],
                    format_func=format_opsi,
                    key="inp_sertifikasi_it",
                )

            submitted = st.form_submit_button("Prediksi Keinginan Pindah Kerja", type="primary", width="stretch")

        # Hitung prediksi (langsung tampil di awal maupun saat tombol ditekan)
        def to_val(v):
            return np.nan if v == "tidak_diketahui" else v

        data_input = pd.DataFrame([{
            "indeks_pembangunan_kota": float(indeks_kota),
            "jenis_kelamin": to_val(jenis_kelamin),
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": to_val(status_kuliah),
            "pendidikan": to_val(pendidikan),
            "jurusan": to_val(jurusan),
            "lama_pengalaman_thn": float(lama_pengalaman),
            "ukuran_perusahaan": to_val(ukuran_perusahaan),
            "tipe_perusahaan": to_val(tipe_perusahaan),
            "jeda_pindah_kerja_thn": float(jeda_pindah),
            "jam_pelatihan": float(jam_pelatihan),
            "jumlah_modul_selesai": int(modul_selesai),
            "skor_kepuasan_kerja": float(kepuasan),
            "persentase_kenaikan_gaji": float(kenaikan_gaji),
            "akses_lamaran_linkedin": linkedin,
            "estimasi_gaji_bulanan_juta": float(gaji),
            "sertifikasi_it": sertifikasi,
        }])[meta["semua_fitur"]]

        pred_kelas = int(model.predict(data_input)[0])
        proba = model.predict_proba(data_input)[0]
        prob_tidak, prob_ingin = float(proba[0]), float(proba[1])

        st.divider()
        st.subheader("Hasil Prediksi")

        res_col1, res_col2 = st.columns([1.3, 1.0])
        with res_col1:
            if pred_kelas == 1:
                st.warning(
                    f"### Berpotensi Ingin Pindah Kerja (Kelas 1)\n"
                    f"Probabilitas peserta mencari pekerjaan baru sebesar **{prob_ingin:.1%}**."
                )
            else:
                st.success(
                    f"### Cenderung Tidak Pindah Kerja (Kelas 0)\n"
                    f"Probabilitas bertahan sebesar **{prob_tidak:.1%}** "
                    f"(probabilitas ingin pindah **{prob_ingin:.1%}**)."
                )

            st.caption("Skor probabilitas keinginan pindah kerja")
            st.progress(min(max(prob_ingin, 0.0), 1.0))

            # Sorotan faktor pendorong dari input pengguna
            sinyal = []
            if linkedin == "sering":
                sinyal.append("Frekuensi akses lamaran LinkedIn **Sering** (pendorong kuat kelas 1).")
            elif linkedin == "tidak pernah":
                sinyal.append("Tidak pernah mengakses lamaran LinkedIn (cenderung bertahan).")
            if kepuasan < 55:
                sinyal.append(f"Skor kepuasan kerja tergolong rendah (**{kepuasan:.1f}** < median 69,3).")
            elif kepuasan >= 75:
                sinyal.append(f"Skor kepuasan kerja tinggi (**{kepuasan:.1f}**).")
            if indeks_kota < 0.75:
                sinyal.append(f"Indeks pembangunan kota relatif rendah (**{indeks_kota:.3f}**).")
            if ukuran_perusahaan == "tidak_diketahui" or tipe_perusahaan == "tidak_diketahui":
                sinyal.append("Informasi perusahaan tidak terisi (berkorelasi dengan tingginya peluang pindah kerja).")
            if kenaikan_gaji < 7:
                sinyal.append(f"Kenaikan gaji kecil (**{kenaikan_gaji:.1f}%**).")

            if sinyal:
                st.markdown("**Faktor dominan dari profil ini:**")
                for item in sinyal:
                    st.markdown(f"- {item}")

        with res_col2:
            fig, ax = plt.subplots(figsize=(4.8, 2.6))
            kategori = ["Tidak Pindah (0)", "Ingin Pindah (1)"]
            nilai = [prob_tidak * 100, prob_ingin * 100]
            bars = ax.barh(kategori, nilai, color=[BIRU, ORANYE], height=0.55)
            ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10, color=TEKS)
            ax.set_xlim(0, 118)
            ax.set_xlabel("Probabilitas (%)")
            ax.set_title("Distribusi Probabilitas Prediksi", loc="left", fontsize=11, fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # ==================== TAB 2: EVALUASI 9 MODEL ====================
    with tab_eval:
        st.subheader("Perbandingan 9 Model (3 Kategori × 3 Skenario)")
        df_9 = pd.DataFrame(meta["perbandingan_9_model"])
        st.dataframe(
            df_9.style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-score": "{:.4f}",
            }).highlight_max(
                subset=["F1-score"],
                axis=0,
                color="#fde3d2",
            ),
            width="stretch",
            hide_index=True,
        )
        st.info(
            "**Catatan metodologi:** Skor Direct Random Forest (F1 = 0,8878) terinflasi secara artifisial oleh "
            "35,6% duplikat data uji dan fitur leakage `sudah_ajukan_resign`. Pada data bersih dan bebas leakage "
            "(19.158 baris unik), **Random Forest (Tuning)** adalah model terbaik dengan F1-score **0,7163** "
            "dan Accuracy **0,8489**."
        )

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
            urutan_model = ["Logistic Regression", "Random Forest", "Voting (LR + KNN + DT)"]
            urutan_sken = ["Direct", "Preprocessing", "Tuning"]
            warna = {"Direct": "#9ec5f5", "Preprocessing": BIRU, "Tuning": ORANYE}
            x = np.arange(len(urutan_model))
            w = 0.25
            for i, sken in enumerate(urutan_sken):
                sub = df_9[df_9["Skenario"] == sken].set_index("Model").loc[urutan_model]
                bars = ax1.bar(x + (i - 1) * w, sub["F1-score"].values, width=w, label=sken, color=warna[sken])
                ax1.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color=TEKS)
            ax1.set_xticks(x)
            ax1.set_xticklabels(["Logistic\nRegression", "Random\nForest", "Voting\n(LR+KNN+DT)"])
            ax1.set_ylim(0, 1.08)
            ax1.set_ylabel("F1-score (Kelas 1)")
            ax1.set_title("Perbandingan F1-score Lintas Skenario", loc="left", fontweight="bold")
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_g2:
            imp = pd.Series(meta["feature_importance"]).sort_values(ascending=False).head(10).sort_values()
            fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
            bars = ax2.barh(imp.index, imp.values, color=BIRU, height=0.65)
            ax2.bar_label(bars, fmt="%.3f", padding=4, fontsize=8.5, color=TEKS)
            ax2.set_xlim(0, imp.max() * 1.18)
            ax2.set_xlabel("Total Feature Importance")
            ax2.set_title("10 Fitur Paling Berpengaruh (Random Forest Tuning)", loc="left", fontweight="bold")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.grid(axis="x", color="#e7e7e7", linewidth=0.8)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

    # ==================== TAB 3: PENJELASAN FITUR ====================
    with tab_info:
        st.subheader("Ringkasan Pipeline & Fitur Model Terbaik")
        st.markdown(
            f"""
            - **Data bersih:** `{meta['jumlah_data_bersih']:,}` baris unik (setelah menghapus 5.842 duplikat tersembunyi di balik `id_peserta` berbeda).
            - **Proporsi target kelas 1:** `{meta['proporsi_kelas_1']:.2%}` (tidak seimbang ~75:25 → ditangani dengan `class_weight` pada data latih dan evaluasi Stratified 5-Fold CV berbasis F1-score).
            - **Preprocessing di dalam `Pipeline` (anti-leakage):**
              - *Numerik (8 fitur):* `SimpleImputer(strategy="median")` → `StandardScaler()`.
              - *Kategorikal (9 fitur):* `SimpleImputer(strategy="constant", fill_value="tidak_diketahui")` → `OneHotEncoder(handle_unknown="ignore")`.
            - **Fitur yang dibuang dari dataset mentah:**
              - `sudah_ajukan_resign` (**data leakage** — terjadi setelah keputusan pindah kerja),
              - `id_peserta`, `kode_departemen_asal`, `tanggal_daftar`, `kode_kota` (sudah diwakili 1-ke-1 oleh `indeks_pembangunan_kota`),
              - `kegiatan_ekstrakurikuler`, `skor_tes_awal`, `jarak_rumah_ke_kantor_km`, `sumber_info` (tidak berkorelasi dengan target pada EDA).
            """
        )

        kamus = pd.DataFrame([
            ("indeks_pembangunan_kota", "Numerik", "Indeks pembangunan kota peserta (skala 0–1; nilai salah koma > 1 telah dibagi 10)"),
            ("jenis_kelamin", "Kategorikal", "Jenis kelamin peserta"),
            ("pengalaman_relevan", "Kategorikal", "Apakah memiliki pengalaman kerja relevan (Ada / Tidak ada)"),
            ("status_kuliah", "Kategorikal", "Status perkuliahan peserta saat ini"),
            ("pendidikan", "Kategorikal", "Jenjang pendidikan terakhir (SD – S3)"),
            ("jurusan", "Kategorikal", "Bidang jurusan pendidikan"),
            ("lama_pengalaman_thn", "Numerik", "Total pengalaman kerja dalam tahun (0 = <1 thn, 21 = >20 thn)"),
            ("ukuran_perusahaan", "Kategorikal", "Jumlah karyawan di perusahaan saat ini (`Oct-49` diperbaiki menjadi `10-49`)"),
            ("tipe_perusahaan", "Kategorikal", "Jenis perusahaan tempat bekerja saat ini"),
            ("jeda_pindah_kerja_thn", "Numerik", "Selisih tahun sejak pekerjaan sebelumnya (0 = belum pernah, 5 = >4 thn)"),
            ("jam_pelatihan", "Numerik", "Total jam pelatihan yang diselesaikan"),
            ("jumlah_modul_selesai", "Numerik", "Jumlah modul pelatihan yang diselesaikan"),
            ("skor_kepuasan_kerja", "Numerik", "Skor kepuasan kerja saat ini (30–90)"),
            ("persentase_kenaikan_gaji", "Numerik", "Persentase kenaikan gaji terakhir (0–20%)"),
            ("akses_lamaran_linkedin", "Kategorikal", "Frekuensi mengakses lamaran kerja di LinkedIn"),
            ("estimasi_gaji_bulanan_juta", "Numerik", "Estimasi gaji bulanan dalam juta Rupiah"),
            ("sertifikasi_it", "Kategorikal", "Kepemilikan sertifikasi IT (Tidak ada / Data Science Bootcamp / Lainnya)"),
        ], columns=["Fitur", "Tipe", "Keterangan"])
        st.dataframe(kamus, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()

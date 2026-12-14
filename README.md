# 🌿 LeafGuard AI – Sistem Klasifikasi Penyakit Daun Tanaman

Dashboard interaktif berbasis **Streamlit** untuk membantu mengidentifikasi kelas penyakit tanaman melalui citra daun. Sistem ini menggunakan pendekatan **DenseNet121 Fusion**, yaitu penggabungan fitur citra dari CNN dengan fitur handcrafted berupa warna, tekstur, dan edge density.

## Setup Environment – Python

```bash
python -m venv plantvillage
```

Aktifkan environment:

**Windows PowerShell**
```powershell
.\plantvillage\Scripts\Activate.ps1
```

**Anaconda**
```bash
conda create --name plantvillage python=3.13
conda activate plantvillage
```

Instal dependency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Struktur Folder

```text
plantvillage-leafguard-dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
├── models/
│   └── best_densenet121_fusion.pth
├── artifacts/
│   ├── handcrafted_feature_scaler.joblib
│   ├── class_to_idx.json
│   ├── feature_names.json
│   └── calibration_summary.json
└── notebooks/
    └── plantvillage_DenseNet121 dengan Fusi Fitur Warna dan Tekstur.ipynb
```

## Run Streamlit App

```bash
python -m streamlit run app.py
```

Aplikasi akan berjalan secara lokal pada:

```text
http://localhost:8501
```

## Notebook Penelitian

Notebook eksperimen dan pengembangan model tersedia di:

```text
notebooks/plantvillage_DenseNet121 dengan Fusi Fitur Warna dan Tekstur.ipynb
```

Notebook mencakup audit dataset, preprocessing citra, ekstraksi fitur, pelatihan DenseNet121 Fusion, serta evaluasi model.

## Dataset

Dataset yang digunakan adalah **PlantVillage Dataset**.

Sumber dataset: [PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

Dataset tidak disertakan di repository ini. Silakan unduh dari sumber aslinya dan ikuti ketentuan penggunaan dataset.

## URL Streamlit

**URL aplikasi:** *[PlantVillage](https://plantvillage-leafguard-dashboard-uldugwjbfxsehcopxk3xev.streamlit.app/)*

## Tim Pengembang

**Kelompok 10 – Pengolahan Citra Digital**

- Gita Prangesti
- Cinta Wardana
- Thalia Dwi Puspita Ayu

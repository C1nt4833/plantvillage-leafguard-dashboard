from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import graycomatrix, graycoprops
from torchvision import models, transforms

# -----------------------------------------------------------------------------
# App configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="LeafGuard AI | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_densenet121_fusion.pth"
SCALER_PATH = BASE_DIR / "artifacts" / "handcrafted_feature_scaler.joblib"
CLASS_MAP_PATH = BASE_DIR / "artifacts" / "class_to_idx.json"
FEATURE_NAMES_PATH = BASE_DIR / "artifacts" / "feature_names.json"
CALIBRATION_PATH = BASE_DIR / "artifacts" / "calibration_summary.json"

IMAGE_SIZE = 224
GLCM_SIZE = 128
CONFIDENCE_THRESHOLD = 0.70
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #f6f8f5; }
      [data-testid="stHeader"] { background: rgba(246,248,245,.92); }
      .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1240px; }
      .hero { background: linear-gradient(120deg,#102d24 0%,#1d5740 58%,#32734d 100%);
              padding: 2rem 2.2rem; border-radius: 24px; color: white; margin-bottom: 1.2rem;
              box-shadow: 0 14px 35px rgba(22,65,47,.14); }
      .hero-kicker { color:#c7e8d0; text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:800; }
      .hero h1 { color:white; font-family:Manrope,sans-serif; font-size:2.25rem; line-height:1.15; margin:.45rem 0 .6rem; }
      .hero p { color:#e0eee4; margin:0; font-size:1rem; max-width:760px; }
      .section-title { font-family:Manrope,sans-serif; font-size:1.25rem; font-weight:800; color:#18372a; margin:.6rem 0 .2rem; }
      .muted { color:#6b7c72; font-size:.9rem; }
      .metric-card { background:white; border:1px solid #e3ebe4; border-radius:18px; padding:1rem 1.1rem; min-height:105px; }
      .metric-label { color:#718076; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
      .metric-value { color:#18372a; font-family:Manrope,sans-serif; font-size:1.55rem; font-weight:800; margin-top:.35rem; }
      .result-card { background:white; border:1px solid #e1e9e2; border-radius:20px; padding:1.15rem; }
      .pill { display:inline-block; border-radius:999px; padding:.3rem .7rem; font-size:.75rem; font-weight:800; }
      .pill-green { color:#17613a; background:#e4f5e9; }
      .pill-amber { color:#875510; background:#fff2d8; }
      .small-note { color:#748178; font-size:.78rem; }
      div[data-testid="stFileUploader"] { background:white; border:1px dashed #a9bcae; border-radius:18px; padding:.8rem; }
      .stButton button, .stDownloadButton button { border-radius:12px; font-weight:700; }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">AI-powered plant health screening</div>
      <h1>Kenali kondisi daun dengan LeafGuard AI.</h1>
      <p>Unggah foto daun, jalankan model DenseNet121 Fusion, lalu tinjau prediksi, tingkat keyakinan, dan tahapan pemrosesan citra.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Feature engineering — replicated from the training/inference notebook
# -----------------------------------------------------------------------------
COLOR_FEATURE_NAMES: list[str] = []
for channel, bins in [("H", 12), ("S", 8), ("V", 8)]:
    COLOR_FEATURE_NAMES.extend([f"HSV_{channel}_hist_{i}" for i in range(bins)])
for channel in ["H", "S", "V"]:
    COLOR_FEATURE_NAMES.extend([f"HSV_{channel}_mean", f"HSV_{channel}_std"])

GLCM_PROPERTIES = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
FEATURE_NAMES = COLOR_FEATURE_NAMES + [
    f"GLCM_{prop}_d{distance}_a{angle_idx}"
    for prop in GLCM_PROPERTIES
    for distance in [1, 2]
    for angle_idx in range(4)
] + ["edge_density"]


def preprocess_rgb(rgb: np.ndarray):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_channel)
    l_filtered = cv2.medianBlur(l_clahe, 3)
    lab_enhanced = cv2.merge([l_clahe, a_channel, b_channel])
    lab_filtered = cv2.merge([l_filtered, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB), cv2.cvtColor(lab_filtered, cv2.COLOR_LAB2RGB)


def segment_leaf_hsv_otsu(rgb_filtered: np.ndarray):
    hsv = cv2.cvtColor(rgb_filtered, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ratio = float(np.mean(mask > 0))
    if ratio < 0.02 or ratio > 0.97:
        gray = cv2.cvtColor(rgb_filtered, cv2.COLOR_RGB2GRAY)
        _, mask_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ratio_gray = float(np.mean(mask_gray > 0))
        if 0.02 <= ratio_gray <= 0.97:
            mask = mask_gray
    return mask


def refine_mask_and_edges(rgb_filtered: np.ndarray, initial_mask: np.ndarray):
    gray = cv2.cvtColor(rgb_filtered, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    edges = cv2.bitwise_and(edges, edges, mask=initial_mask)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(initial_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    if np.count_nonzero(closed) < 0.01 * closed.size:
        closed = initial_mask.copy()
    return edges, opened, closed


def extract_handcrafted_features(rgb_filtered: np.ndarray, final_mask: np.ndarray, edges: np.ndarray):
    mask_bool = final_mask > 0
    if int(mask_bool.sum()) < 20:
        mask_bool = np.ones(final_mask.shape, dtype=bool)
        feature_mask = np.full(final_mask.shape, 255, dtype=np.uint8)
    else:
        feature_mask = final_mask

    hsv = cv2.cvtColor(rgb_filtered, cv2.COLOR_RGB2HSV)
    feats = []
    hist_specs = [(0, 12, [0, 180]), (1, 8, [0, 256]), (2, 8, [0, 256])]
    for channel, bins, ranges in hist_specs:
        hist = cv2.calcHist([hsv], [channel], feature_mask, [bins], ranges).flatten()
        hist = hist / (hist.sum() + 1e-8)
        feats.extend(hist.astype(np.float32).tolist())

    for channel in range(3):
        values = hsv[:, :, channel][mask_bool].astype(np.float32)
        feats.extend([float(values.mean()), float(values.std())])

    gray = cv2.cvtColor(rgb_filtered, cv2.COLOR_RGB2GRAY)
    gray_values = gray[mask_bool]
    fill_value = int(np.median(gray_values)) if len(gray_values) else int(np.median(gray))
    gray_masked = gray.copy()
    gray_masked[~mask_bool] = fill_value
    gray_small = cv2.resize(gray_masked, (GLCM_SIZE, GLCM_SIZE), interpolation=cv2.INTER_AREA)
    gray_quantized = np.floor(gray_small.astype(np.float32) * (16.0 / 256.0)).astype(np.uint8)
    gray_quantized = np.clip(gray_quantized, 0, 15)
    glcm = graycomatrix(
        gray_quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True,
    )
    for prop in GLCM_PROPERTIES:
        feats.extend(graycoprops(glcm, prop).flatten().astype(np.float32).tolist())

    mask_area = max(int(np.count_nonzero(feature_mask)), 1)
    edge_in_mask = cv2.bitwise_and(edges, edges, mask=feature_mask)
    feats.append(float(np.count_nonzero(edge_in_mask)) / mask_area)
    feats = np.asarray(feats, dtype=np.float32)
    if len(feats) != len(FEATURE_NAMES):
        raise ValueError(f"Dimensi fitur tidak sesuai: {len(feats)} vs {len(FEATURE_NAMES)}")
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def run_full_image_pipeline(rgb: np.ndarray):
    enhanced, filtered = preprocess_rgb(rgb)
    initial_mask = segment_leaf_hsv_otsu(filtered)
    edges, opened, final_mask = refine_mask_and_edges(filtered, initial_mask)
    features = extract_handcrafted_features(filtered, final_mask, edges)
    cnn_rgb = filtered.copy()
    cnn_rgb[final_mask == 0] = 0
    cnn_rgb = cv2.resize(cnn_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    stages = {
        "original": rgb,
        "clahe": enhanced,
        "filtered": filtered,
        "initial_mask": initial_mask,
        "edges": edges,
        "opening": opened,
        "final_mask": final_mask,
        "cnn_input": cnn_rgb,
        "mask_ratio": float(np.mean(final_mask > 0)),
    }
    return cnn_rgb, features, stages

# -----------------------------------------------------------------------------
# Model definition and loading
# -----------------------------------------------------------------------------
class DenseNet121FeatureFusion(nn.Module):
    def __init__(self, handcrafted_dim: int, num_classes: int):
        super().__init__()
        backbone = models.densenet121(weights=None)
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        self.handcrafted_branch = nn.Sequential(
            nn.Linear(handcrafted_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024 + 128, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(512, num_classes),
        )

    def forward(self, images, handcrafted_features):
        cnn_features = self.backbone(images)
        hand_features = self.handcrafted_branch(handcrafted_features)
        fused = torch.cat([cnn_features, hand_features], dim=1)
        return self.classifier(fused)


@st.cache_resource(show_spinner="Memuat model DenseNet121 Fusion...")
def load_model_assets():
    missing = [p.name for p in [MODEL_PATH, SCALER_PATH] if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Artefak belum lengkap: " + ", ".join(missing)
            + ". Letakkan checkpoint di models/ dan scaler di artifacts/."
        )

    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint tidak memiliki model_state_dict.")

    class_names = checkpoint.get("class_names")
    if not class_names:
        if not CLASS_MAP_PATH.is_file():
            raise FileNotFoundError("class_names tidak ada di checkpoint dan class_to_idx.json tidak ditemukan.")
        raw_map = json.loads(CLASS_MAP_PATH.read_text(encoding="utf-8"))
        class_names = [name for name, idx in sorted(raw_map.items(), key=lambda item: int(item[1]))]
    class_names = list(class_names)

    checkpoint_map = checkpoint.get("class_to_idx")
    if checkpoint_map is not None:
        expected_map = {name: idx for idx, name in enumerate(class_names)}
        if {str(k): int(v) for k, v in checkpoint_map.items()} != expected_map:
            raise ValueError("Pemetaan kelas dalam checkpoint tidak konsisten.")

    if checkpoint.get("feature_names") is not None and list(checkpoint["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Urutan fitur dalam checkpoint tidak cocok dengan pipeline aplikasi.")
    if FEATURE_NAMES_PATH.is_file():
        saved_names = json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))
        if list(saved_names) != FEATURE_NAMES:
            raise ValueError("feature_names.json tidak cocok dengan 83 fitur aplikasi.")

    handcrafted_dim = int(checkpoint.get("handcrafted_dim", 83))
    if handcrafted_dim != len(FEATURE_NAMES):
        raise ValueError(f"Checkpoint mengharapkan {handcrafted_dim} fitur, aplikasi menghasilkan {len(FEATURE_NAMES)}.")

    scaler = joblib.load(SCALER_PATH)
    scaler_dim = getattr(scaler, "n_features_in_", None)
    if scaler_dim is not None and int(scaler_dim) != len(FEATURE_NAMES):
        raise ValueError(f"Scaler mengharapkan {scaler_dim} fitur, bukan {len(FEATURE_NAMES)}.")

    model = DenseNet121FeatureFusion(handcrafted_dim, len(class_names)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    temperature = 1.0
    if CALIBRATION_PATH.is_file():
        try:
            calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
            candidate = float(calibration.get("temperature_scaling_T", 1.0))
            if np.isfinite(candidate) and candidate > 0:
                temperature = candidate
        except Exception:
            pass

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, scaler, class_names, temperature, transform


def predict_uploaded_image(uploaded_file: Any, assets):
    model, scaler, class_names, temperature, transform = assets
    raw_bytes = uploaded_file.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as source:
        image_format = source.format or "UNKNOWN"
        frame_count = int(getattr(source, "n_frames", 1))
        source.seek(0)
        pil_image = ImageOps.exif_transpose(source).convert("RGB")
        rgb = np.asarray(pil_image, dtype=np.uint8)

    if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("File tidak menghasilkan citra RGB yang valid.")

    cnn_rgb, handcrafted, stages = run_full_image_pipeline(rgb)
    image_tensor = transform(Image.fromarray(cnn_rgb)).unsqueeze(0).to(DEVICE)
    scaled = scaler.transform(handcrafted.reshape(1, -1)).astype(np.float32)
    handcrafted_tensor = torch.tensor(scaled, dtype=torch.float32, device=DEVICE)

    with torch.inference_mode():
        logits = model(image_tensor, handcrafted_tensor)
        probs = torch.softmax(logits / temperature, dim=1)[0].detach().cpu().numpy()

    top_indices = np.argsort(probs)[::-1][: min(5, len(class_names))]
    top_rows = [
        {"Peringkat": rank, "Kelas": class_names[int(idx)], "Probabilitas": float(probs[int(idx)]), "Probabilitas (%)": float(probs[int(idx)] * 100)}
        for rank, idx in enumerate(top_indices, start=1)
    ]
    predicted_idx = int(top_indices[0])
    confidence = float(probs[predicted_idx])
    mask_ratio = float(stages["mask_ratio"])
    return {
        "Nama file": uploaded_file.name,
        "Format": image_format,
        "Lebar": int(rgb.shape[1]),
        "Tinggi": int(rgb.shape[0]),
        "Prediksi": class_names[predicted_idx],
        "Confidence (%)": confidence * 100,
        "Rasio mask": mask_ratio,
        "Peringatan confidence rendah": confidence < CONFIDENCE_THRESHOLD,
        "Peringatan segmentasi": mask_ratio < 0.05 or mask_ratio > 0.95,
        "Jumlah frame": frame_count,
        "Top 5": top_rows,
    }, stages

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 LeafGuard AI")
    st.caption("Plant disease image screening")
    st.divider()
    st.markdown("**Model**")
    st.write("DenseNet121 + handcrafted feature fusion")
    st.markdown("**Input**")
    st.write("JPG, JPEG, PNG, WEBP, BMP, TIFF, GIF, dan format yang didukung Pillow.")
    st.markdown("**Runtime**")
    st.write(f"{'GPU' if DEVICE.type == 'cuda' else 'CPU'} · PyTorch")
    st.divider()
    st.caption("Hasil merupakan prediksi model, bukan diagnosis agronomi definitif.")

# -----------------------------------------------------------------------------
# Main interface
# -----------------------------------------------------------------------------
left, right = st.columns([1.25, 0.75], gap="large")
with left:
    st.markdown('<div class="section-title">Unggah foto daun</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Pilih satu atau beberapa gambar. Format dibaca dari konten file, bukan hanya ekstensi.</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Pilih gambar daun",
        type=None,
        accept_multiple_files=True,
        help="Format gambar yang dikenali Pillow dapat dibaca. GIF/TIFF multi-frame memakai frame pertama.",
    )
with right:
    st.markdown('<div class="section-title">Panduan foto</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="result-card">
          <b>Untuk hasil pengujian yang lebih representatif</b>
          <ul>
            <li>Daun terlihat jelas dan tidak terlalu kecil.</li>
            <li>Gunakan pencahayaan yang cukup.</li>
            <li>Hindari blur dan objek yang menutupi daun.</li>
            <li>Foto lapangan dapat berbeda dari citra PlantVillage.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

run_clicked = st.button("🔍  Analisis gambar", type="primary", disabled=not bool(uploads), use_container_width=True)

if run_clicked and uploads:
    try:
        assets = load_model_assets()
    except Exception as exc:
        st.error(f"Model belum dapat dimuat: {exc}")
        st.stop()

    results = []
    visual_results = []
    failures = []
    progress = st.progress(0, text="Menyiapkan inferensi...")
    for idx, uploaded in enumerate(uploads):
        try:
            uploaded.seek(0)
            result, stages = predict_uploaded_image(uploaded, assets)
            results.append(result)
            visual_results.append((uploaded.name, result, stages))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            failures.append({"Nama file": uploaded.name, "Alasan": str(exc)})
        except Exception as exc:
            failures.append({"Nama file": uploaded.name, "Alasan": f"Gagal diproses: {exc}"})
        progress.progress((idx + 1) / len(uploads), text=f"Memproses {idx + 1}/{len(uploads)} gambar...")
    progress.empty()

    if not results:
        st.error("Tidak ada gambar yang berhasil diprediksi. Periksa format atau kualitas file.")
        if failures:
            st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
        st.stop()

    # Keep results in session state so CSV is only offered after the results have rendered.
    st.session_state["leafguard_results"] = results
    st.session_state["leafguard_visuals"] = visual_results
    st.session_state["leafguard_failures"] = failures

if "leafguard_results" in st.session_state:
    results = st.session_state["leafguard_results"]
    visual_results = st.session_state["leafguard_visuals"]
    failures = st.session_state.get("leafguard_failures", [])
    df = pd.DataFrame([{k: v for k, v in row.items() if k != "Top 5"} for row in results])

    st.divider()
    st.markdown('<div class="section-title">Ringkasan hasil pengujian</div>', unsafe_allow_html=True)
    avg_conf = df["Confidence (%)"].mean()
    low_count = int(df["Peringatan confidence rendah"].sum())
    c1, c2, c3 = st.columns(3)
    for col, label, value in [
        (c1, "Gambar berhasil", str(len(df))),
        (c2, "Rata-rata confidence", f"{avg_conf:.1f}%"),
        (c3, "Perlu ditinjau", str(low_count + int(df["Peringatan segmentasi"].sum()))),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

    st.dataframe(
        df.style.format({"Confidence (%)": "{:.2f}%", "Rasio mask": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown('<div class="section-title">Detail prediksi per gambar</div>', unsafe_allow_html=True)
    for name, result, stages in visual_results:
        with st.expander(f"{name}  ·  {result['Prediksi']}  ·  {result['Confidence (%)']:.2f}%", expanded=True):
            img_col, info_col = st.columns([1, 1.2], gap="large")
            with img_col:
                st.image(stages["original"], caption="Gambar asli", use_container_width=True)
            with info_col:
                st.markdown(f"### {result['Prediksi']}")
                if result["Peringatan confidence rendah"] or result["Peringatan segmentasi"]:
                    st.warning("Hasil perlu ditinjau. Confidence rendah atau segmentasi daun mungkin kurang baik.")
                else:
                    st.success("Prediksi melewati ambang pemeriksaan confidence.")
                st.metric("Confidence model", f"{result['Confidence (%)']:.2f}%")
                top_df = pd.DataFrame(result["Top 5"])
                st.dataframe(top_df[["Peringkat", "Kelas", "Probabilitas (%)"]].style.format({"Probabilitas (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
            with st.expander("Lihat tahapan preprocessing dan segmentasi"):
                v1, v2, v3 = st.columns(3)
                v1.image(stages["clahe"], caption="CLAHE", use_container_width=True)
                v2.image(stages["initial_mask"], caption="Mask Otsu", use_container_width=True)
                v3.image(stages["final_mask"], caption="Mask akhir", use_container_width=True)
                v1.image(stages["edges"], caption="Canny edges", use_container_width=True)
                v2.image(stages["cnn_input"], caption="Input CNN 224×224", use_container_width=True)
                v3.markdown(f"**Rasio mask:** {result['Rasio mask']:.4f}")

    if failures:
        st.warning(f"{len(failures)} file tidak berhasil diproses.")
        st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('<div class="section-title">Ekspor hasil</div>', unsafe_allow_html=True)
    st.caption("Periksa tabel dan detail prediksi di atas terlebih dahulu. CSV baru tersedia setelah hasil pengujian ditampilkan.")
    export_df = df.copy()
    for idx, row in enumerate(results):
        for rank, item in enumerate(row["Top 5"], start=1):
            export_df.loc[idx, f"Top{rank}_class"] = item["Kelas"]
            export_df.loc[idx, f"Top{rank}_probability_percent"] = item["Probabilitas (%)"]
    csv_bytes = export_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        "⬇️  Unduh hasil pengujian (CSV)",
        data=csv_bytes,
        file_name="plantvillage_inference_predictions.csv",
        mime="text/csv",
        type="primary",
    )
    if failures:
        failed_csv = pd.DataFrame(failures).to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button("Unduh daftar file gagal (CSV)", failed_csv, "inference_failed_images.csv", "text/csv")

st.markdown("<p class='small-note' style='text-align:center;margin-top:3rem'>LeafGuard AI · DenseNet121 Fusion · Hasil prediksi bersifat pendukung dan perlu verifikasi.</p>", unsafe_allow_html=True)

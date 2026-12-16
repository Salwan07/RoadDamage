import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from sample_utils.download import download_file

st.set_page_config(page_title="Lapor Kerusakan Jalan", page_icon="📷", layout="wide")

ROOT = Path(__file__).parent
REPORT_DIR = ROOT / "reports"
IMG_DIR = REPORT_DIR / "img"
REPORT_CSV = REPORT_DIR / "reports.csv"
IMG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_URL = "https://github.com/oracl4/RoadDamageDetection/raw/main/models/YOLOv8_Small_RDD.pt"
MODEL_LOCAL_PATH = ROOT / "models/YOLOv8_Small_RDD.pt"
download_file(MODEL_URL, MODEL_LOCAL_PATH, expected_size=89569358)

CLASSES = ["Retak memanjang", "Retak melintang", "Retak buaya", "Lubang"]


@st.cache_resource
def load_model():
    return YOLO(MODEL_LOCAL_PATH)


net = load_model()

st.caption("Inefficient Infrastructure Maintenance · Langkah 1: Input Warga")
st.title("📷 Lapor Kerusakan Jalan")
st.write(
    "Unggah foto jalan dan lokasinya. Sistem AI (YOLOv8) akan mendeteksi jenis kerusakan, "
    "lalu laporan masuk ke **Output Dashboard** untuk ditindaklanjuti petugas."
)

steps = st.columns(4)
for col, text in zip(steps, ["1. Input Warga", "2. Pra-Pemrosesan (OpenCV)", "3. Inferensi YOLOv8", "4. Output Dashboard"]):
    col.info(text)

# Langkah 1: foto + slider di luar form agar hasil deteksi tampil live
image_file = st.file_uploader("Foto jalan", type=["png", "jpg", "jpeg"])
conf = st.slider("Ambang keyakinan model", 0.0, 1.0, 0.5, 0.05)
st.caption("Turunkan ambang jika kerusakan tidak terdeteksi, naikkan jika ada deteksi yang salah.")

if image_file is None:
    st.info("Unggah foto jalan untuk memulai.")
    st.stop()

image = np.array(Image.open(image_file).convert("RGB"))
h, w = image.shape[:2]

# Pra-pemrosesan: samakan ukuran input model
resized = cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA)
result = net.predict(resized, conf=conf)[0]

class_ids = result.boxes.cls.cpu().numpy().astype(int)
counts = {name: int((class_ids == i).sum()) for i, name in enumerate(CLASSES)}
annotated = cv2.resize(result.plot(), (w, h), interpolation=cv2.INTER_AREA)

a, b = st.columns(2)
a.image(image, caption="Foto asli")
b.image(annotated, caption="Hasil deteksi")
if sum(counts.values()) == 0:
    st.warning("Tidak ada kerusakan terdeteksi pada ambang ini.")
else:
    st.write("**Kerusakan terdeteksi:** " + ", ".join(f"{k}: {v}" for k, v in counts.items() if v))

# Langkah 2: data laporan, dikirim bersama hasil deteksi yang sedang tampil
with st.form("laporan"):
    left, right = st.columns(2)
    nama = left.text_input("Nama pelapor (opsional)")
    catatan = left.text_area("Keterangan tambahan")
    alamat = right.text_input("Lokasi / alamat jalan *")
    c1, c2 = right.columns(2)
    lat = c1.number_input("Latitude (opsional)", value=None, format="%.6f", min_value=-90.0, max_value=90.0)
    lon = c2.number_input("Longitude (opsional)", value=None, format="%.6f", min_value=-180.0, max_value=180.0)
    submitted = st.form_submit_button("Kirim laporan", type="primary")

if submitted:
    if not alamat.strip():
        st.error("Lokasi wajib diisi.")
        st.stop()

    report_id = uuid.uuid4().hex[:8]
    img_path = IMG_DIR / f"{report_id}.jpg"
    Image.fromarray(annotated).save(img_path, quality=85)

    row = {
        "id": report_id,
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "pelapor": nama.strip() or "Anonim",
        "alamat": alamat.strip(),
        "lat": lat,
        "lon": lon,
        "catatan": catatan.strip(),
        **counts,
        "total": sum(counts.values()),
        "status": "Baru",
        "gambar": img_path.name,
    }
    pd.DataFrame([row]).to_csv(REPORT_CSV, mode="a", header=not REPORT_CSV.exists(), index=False)
    st.success(f"Laporan #{report_id} terkirim. Terima kasih!")

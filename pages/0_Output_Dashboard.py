import base64
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Output Dashboard", page_icon="🗺️", layout="wide")

REPORT_DIR = Path(__file__).parent.parent / "reports"
REPORT_CSV = REPORT_DIR / "reports.csv"
CLASSES = ["Retak memanjang", "Retak melintang", "Retak buaya", "Lubang"]
STATUSES = ["Baru", "Tervalidasi", "Dalam perbaikan", "Selesai", "Ditolak"]

st.caption("Inefficient Infrastructure Maintenance · Langkah 4: Output Dashboard")
st.title("🗺️ Dashboard Pemeliharaan")
st.write("Rekap laporan warga yang sudah dianalisis AI, siap divalidasi dan ditindaklanjuti.")

if not REPORT_CSV.exists():
    st.info("Belum ada laporan. Kirim laporan dari halaman **Home** terlebih dahulu.")
    st.stop()

df = pd.read_csv(REPORT_CSV, dtype={"id": str}).fillna({"catatan": ""})

# Filter
f1, f2 = st.columns(2)
status_filter = f1.multiselect("Status", STATUSES, default=STATUSES)
only_damage = f2.toggle("Hanya laporan dengan kerusakan terdeteksi")
view = df[df["status"].isin(status_filter)]
if only_damage:
    view = view[view["total"] > 0]

# Ringkasan
m = st.columns(4)
m[0].metric("Total laporan", len(view))
m[1].metric("Titik kerusakan terdeteksi", int(view["total"].sum()))
m[2].metric("Lubang perlu ditinjau lebih dulu", int(view.loc[view["status"] != "Selesai", "Lubang"].sum()))
m[3].metric("Laporan selesai", int((view["status"] == "Selesai").sum()))

left, right = st.columns(2)
with left:
    st.subheader("Jumlah per jenis kerusakan")
    st.bar_chart(view[CLASSES].sum().rename("Jumlah"))
with right:
    st.subheader("Peta laporan")
    geo = view.dropna(subset=["lat", "lon"])
    if geo.empty:
        st.caption("Belum ada laporan dengan koordinat.")
    else:
        st.map(geo, latitude="lat", longitude="lon")

# Validasi laporan: petugas mengubah status langsung di tabel
@st.cache_data
def thumbnail(name):
    # ImageColumn can't read local paths, so embed a small JPEG as a data URI
    path = REPORT_DIR / "img" / name
    if not path.exists():
        return None
    img = Image.open(path)
    img.thumbnail((240, 240))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


st.subheader("Daftar laporan")
edited = st.data_editor(
    view.assign(foto=view["gambar"].map(thumbnail)).sort_values("waktu", ascending=False),
    column_order=["foto", "id", "waktu", "pelapor", "alamat", *CLASSES, "total", "status", "catatan"],
    column_config={
        "foto": st.column_config.ImageColumn("foto hasil deteksi", width="medium"),
        "status": st.column_config.SelectboxColumn("status", options=STATUSES, required=True),
    },
    disabled=[c for c in df.columns if c != "status"] + ["foto"],
    hide_index=True,
    width="stretch",
)
if st.button("Simpan perubahan status", type="primary"):
    df = df.set_index("id")
    df.update(edited.set_index("id")[["status"]])
    df.reset_index().to_csv(REPORT_CSV, index=False)
    st.success("Status tersimpan.")
    st.rerun()

st.subheader("Detail laporan")
pick = st.selectbox(
    "Pilih laporan",
    view["id"],
    format_func=lambda i: f"#{i} · {view.set_index('id').at[i, 'alamat']}",
)
if pick:
    r = view.set_index("id").loc[pick]
    a, b = st.columns([2, 1])
    a.image(str(REPORT_DIR / "img" / r["gambar"]))
    b.markdown(
        f"**Lokasi:** {r['alamat']}  \n**Waktu:** {r['waktu']}  \n**Pelapor:** {r['pelapor']}  \n"
        f"**Status:** {r['status']}  \n**Keterangan:** {r['catatan'] or '-'}"
    )
    b.table(r[CLASSES].rename("Jumlah"))

st.download_button("Unduh rekap (CSV)", df.to_csv(index=False), "rekap_laporan.csv", "text/csv")

st.divider()
with st.expander("⚠️ Hapus semua laporan"):
    st.write(f"Menghapus **{len(df)} laporan** beserta fotonya. Tindakan ini tidak bisa dibatalkan.")
    confirm = st.checkbox("Saya yakin ingin menghapus semua laporan")
    if st.button("Hapus semua laporan", type="primary", disabled=not confirm):
        REPORT_CSV.unlink(missing_ok=True)
        for img in (REPORT_DIR / "img").glob("*.jpg"):
            img.unlink()
        thumbnail.clear()
        st.rerun()

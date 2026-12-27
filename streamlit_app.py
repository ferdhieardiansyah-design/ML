import hashlib
import io
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

from inference import (
    MODEL_NAMES,
    load_classes,
    load_model,
    overlay,
    predict_with_gradcam,
    preprocess,
)

STATIC_DIR = Path(__file__).parent / "static"
MIN_PREDICTION_CONFIDENCE = 0.6

st.set_page_config(page_title="Rimbun — Cek Kondisi Buah", page_icon="🍃", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background-color: #f6f7ef; color: #183b2b; }
    [data-testid="stHeader"] { background: rgba(246, 247, 239, 0.9); }
    .main .block-container { max-width: 1080px; padding-top: 2rem; }
    h1, h2, h3 { color: #183b2b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_classes():
    return load_classes()


@st.cache_resource(max_entries=1)
def get_model(name):
    return load_model(name)


CLASSES = get_classes()

st.title("🍃 Rimbun")
st.caption("Kenali kondisi buah dengan bantuan model visi komputer.")

check_tab, performance_tab = st.tabs(["Cek kondisi buah", "Performa model"])

with check_tab:
    st.subheader("Unggah atau ambil foto buah")
    st.info(
        "Prediksi ini hanya mengklasifikasikan tampilan buah. "
        "Ini bukan alat untuk memastikan kandungan formalin."
    )
    selected_model = st.selectbox(
        "Model klasifikasi",
        MODEL_NAMES,
        format_func=lambda name: f"{name}"
        + (" · rekomendasi" if name == "EfficientNetB0" else ""),
    )

    input_method = st.radio(
        "Cara memasukkan foto", ["Unggah foto", "Ambil foto"], horizontal=True
    )
    if input_method == "Unggah foto":
        uploaded_image = st.file_uploader(
            "Pilih foto (JPG atau PNG)", type=["jpg", "jpeg", "png"], key="upload_image"
        )
        image_file = uploaded_image
    else:
        image_file = st.camera_input("Ambil foto buah", key="camera_image")
    if image_file is not None:
        image_bytes = image_file.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()
        st.image(image_bytes, caption="Foto yang akan dianalisis", width=360)

        if st.button("Analisis kondisi buah", type="primary"):
            try:
                x = preprocess(io.BytesIO(image_bytes))
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("File tidak bisa dibaca. Gunakan foto JPG atau PNG.")
            else:
                with st.spinner("Model sedang menganalisis foto..."):
                    model = get_model(selected_model)
                    probabilities, cam = predict_with_gradcam(model, x)
                    st.session_state["prediction"] = {
                        "key": (image_key, selected_model),
                        "probabilities": probabilities.tolist(),
                        "gradcam": overlay(x, cam).astype("uint8"),
                    }

        prediction = st.session_state.get("prediction")
        if prediction and prediction["key"] == (image_key, selected_model):
            probabilities = prediction["probabilities"]
            best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
            confidence = probabilities[best_index]

            if confidence < MIN_PREDICTION_CONFIDENCE:
                st.warning(
                    "Foto belum dikenali dengan cukup yakin sebagai buah. "
                    "Pastikan buah terlihat jelas, lalu coba foto kembali."
                )
            else:
                st.success(f"Prediksi: **{CLASSES[best_index]}**")

            st.metric("Keyakinan tertinggi", f"{confidence:.1%}")
            st.subheader("Probabilitas per kondisi")
            for label, probability in sorted(
                zip(CLASSES, probabilities), key=lambda result: result[1], reverse=True
            ):
                st.progress(probability, text=f"{label} · {probability:.1%}")

            st.subheader("Area yang memengaruhi prediksi (Grad-CAM)")
            st.image(
                prediction["gradcam"],
                caption="Visualisasi area perhatian model",
                width=360,
            )

with performance_tab:
    st.subheader("Performa di balik prediksi")
    st.write(
        "Perbandingan dua model pada test set berisi 626 gambar. "
        "EfficientNetB0 dipilih berdasarkan val macro F1 terbaik: 0,849."
    )
    st.warning(
        "Model menilai tampilan buah, bukan kandungan kimia. "
        "Kelas Formalin-mixed bukan pengujian formalin."
    )
    chart_columns = st.columns(2)
    for column, model_name in zip(chart_columns, MODEL_NAMES):
        with column:
            st.markdown(f"#### {model_name}")
            for metric in ("accuracy", "loss"):
                chart_path = STATIC_DIR / f"{model_name}_{metric}.png"
                st.image(
                    str(chart_path),
                    caption=f"{model_name} · {metric.title()} training",
                    width="stretch",
                )

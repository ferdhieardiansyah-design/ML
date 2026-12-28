import hashlib
import html
import io
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

from fruit_inference import (
    MIN_IMAGENET_FRUIT_PROBABILITY,
    MODEL_NAMES,
    fruit_probability,
    load_classes,
    load_fruit_detector,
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
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      color-scheme: light;
      --bg: #f6f7ef; --ink: #183b2b; --muted: #738176; --card: #fff;
      --green: #276b45; --green-dark: #17472f; --lime: #d9ef91;
      --line: #e8ede4; --shadow: 0 20px 60px rgba(34,65,43,.08);
      --c0: #b57829; --c1: #398455; --c2: #bf6250;
    }
    [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--ink); }
    [data-testid="stMainBlockContainer"] {
      max-width: 1236px; padding: 0 28px 28px;
    }
    [data-testid="stHeader"] { display: none; }
    [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
    .main, .main p, .main label, .main button, .main input {
      font-family: "DM Sans", sans-serif;
    }
    .main p { color: var(--muted); }
    h1, h2, h3 { color: var(--ink); font-family: "Manrope", sans-serif; }
    .leaf-backdrop { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: 0; }
    .leaf-library { position: absolute; width: 0; height: 0; }
    .leaf-decoration {
      position: absolute; top: -120px; width: 82px; height: 82px;
      color: #6f914f; opacity: .52; filter: drop-shadow(0 4px 5px rgba(39,107,69,.1));
      animation: leaf-fall var(--fall-time) linear var(--fall-delay) infinite;
    }
    .leaf-one { left: 5%; width: 74px; height: 74px; --fall-time: 24s; --fall-delay: -18s; --drift: 70px; --angle: -24deg; --spin: 276deg; }
    .leaf-two { left: 17%; width: 55px; height: 55px; --fall-time: 28s; --fall-delay: -10s; --drift: -55px; --angle: 31deg; --spin: 320deg; }
    .leaf-three { left: 30%; width: 90px; height: 90px; --fall-time: 22s; --fall-delay: -4s; --drift: 65px; --angle: 17deg; --spin: 275deg; }
    .leaf-four { left: 42%; width: 65px; height: 65px; --fall-time: 26s; --fall-delay: -22s; --drift: -80px; --angle: -12deg; --spin: 350deg; }
    .leaf-five { left: 56%; width: 50px; height: 50px; --fall-time: 19s; --fall-delay: -12s; --drift: 44px; --angle: -31deg; --spin: 295deg; }
    .leaf-six { left: 68%; width: 92px; height: 92px; --fall-time: 30s; --fall-delay: -6s; --drift: -65px; --angle: 22deg; --spin: 330deg; }
    .leaf-seven { left: 81%; width: 60px; height: 60px; --fall-time: 23s; --fall-delay: -17s; --drift: 68px; --angle: 8deg; --spin: 285deg; }
    .leaf-eight { left: 93%; width: 78px; height: 78px; --fall-time: 27s; --fall-delay: -1s; --drift: -75px; --angle: -18deg; --spin: 360deg; }
    @keyframes leaf-fall {
      0% { transform: translate3d(0,0,0) rotate(var(--angle)); opacity: 0; }
      12%,86% { opacity: .52; }
      100% { transform: translate3d(var(--drift),calc(100vh + 260px),0) rotate(var(--spin)); opacity: 0; }
    }
    .topbar {
      height: 82px; display: flex; align-items: center; justify-content: space-between;
      border-bottom: 1px solid rgba(24,59,43,.09); position: relative; z-index: 1;
    }
    .brand {
      display: flex; align-items: center; gap: 10px; color: var(--ink);
      text-decoration: none; font: 800 21px "Manrope", sans-serif; letter-spacing: -.8px;
    }
    .topbar .brand { color: var(--ink) !important; text-decoration: none !important; }
    .brand-mark {
      width: 34px; height: 34px; border-radius: 12px; background: var(--green);
      color: var(--lime); display: grid; place-items: center; font-size: 19px;
    }
    .nav-link {
      font-size: 14px; text-decoration: none; font-weight: 700; color: var(--green);
      padding: 10px 16px; border: 1px solid #dbe5d9; border-radius: 999px;
    }
    .topbar .nav-link { color: var(--green) !important; text-decoration: none !important; }
    .hero {
      padding: 52px 0 30px; display: flex; align-items: flex-end;
      justify-content: space-between; gap: 24px;
    }
    .hero > div:first-child { flex: 1 1 auto; min-width: 0; }
    .eyebrow {
      color: var(--green); font-size: 12px; font-weight: 700;
      letter-spacing: 1.1px; text-transform: uppercase;
    }
    .hero h1 {
      font: 800 clamp(36px,6vw,58px)/1.08 "Manrope", sans-serif;
      letter-spacing: -2.5px; margin: 13px 0 10px;
    }
    .hero p { max-width: 590px; font-size: 16px; margin: 0; }
    .hero-note {
      display: flex; align-items: center; gap: 10px; background: #e9f0e2;
      border-radius: 16px; padding: 13px 16px; color: #46624a;
      font-size: 13px; flex: 0 0 235px; max-width: 235px;
    }
    .workspace { padding: 8px 0 28px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
      background: var(--card); border: 1px solid rgba(24,59,43,.06);
      border-radius: 24px; box-shadow: var(--shadow);
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 20px 22px; }
    .section-heading { display: flex; align-items: center; gap: 13px; margin-bottom: 14px; }
    .step {
      width: 38px; height: 38px; flex: none; display: grid; place-items: center;
      border-radius: 13px; background: #eaf2e5; color: var(--green);
      font: 800 14px "Manrope", sans-serif;
    }
    .section-heading h2 { font: 800 18px "Manrope", sans-serif; margin: 0 0 2px; letter-spacing: -.4px; }
    .section-heading p { margin: 0; font-size: 13px; }
    .stage-content { text-align: center; padding: 8px 0 14px; }
    .upload-icon {
      width: 62px; height: 62px; margin: 0 auto 15px; border-radius: 21px;
      background: #fff; display: grid; place-items: center; color: var(--green);
      box-shadow: 0 8px 24px rgba(34,65,43,.09);
    }
    .stage-content h3 {
      font: 800 17px "Manrope", sans-serif; letter-spacing: -.3px; margin: 0 0 5px;
    }
    .stage-content p { font-size: 13px; margin: 0; }
    div[data-testid="stRadio"] > label { display: none; }
    div[data-testid="stRadio"] [role="radiogroup"] { gap: 10px; }
    div[data-testid="stRadio"] [role="radiogroup"] label {
      background: #eff3ec; border: 1px solid var(--line); border-radius: 13px;
      padding: 8px 13px; color: var(--green);
    }
    div[data-testid="stRadio"] [role="radiogroup"] label > div:first-child { display: none; }
    div[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
      background: var(--green); color: #fff;
    }
    div[data-testid="stFileUploaderDropzone"] {
      min-height: 150px; border: 1px dashed #b8c8b3; border-radius: 19px;
      background: #eef2e9; align-items: center; justify-content: center;
    }
    div[data-testid="stFileUploaderDropzone"] button,
    div[data-testid="stCameraInput"] button {
      border-radius: 12px; color: var(--green); border-color: #dbe5d9;
    }
    div[data-testid="stFileUploaderDropzone"] small { color: var(--muted); }
    .st-key-capture-card [data-testid="stImage"] img,
    .st-key-results-card [data-testid="stImage"] img { border-radius: 14px; }
    .main button[kind="primary"] {
      background: var(--green); border: 0; border-radius: 13px; color: #fff;
      min-height: 46px; font-weight: 700; box-shadow: 0 7px 16px rgba(39,107,69,.16);
    }
    .main button[kind="primary"]:hover { background: var(--green-dark); color: #fff; }
    .main [data-testid="stSelectbox"] > label {
      color: #526456; font-size: 12px; font-weight: 700;
    }
    .main [data-testid="stSelectbox"] [data-baseweb="select"] > div {
      min-height: 46px; border-radius: 12px; border-color: #dfe7dc;
      background: #fff; color: var(--ink);
    }
    .main [data-baseweb="select"] div, .main [data-baseweb="select"] span { color: var(--ink); }
    .model-tip {
      display: flex; gap: 10px; padding: 13px; margin-top: 10px;
      border-radius: 13px; background: #f5f7f1; color: #68786b; font-size: 12px;
    }
    .privacy { color: #718074; font-size: 12px; margin: 13px 2px 0; }
    .results-top {
      display: flex; justify-content: space-between; align-items: flex-start;
      gap: 16px; padding-bottom: 19px; border-bottom: 1px solid var(--line);
    }
    .results-title h2 { font: 800 22px "Manrope", sans-serif; letter-spacing: -.7px; margin: 0 0 4px; }
    .results-title p { font-size: 13px; margin: 0; }
    .verdict {
      background: #eaf3e7; color: var(--green); border-radius: 999px;
      padding: 8px 13px; font-size: 13px; font-weight: 700;
    }
    .bars { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 12px; padding: 19px 0; }
    .row { padding: 13px; border: 1px solid var(--line); border-radius: 14px; }
    .row-head { display: flex; justify-content: space-between; gap: 6px; font-size: 12px; font-weight: 700; margin-bottom: 9px; }
    .track { height: 7px; background: #edf0e9; border-radius: 8px; overflow: hidden; }
    .fill { height: 100%; border-radius: inherit; }
    .imgs { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .image-caption {
      background: #f6f8f3; border: 1px solid var(--line); border-radius: 15px;
      padding: 10px; color: #58685b; font-size: 12px;
    }
    .note {
      display: flex; gap: 13px; align-items: flex-start; margin: 4px 0 44px;
      padding: 16px 18px; background: #fff9e9; border: 1px solid #f4e9c9;
      border-radius: 16px; color: #71613c; font-size: 13px;
    }
    .note strong { color: #594c30; }
    .note-icon { font-size: 19px; line-height: 1.2; }
    .page-footer {
      border-top: 1px solid rgba(24,59,43,.09); padding: 17px 0 23px;
      display: flex; justify-content: space-between; gap: 15px;
      color: #879287; font-size: 12px;
    }
    .performance-section { padding-top: 32px; }
    .performance-section h2 { font: 800 28px "Manrope", sans-serif; }
    .performance-section [data-testid="stImage"] img { border-radius: 12px; }
    @media(max-width:760px) {
      [data-testid="stMainBlockContainer"] { padding: 0 18px 24px; }
      .topbar { height: 70px; }
      .hero { padding: 39px 0 24px; align-items: flex-start; flex-direction: column; }
      .hero-note { max-width: none; }
      .bars, .imgs { grid-template-columns: 1fr; }
      .page-footer { flex-direction: column; }
      .leaf-decoration { opacity: .32; }
      .leaf-four, .leaf-six, .leaf-eight { display: none; }
    }
    @media(prefers-reduced-motion:reduce) { .leaf-decoration { animation: none; } }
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


@st.cache_resource(max_entries=1)
def get_fruit_detector():
    return load_fruit_detector()


CLASSES = get_classes()

st.markdown(
    """
    <div class="leaf-backdrop" aria-hidden="true">
      <svg class="leaf-library"><defs><symbol id="leaf-sprig" viewBox="0 0 100 100">
        <path d="M14 88C37 67 61 42 84 11" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/>
        <path d="M34 69C17 70 8 59 7 41c14-1 27 3 35 17C38 64 36 67 34 69Z" fill="#c5dfa8" stroke="currentColor" stroke-width="1.5"/>
        <path d="M47 56C48 38 59 26 80 22c1 18-6 31-24 39" fill="#b5d295" stroke="currentColor" stroke-width="1.5"/>
        <path d="M62 38C57 21 62 10 75 3c10 12 12 25 4 38" fill="#c5dfa8" stroke="currentColor" stroke-width="1.5"/>
        <path d="M15 44c10 5 16 12 21 21m44-40C69 35 62 43 55 55M75 7c-1 11-5 20-12 31" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
      </symbol></defs></svg>
      <svg class="leaf-decoration leaf-one" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-two" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-three" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-four" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-five" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-six" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-seven" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
      <svg class="leaf-decoration leaf-eight" viewBox="0 0 100 100"><use href="#leaf-sprig"/></svg>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <header class="topbar">
      <a class="brand" href="#top" aria-label="Rimbun, beranda">
        <span class="brand-mark">✳</span>rimbun<span style="color:#87a16d">.</span>
      </a>
      <a class="nav-link" href="#performance">Lihat performa model <span aria-hidden="true">↗</span></a>
    </header>
    <section class="hero" id="top">
      <div>
        <span class="eyebrow">Kenali buahmu lebih dekat</span>
        <h1>Segar atau tidak?</h1>
        <p>Ambil foto buah langsung dari kamera atau unggah gambar. Rimbun membantu membaca kondisi visual buah dalam sekejap.</p>
      </div>
      <div class="hero-note"><span aria-hidden="true">🍃</span><span>Hasil analisis visual yang praktis, kapan saja.</span></div>
    </section>
    """,
    unsafe_allow_html=True,
)

capture_column, settings_column = st.columns([1.3, 0.8], gap="large")
with settings_column:
    with st.container(border=True, key="settings-card"):
        st.markdown(
            """
            <div class="section-heading">
              <span class="step">02</span>
              <div><h2>Atur pemeriksaan</h2><p>Pilih model untuk menganalisis foto.</p></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_model = st.selectbox(
            "Model analisis",
            MODEL_NAMES,
            format_func=lambda name: (
                f"{name} · akurasi "
                + ("82,9%" if name == "EfficientNetB0" else "78,9%")
            ),
            label_visibility="collapsed",
        )
        st.markdown(
            """
            <div class="model-tip"><span aria-hidden="true">✦</span>
              <span>EfficientNetB0 memberikan akurasi tertinggi pada data pengujian.</span>
            </div>
            <p class="privacy">Foto hanya dipakai untuk pemeriksaan ini dan tidak disimpan oleh aplikasi.</p>
            """,
            unsafe_allow_html=True,
        )

with capture_column:
    with st.container(border=True, key="capture-card"):
        st.markdown(
            """
            <div class="section-heading">
              <span class="step">01</span>
              <div><h2>Tambahkan foto buah</h2><p>Gunakan kamera atau pilih gambar dari perangkat.</p></div>
            </div>
            <div class="stage-content">
              <span class="upload-icon" aria-hidden="true">
                <svg width="27" height="27" viewBox="0 0 24 24" fill="none"
                  stroke="currentColor" stroke-width="1.7" stroke-linecap="round"
                  stroke-linejoin="round"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/>
                  <path d="M5 14v5a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-5"/></svg>
              </span>
              <h3>Siap memeriksa kesegaran?</h3>
              <p>Seret foto ke sini atau pilih salah satu cara di bawah.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        input_method = st.radio(
            "Sumber foto",
            ["Unggah foto", "Buka kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if input_method == "Unggah foto":
            image_files = st.file_uploader(
                "Pilih foto (JPG atau PNG)",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                accept_multiple_files=True,
                key="upload_image",
            )
        else:
            camera_image = st.camera_input(
                "Ambil foto buah", label_visibility="collapsed", key="camera_image"
            )
            image_files = [camera_image] if camera_image is not None else []

        image_inputs = [
            {"name": image_file.name or f"Foto {index + 1}", "bytes": image_file.getvalue()}
            for index, image_file in enumerate(image_files)
        ]
        image_key = (
            tuple(hashlib.sha256(item["bytes"]).hexdigest() for item in image_inputs)
            if image_inputs
            else None
        )
        if image_inputs:
            st.caption(f"{len(image_inputs)} foto dipilih")
            preview_columns = st.columns(min(3, len(image_inputs)))
            for index, item in enumerate(image_inputs):
                with preview_columns[index % len(preview_columns)]:
                    st.image(
                        item["bytes"],
                        caption=item["name"],
                        width="stretch",
                    )

        if st.button(
            f"Periksa {len(image_inputs)} foto  →"
            if len(image_inputs) > 1
            else "Periksa kondisi buah  →",
            type="primary",
            width="stretch",
            disabled=not image_inputs,
        ):
            results = []
            with st.spinner(f"Sedang memeriksa {len(image_inputs)} foto..."):
                detector = get_fruit_detector()
                model = get_model(selected_model)
                progress = st.progress(0, text="Memeriksa foto 1...")
                for index, item in enumerate(image_inputs):
                    try:
                        x = preprocess(io.BytesIO(item["bytes"]))
                    except (UnidentifiedImageError, OSError, ValueError):
                        results.append(
                            {
                                "name": item["name"],
                                "error": "File tidak bisa dibaca. Gunakan foto JPG atau PNG.",
                            }
                        )
                    else:
                        fruit_score = fruit_probability(detector, x)
                        if fruit_score < MIN_IMAGENET_FRUIT_PROBABILITY:
                            results.append(
                                {
                                    "name": item["name"],
                                    "error": (
                                        "Objek pada foto tidak dikenali sebagai buah. "
                                        "Silakan unggah atau ambil foto buah yang terlihat jelas."
                                    ),
                                }
                            )
                        else:
                            probabilities, cam = predict_with_gradcam(model, x)
                            results.append(
                                {
                                    "name": item["name"],
                                    "probabilities": probabilities.tolist(),
                                    "original": x[0].numpy().astype("uint8"),
                                    "gradcam": overlay(x, cam).astype("uint8"),
                                }
                            )
                    progress.progress(
                        (index + 1) / len(image_inputs),
                        text=f"Memeriksa foto {index + 1} dari {len(image_inputs)}...",
                    )
                progress.empty()
            st.session_state["prediction"] = {
                "key": (image_key, selected_model),
                "results": results,
            }

prediction = st.session_state.get("prediction")
if prediction and image_key and prediction["key"] == (image_key, selected_model):
    colors = ("var(--c0)", "var(--c1)", "var(--c2)")
    for result_index, result in enumerate(prediction["results"], start=1):
        with st.container(border=True, key=f"results-card-{result_index}"):
            if "error" in result:
                st.markdown(
                    f"""
                    <div class="results-top">
                      <div class="results-title"><h2>Foto {result_index}</h2>
                        <p>{html.escape(result["name"])}</p></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.error(result["error"])
                continue

            probabilities = result["probabilities"]
            best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
            confidence = probabilities[best_index]
            if confidence < MIN_PREDICTION_CONFIDENCE:
                st.markdown(
                    f"""
                    <div class="results-top">
                      <div class="results-title"><h2>Foto {result_index}</h2>
                        <p>{html.escape(result["name"])}</p></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.error(
                    "Foto ini tidak dikenali sebagai buah atau model belum cukup yakin. "
                    "Silakan unggah atau ambil foto buah yang terlihat jelas."
                )
                continue

            verdict = CLASSES[best_index]

            st.markdown(
                f"""
                <div class="results-top">
                  <div class="results-title"><h2>Hasil foto {result_index}</h2>
                    <p>{html.escape(result["name"])} · Perkiraan dari tampilan foto.</p></div>
                  <span class="verdict">{html.escape(verdict)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            rows = []
            for index, (label, probability) in enumerate(zip(CLASSES, probabilities)):
                safe_label = html.escape(label)
                percentage = probability * 100
                rows.append(
                    f'<div class="row"><div class="row-head"><span>{safe_label}</span>'
                    f'<span>{percentage:.1f}%</span></div><div class="track">'
                    f'<div class="fill" style="width:{percentage:.1f}%;background:{colors[index]}">'
                    "</div></div></div>"
                )
            st.markdown(f'<div class="bars">{"".join(rows)}</div>', unsafe_allow_html=True)
            image_columns = st.columns(2)
            with image_columns[0]:
                st.image(
                    result["original"],
                    caption="Foto yang diperiksa",
                    width="stretch",
                )
            with image_columns[1]:
                st.image(
                    result["gradcam"],
                    caption="Grad-CAM · area merah paling memengaruhi prediksi",
                    width="stretch",
                )

st.markdown(
    """
    <aside class="note"><span class="note-icon" aria-hidden="true">ⓘ</span>
      <span><strong>Catatan penting</strong><br>Ini hanya klasifikasi tampilan visual,
      <b>bukan uji formalin</b>. Kandungan formalin hanya dapat dipastikan melalui uji
      kimia. Hasil untuk apel dan kelas Formalin-mixed lebih sering keliru.</span>
    </aside>
    <footer class="page-footer"><span>Rimbun · Kenali kondisi buah dengan lebih mudah.</span>
      <span>Hasil bersifat perkiraan.</span></footer>
    <div id="performance" class="performance-section">
      <span class="eyebrow">Transparansi model</span>
      <h2>Performa di balik prediksi.</h2>
      <p>Perbandingan dua model pada test set berisi 626 gambar. EfficientNetB0 dipilih
      berdasarkan val macro F1 terbaik: 0,849.</p>
    </div>
    """,
    unsafe_allow_html=True,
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

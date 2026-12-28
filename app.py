import numpy as np
from flask import Flask, jsonify, render_template, request

from fruit_inference import (
    data_url,
    load_classes,
    load_models,
    overlay,
    predict_with_gradcam,
    preprocess,
)

CLASSES = load_classes()
MODELS = load_models()
MIN_PREDICTION_CONFIDENCE = 0.6

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # batas unggah 10 MB


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.post("/predict")
def predict():
    file = request.files.get("image")
    model = MODELS.get(request.form.get("model"))
    if file is None or model is None:
        return jsonify(error="Pilih foto dan model terlebih dahulu."), 400
    try:
        x = preprocess(file)
    except Exception:
        return jsonify(error="File tidak bisa dibaca. Gunakan foto JPG atau PNG."), 400
    probs, cam = predict_with_gradcam(model, x)
    if float(np.max(probs)) < MIN_PREDICTION_CONFIDENCE:
        return jsonify(
            error="Foto tidak dikenali sebagai buah. Pastikan buah terlihat jelas, lalu coba foto kembali."
        ), 422
    return jsonify(
        results=[{"label": c, "prob": float(p)} for c, p in zip(CLASSES, probs)],
        original=data_url(x[0].numpy()),
        gradcam=data_url(overlay(x, cam)),
    )


if __name__ == "__main__":
    app.run(debug=False)

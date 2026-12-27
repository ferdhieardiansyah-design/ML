import base64
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "model"
CLASSES = json.loads((MODEL_DIR / "classes.json").read_text())
MODELS = {n: tf.keras.models.load_model(MODEL_DIR / f"{n}.keras", compile=False)
          for n in ["EfficientNetB0", "MobileNetV2"]}
MIN_PREDICTION_CONFIDENCE = 0.6

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # batas unggah 10 MB


def preprocess(file):
    """Samakan dengan training: EXIF, 256x256, JPEG, lalu 224x224."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB").resize((256, 256))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    x = tf.image.decode_jpeg(buf.getvalue(), channels=3)
    return tf.image.resize(x, (224, 224))[None]


def predict_with_gradcam(model, x):
    """Jalankan layer satu per satu agar feature map backbone bisa diambil."""
    with tf.GradientTape() as tape:
        out, features = x, None
        for layer in model.layers[1:]:  # lewati InputLayer
            out = layer(out, training=False)
            if isinstance(layer, tf.keras.Model):  # backbone CNN
                features = out
                tape.watch(features)
        probs = out[0]
        score = probs[tf.argmax(probs)]
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return probs.numpy(), cam.numpy()


def data_url(array):
    buf = io.BytesIO()
    Image.fromarray(array.astype("uint8")).save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(x, cam):
    base = x[0].numpy()
    cam = tf.image.resize(cam[..., None], (224, 224)).numpy()[..., 0]
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    return np.clip(0.6 * base + 0.4 * heat, 0, 255)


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

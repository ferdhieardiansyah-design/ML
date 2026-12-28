import base64
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "model"
MODEL_NAMES = ("EfficientNetB0", "MobileNetV2")
# MobileNetV2 ImageNet classes for common fruits.
IMAGENET_FRUIT_CLASS_IDS = (948, 949, 950, 951, 952, 953, 954, 955, 956, 957)
MIN_IMAGENET_FRUIT_PROBABILITY = 0.005


def load_classes():
    return json.loads((MODEL_DIR / "classes.json").read_text())


def load_model(name):
    if name not in MODEL_NAMES:
        raise ValueError(f"Model tidak dikenal: {name}")
    return tf.keras.models.load_model(MODEL_DIR / f"{name}.keras", compile=False)


def load_fruit_detector():
    weights_path = MODEL_DIR / "mobilenet_v2_imagenet.h5"
    return tf.keras.applications.MobileNetV2(
        include_top=True,
        weights=str(weights_path),
    )


def fruit_probability(detector, x):
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    scores = detector(x, training=False)[0]
    fruit_scores = tf.gather(scores, IMAGENET_FRUIT_CLASS_IDS)
    return float(tf.reduce_sum(fruit_scores).numpy())


def load_models():
    return {name: load_model(name) for name in MODEL_NAMES}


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
        for layer in model.layers[1:]:
            out = layer(out, training=False)
            if isinstance(layer, tf.keras.Model):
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

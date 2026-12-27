"""Klasifikasi kondisi buah: MobileNetV2 vs EfficientNetB0 (FruitVision, 50% subset raw).

Google Colab (GPU T4):
    !pip install -q datasets imagehash
    !python train_fruitvision.py
"""
import json
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from datasets import load_dataset
from PIL import ImageOps
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow.keras import layers

SEED, SIZE, BATCH = 42, 224, 32
OUT, IMG = Path("outputs"), Path("data")
OUT.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

# 1. Unduh data asli (tanpa augmentasi bawaan), perkecil, hitung perceptual hash
ds = load_dataset("Project-AgML/FruitVision_quality_classification", "raw", split="train")
classes = ds.features["label"].names
rows, bits = [], []
for i, ex in enumerate(ds):
    im = ImageOps.exif_transpose(ex["image"]).convert("RGB").resize((256, 256))
    path = IMG / f"{i}.jpg"
    im.save(path, quality=95)
    rows.append((str(path), ex["label"], ex["fruit"]))
    bits.append(imagehash.phash(im).hash.flatten())
df = pd.DataFrame(rows, columns=["path", "label", "fruit"])

# Ambil 50% dari tiap kombinasi kelas + buah (sekitar 5.077 gambar)
idx = df.groupby(["label", "fruit"]).sample(frac=0.5, random_state=SEED).index.sort_values()
df = df.loc[idx].reset_index(drop=True)
bits = [bits[i] for i in idx]
print("Jumlah gambar dipakai:", len(df))
print(df.label.value_counts())
assert len(df) >= 5000, "Sampel di bawah syarat minimal modul"

# 2. Foto yang nyaris kembar harus berada di split yang sama (cegah data leakage)
b = np.where(np.array(bits), 1.0, -1.0).astype("float32")
parent = list(range(len(df)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for i in range(len(df)):
    dist = (64 - b[i + 1:] @ b[i]) / 2  # jarak Hamming
    for j in np.where(dist <= 4)[0] + i + 1:
        parent[find(int(j))] = find(i)
df["group"] = [find(i) for i in range(len(df))]
print("Jumlah grup:", df.group.nunique(), "| grup terbesar:", df.group.value_counts().max())

# 3. Split 70/15/15, stratifikasi kelas + jenis buah
strata = df.label.astype(str) + "_" + df.fruit
folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
df["split"] = "train"
for k, (_, idx) in enumerate(folds.split(df, strata, df.group)):
    if k < 6:
        df.loc[idx, "split"] = "val" if k < 3 else "test"
df.to_csv(OUT / "split.csv", index=False)
print(pd.crosstab(df.split, df.label))


def load(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (SIZE, SIZE)), label


def make_ds(split):
    d = df[df.split == split]
    data = tf.data.Dataset.from_tensor_slices((d.path.values, d.label.values))
    if split == "train":
        data = data.shuffle(len(d), seed=SEED)
    return data.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)


train, val, test = make_ds("train"), make_ds("val"), make_ds("test")


# 4. Model: augmentasi dan preprocessing ada di dalam model, aplikasi web cukup kirim piksel 0-255
def build(name):
    inputs = tf.keras.Input((SIZE, SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    kwargs = dict(include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3))
    if name == "MobileNetV2":
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)
        base = tf.keras.applications.MobileNetV2(**kwargs)
    else:  # EfficientNetB0 sudah punya preprocessing sendiri
        base = tf.keras.applications.EfficientNetB0(**kwargs)
    base.trainable = False
    x = base(x, training=False)  # BatchNorm tetap dalam mode inferensi
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(classes), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name=name), base


def fit(model, lr, epochs):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    return model.fit(train, validation_data=val, epochs=epochs, callbacks=[stop]).history


def predict(model, data):
    return model.predict(data).argmax(axis=1)


results = []
for name in ["MobileNetV2", "EfficientNetB0"]:
    model, base = build(name)
    h1 = fit(model, 1e-3, 10)          # tahap 1: latih classifier
    base.trainable = True              # tahap 2: fine-tuning 30 layer terakhir
    for layer in base.layers[:-30]:
        layer.trainable = False
    h2 = fit(model, 1e-5, 10)

    for key in ["loss", "accuracy"]:
        plt.figure()
        plt.plot(h1[key] + h2[key], label="train")
        plt.plot(h1[f"val_{key}"] + h2[f"val_{key}"], label="val")
        plt.axvline(len(h1[key]) - 0.5, ls="--", c="gray")
        plt.title(f"{name} {key}")
        plt.legend()
        plt.savefig(OUT / f"{name}_{key}.png", dpi=150)
        plt.close()

    y = df[df.split == "test"].label.values
    pred = predict(model, test)
    val_f1 = f1_score(df[df.split == "val"].label, predict(model, val), average="macro")
    report = classification_report(y, pred, target_names=classes, digits=4)
    print(name, "\n", report)
    (OUT / f"{name}_report.txt").write_text(report)
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=classes, xticks_rotation=30)
    plt.tight_layout()
    plt.savefig(OUT / f"{name}_cm.png", dpi=150)
    plt.close()

    fruit = df[df.split == "test"].fruit.values
    print({f: round(accuracy_score(y[fruit == f], pred[fruit == f]), 4) for f in np.unique(fruit)})
    model.save(OUT / f"{name}.keras")
    results.append({"model": name, "val_macro_f1": val_f1,
                    "test_accuracy": accuracy_score(y, pred),
                    "test_macro_f1": f1_score(y, pred, average="macro"),
                    "parameter": model.count_params()})

pd.DataFrame(results).to_csv(OUT / "perbandingan.csv", index=False)
(OUT / "classes.json").write_text(json.dumps(classes))
print(pd.DataFrame(results))

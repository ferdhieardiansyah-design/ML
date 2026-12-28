# Cek Kondisi Buah: MobileNetV2 vs EfficientNetB0

## Latar belakang dan tujuan
Penilaian kondisi buah pascapanen secara manual bersifat subjektif. Proyek ini membandingkan dua CNN
untuk mengklasifikasikan tampilan buah: Fresh, Rotten, dan Formalin-mixed. **Bukan alat uji formalin.**

## Dataset
[FruitVision](https://huggingface.co/datasets/Project-AgML/FruitVision_quality_classification) (Bijoy dkk., 2025,
Data in Brief 61, 111752), lisensi CC BY-NC-ND 4.0. Dipakai sampel terstratifikasi 50% dari subset raw
(5.077 dari 10.154 gambar, seed 42). Foto mirip (perceptual hash) dikelompokkan agar tidak bocor antar split.

## Menjalankan
    python -m venv .venv
    .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
    pip install -r requirements.txt
    python app.py                  # buka http://127.0.0.1:5000

Untuk menjalankan versi Streamlit secara lokal:

    streamlit run streamlit_app.py

Di halaman utama, unggah satu atau beberapa foto JPG/PNG sekaligus; hasil tiap foto akan ditampilkan terpisah. Pilih **Buka kamera** untuk mengambil satu foto langsung. Izinkan akses kamera saat diminta browser. Akses kamera memerlukan HTTPS atau alamat `localhost` (termasuk `127.0.0.1`).

Di versi Streamlit, foto diperiksa dahulu dengan MobileNetV2 ImageNet. Jika gabungan probabilitas kelas buahnya di bawah 0,5%, foto ditolak; prediksi kondisi dengan keyakinan di bawah 60% juga ditolak. Pemeriksaan ini membantu menyaring foto seperti tangkapan layar, tetapi tetap heuristik dan dapat keliru pada buah yang rusak, tertutup, atau difoto dari sudut yang tidak biasa.

## Deploy ke Render
1. Buat repository GitHub khusus untuk proyek ini, lalu push `app.py`, `templates/`, `model/`, `requirements.txt`, dan file proyek lain yang diperlukan. Jangan unggah `.venv` atau seluruh folder home; `.gitignore` sudah mengecualikan `.venv`.
2. Di [Render Dashboard](https://dashboard.render.com), pilih **New + → Web Service**, lalu hubungkan repository proyek tersebut.
3. Pilih **Python 3** dan isi:

   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn --workers 1 --timeout 120 --bind 0.0.0.0:$PORT app:app`

4. Pilih instance dan tekan **Deploy Web Service**. Setelah build berhasil, buka URL `onrender.com` yang diberikan Render. URL tersebut memakai HTTPS, jadi browser dapat meminta izin kamera.
5. Cek log jika deploy gagal. Paket gratis Render memiliki RAM 512 MB, sedangkan aplikasi memuat TensorFlow dan dua model sekaligus; jika proses kehabisan memori, gunakan instance dengan RAM lebih besar.

Render akan deploy ulang otomatis ketika ada perubahan yang di-push ke branch repository yang terhubung.

## Deploy ke Streamlit Community Cloud
1. Pastikan repository GitHub berisi `streamlit_app.py`, `fruit_inference.py`, `model/`, `static/`, dan `requirements.txt`.
2. Buka [Streamlit Community Cloud](https://share.streamlit.io) dan hubungkan akun GitHub.
3. Pilih **Create app**, repository, branch `main`, dan file utama `streamlit_app.py`.
4. Tekan **Deploy**. Streamlit akan memasang dependensi dari `requirements.txt`.

Jika deploy gagal karena batas memori, coba jalankan di lingkungan dengan RAM lebih besar. Aplikasi hanya memuat model yang dipilih; pergantian model dapat memerlukan pemuatan ulang.

## Model
Transfer learning dari ImageNet: classifier dilatih dulu, lalu fine-tuning 30 layer terakhir.

Streamlit memakai bobot MobileNetV2 ImageNet tambahan di `model/mobilenet_v2_imagenet.h5` untuk menyaring foto yang tidak dikenali sebagai buah. Bobot berasal dari [Keras Applications](https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5).

## Hasil (test, 626 gambar)
| Model | Val macro F1 | Test accuracy | Test macro F1 | Parameter |
|---|---|---|---|---|
| MobileNetV2 | 0,820 | 78,9% | 0,786 | 2.261.827 |
| EfficientNetB0 | **0,849** | **82,9%** | **0,823** | 4.053.414 |

- EfficientNetB0 dipilih berdasarkan val macro F1.
- Formalin-mixed paling sering tertukar dengan Fresh: 45 dari 189 (EfficientNetB0), 70 dari 189 (MobileNetV2).
- Fine-tuning tidak menurunkan val loss dibanding tahap pertama.

Dashboard hasil: http://127.0.0.1:5000/dashboard. Kode training: `train_fruitvision_5000.py`, hasil mentah: folder `hasil/`.

## Live demo
https://rimbuncekbuah.streamlit.app/

## Grafik
![EfficientNetB0_accuracy](EfficientNetB0_accuracy.png)
![EfficientNetB0_cm](EfficientNetB0_cm.png)
![EfficientNetB0_loss](EfficientNetB0_loss.png)
![MobileNetV2_accuracy](MobileNetV2_accuracy.png)
![MobileNetV2_cm](MobileNetV2_cm.png)
![MobileNetV2_loss](MobileNetV2_loss.png)

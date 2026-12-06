# Coffee Bean Defect Detection with YOLOv12s

Deteksi cacat biji kopi (9 kelas) menggunakan **YOLOv12s** pada gambar 640×640. Proyek ini mencakup pemeriksaan kualitas dataset (duplikasi, validasi label, integritas gambar), resize, training, dan evaluasi pada test set. Inferensi dilakukan pada gambar utuh, tanpa SAHI.

## Dataset

- **Sumber:** [coffee-bean-defects-2](https://universe.roboflow.com/habibah-zulfa/coffee-bean-defects-2-kae3g/dataset/1) (Roboflow Universe, workspace `habibah-zulfa`), lisensi CC BY 4.0
- **Format:** YOLOv8 (bounding box)
- **Resolusi asli:** 3024 × 3024, di-resize menjadi 640 × 640

| Split | Gambar | Objek |
|-------|-------:|------:|
| Train | 1.240  | 2.344 |
| Valid | 352    | 690   |
| Test  | 177    | 344   |
| **Total** | **1.769** | **3.378** |

| Kelas | Jumlah objek |
|-------|-------------:|
| black | 521 |
| broken | 221 |
| foreign | 579 |
| fraghusk | 169 |
| green | 453 |
| husk | 517 |
| immature | 272 |
| infested | 412 |
| sour | 234 |

Dataset tidak disertakan di repo. Notebook mengunduhnya langsung dari Roboflow.

## Alur Kerja

1. **Akses dataset:** download via Roboflow API (API key diinput lewat `getpass`)
2. **Pemeriksaan duplikasi:** SHA-256 (exact), perceptual hash pHash pada crop objek (near-duplicate), dan nama file, untuk mendeteksi kebocoran data antar-split
3. **Analisis distribusi kelas** per split
4. **Validasi label:** format, class ID, koordinat, dan dimensi bounding box
5. **Validasi integritas gambar:** gambar rusak dan pasangan gambar–label yang hilang
6. **Resize 640 × 640:** label YOLO ternormalisasi, jadi tidak perlu diubah
7. **Modeling YOLOv12s:** training, kurva loss/mAP, evaluasi test set, confusion matrix, dan visualisasi prediksi

## Konfigurasi Training

| Parameter | Nilai |
|-----------|-------|
| Model | `yolo12s.pt` (pretrained) |
| Image size | 640 |
| Epochs | 100 (early stopping, patience 20) |
| Batch size | 8 |
| Optimizer | auto |
| Augmentasi tambahan | `flipud=0.5` |
| Seed | 42 |
| Mixed precision | aktif (AMP) |

## Hasil (Test Set)

> Isi tabel ini setelah training selesai (lihat bagian 8.5 pada notebook).

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Inferensi (ms/img) |
|-------|----------:|-------:|-------:|----------:|-------------------:|
| YOLOv12s | - | - | - | - | - |

Metrik per kelas tersimpan di `per_class_test_metrics.csv` pada folder hasil training.

## Struktur Repo

```
.
├── Project_Deep_Learning_YOLOv12s.ipynb   # preprocessing + modeling
├── README.md
├── requirements.txt
└── .gitignore
```

## Cara Menjalankan

1. Clone repo dan siapkan lingkungan dengan GPU CUDA.

   ```bash
   git clone https://github.com/<username>/coffee-bean-defect-detection-yolov12.git
   cd coffee-bean-defect-detection-yolov12
   pip install -r requirements.txt
   ```

2. Buka `Project_Deep_Learning_YOLOv12s.ipynb` di Jupyter dan jalankan sel secara berurutan.
3. Masukkan **Roboflow API Key** saat diminta. Key bisa dilihat di pengaturan akun Roboflow.
4. Jika muncul `ImportError: libxcb.so.1` pada `import cv2`, gunakan versi headless:

   ```bash
   pip uninstall -y opencv-python opencv-contrib-python
   pip install opencv-python-headless
   ```

   lalu restart kernel.

Path kerja pada notebook berada di `/home/jovyan/DL/`. Ubah sesuai lingkungan kamu.

## Kebutuhan

- Python 3.10+
- GPU NVIDIA dengan CUDA (diuji pada kelas RTX 2060 6 GB, batch size 8)
- `ultralytics`, `roboflow`, `pyyaml`, `ImageHash`, `pandas`, `matplotlib`, `Pillow`, `opencv-python-headless`

## Catatan

- Tiga kelas dengan data paling sedikit adalah `fraghusk`, `broken`, dan `sour`, sehingga performanya perlu diperhatikan secara khusus pada evaluasi per kelas.
- Jangan commit API key, folder dataset, hasil training, atau bobot model ke repo (lihat `.gitignore`).

## Lisensi dan Kredit

- Dataset: CC BY 4.0, oleh `habibah-zulfa` melalui Roboflow Universe
- Model dan framework: [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv12)

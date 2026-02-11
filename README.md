# Sistem Klasifikasi Citra Dua Tahap - Alpukat

Sistem web untuk klasifikasi objek umum dan klasifikasi kematangan alpukat menggunakan deep learning.

## 🎯 Fitur Utama

- **Tahap 1**: Deteksi objek umum menggunakan MobileNetV2 (ImageNet pretrained)
- **Tahap 2**: Klasifikasi kematangan alpukat (mentah, setengah matang, matang) menggunakan ResNet50
- **Frontend**: React + Vite dengan UI modern dan responsif
- **Backend**: FastAPI dengan PyTorch untuk inferensi model
- **Real-time**: Upload gambar dan dapatkan hasil prediksi secara instan

## 🏗️ Arsitektur

```
┌─────────────┐      HTTP POST      ┌──────────────┐
│   React     │ ──────────────────> │   FastAPI    │
│  Frontend   │                     │   Backend    │
└─────────────┘                     └──────────────┘
                                           │
                                           ├─> MobileNetV2 (Stage 1)
                                           │   └─> Deteksi Objek
                                           │
                                           └─> ResNet50 (Stage 2)
                                               └─> Klasifikasi Kematangan
```

## 🚀 Quick Start

### Prerequisites

- Node.js 18+ dan npm
- Python 3.9+
- pip

### 1. Clone Repository

```bash
git clone <repository-url>
cd <project-folder>
```

### 2. Setup Backend

```bash
cd backend
pip install -r requirements.txt
python main.py
```

Backend akan berjalan di `http://localhost:8000`

### 3. Setup Frontend

```bash
# Dari root project
npm install
npm run dev
```

Frontend akan berjalan di `http://localhost:5173`

### 4. Akses Aplikasi

Buka browser dan akses `http://localhost:5173`

## 📖 Dokumentasi Lengkap

Lihat [DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md) untuk:

- Panduan instalasi detail
- Training model custom
- Deployment production
- API documentation
- Troubleshooting

## 🧪 Testing

### Test Backend API

```bash
# Health check
curl http://localhost:8000/health

# Test prediction
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/image.jpg"
```

### Test Frontend

1. Upload gambar alpukat atau objek lain
2. Klik tombol "Klasifikasi"
3. Lihat hasil prediksi

## 📊 Contoh Response

### Alpukat terdeteksi:

```json
{
  "stage1": {
    "detected_object": "avocado",
    "confidence": 0.95
  },
  "stage2": {
    "is_avocado": true,
    "ripeness": "matang",
    "confidence": 0.87
  }
}
```

### Objek lain:

```json
{
  "stage1": {
    "detected_object": "banana",
    "confidence": 0.92
  },
  "stage2": {
    "is_avocado": false,
    "message": "Objek bukan alpukat"
  }
}
```

## 🔧 Teknologi

**Frontend:**

- React 18
- Vite 5
- CSS3

**Backend:**

- FastAPI
- PyTorch
- Torchvision
- Pillow

**Models:**

- MobileNetV2 (ImageNet pretrained)
- ResNet50 (Custom trained)

## 📁 Struktur Project

```
project/
├── backend/
│   ├── main.py                    # FastAPI server
│   ├── train_avocado_model.py    # Training script
│   ├── requirements.txt
│   └── Dockerfile
├── src/
│   ├── components/
│   │   └── ImageClassifier.jsx
│   ├── services/
│   │   └── api.js
│   └── App.jsx
├── DEPLOYMENT_GUIDE.md
└── README.md
```

## 🎓 Untuk Penelitian/Skripsi

Sistem ini dirancang untuk keperluan penelitian dan skripsi dengan:

- Arsitektur dua tahap yang jelas
- Dokumentasi lengkap
- Kode yang mudah dipahami dan dimodifikasi
- Metrics dan evaluasi model
- Deployment guide untuk production

## 📝 Lisensi

MIT License

## 👥 Kontribusi

Kontribusi sangat diterima! Silakan buat issue atau pull request.

## 📧 Kontak

Untuk pertanyaan atau diskusi, silakan buka issue di repository ini.

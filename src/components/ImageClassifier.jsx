import { useState, useEffect } from "react";
import { classifyImage } from "../services/api";
import "./ImageClassifier.css";

const ImageClassifier = () => {
  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Load data dari localStorage saat komponen mount
  useEffect(() => {
    const savedPreviewUrl = localStorage.getItem("previewUrl");
    const savedResult = localStorage.getItem("result");

    // Validasi: hanya load jika base64 (bukan blob URL)
    if (savedPreviewUrl && savedPreviewUrl.startsWith("data:image")) {
      setPreviewUrl(savedPreviewUrl);
    } else if (savedPreviewUrl) {
      // Hapus blob URL lama yang tidak valid
      localStorage.removeItem("previewUrl");
    }

    if (savedResult) {
      try {
        setResult(JSON.parse(savedResult));
      } catch (e) {
        // Hapus data corrupt
        localStorage.removeItem("result");
      }
    }
  }, []);

  // Simpan result ke localStorage setiap kali ada perubahan
  useEffect(() => {
    if (result) {
      localStorage.setItem("result", JSON.stringify(result));
    }
  }, [result]);

  const handleImageSelect = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedImage(file);

      // Convert image to base64 untuk disimpan ke localStorage
      const reader = new FileReader();
      reader.onloadend = () => {
        const base64String = reader.result;
        setPreviewUrl(base64String);
        localStorage.setItem("previewUrl", base64String);
      };
      reader.readAsDataURL(file);

      setResult(null);
      setError(null);
      localStorage.removeItem("result");
    }
  };

  const handleClassify = async () => {
    if (!previewUrl) {
      setError("Silakan pilih gambar terlebih dahulu");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      // Convert base64 ke File object jika selectedImage tidak ada (setelah refresh)
      let fileToUpload = selectedImage;

      if (!fileToUpload && previewUrl) {
        // Convert base64 to blob
        const response = await fetch(previewUrl);
        const blob = await response.blob();
        fileToUpload = new File([blob], "image.jpg", { type: blob.type });
      }

      const data = await classifyImage(fileToUpload);
      setResult(data);
      localStorage.setItem("result", JSON.stringify(data));
    } catch (err) {
      setError("Gagal mengklasifikasi gambar. Pastikan backend berjalan.");
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedImage(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);

    // Hapus dari localStorage
    localStorage.removeItem("previewUrl");
    localStorage.removeItem("result");
  };

  return (
    <div className="classifier-container">
      <h1>Sistem Klasifikasi Citra Dua Tahap</h1>
      <p className="subtitle">
        Deteksi objek umum → Klasifikasi kematangan alpukat
      </p>

      <div className="upload-section">
        <input
          type="file"
          accept="image/*"
          onChange={handleImageSelect}
          id="image-input"
          className="file-input"
        />
        <label htmlFor="image-input" className="file-label">
          {selectedImage ? "Ganti Gambar" : "Pilih Gambar"}
        </label>
      </div>

      {previewUrl && (
        <div className="preview-section">
          <h3>Preview Gambar</h3>
          <img src={previewUrl} alt="Preview" className="preview-image" />
          <div className="button-group">
            <button
              onClick={handleClassify}
              disabled={loading}
              className="btn btn-primary">
              {loading ? "Memproses..." : "Klasifikasi"}
            </button>
            <button onClick={handleReset} className="btn btn-secondary">
              Reset
            </button>
          </div>
        </div>
      )}

      {error && (
        <div className="error-message">
          <p>❌ {error}</p>
        </div>
      )}

      {result && (
        <div className="result-section">
          <h2>Hasil Klasifikasi</h2>

          {/* Stage 1: General Object Detection */}
          <div className="result-card">
            <h3>📊 Tahap 1: Deteksi Objek Umum</h3>
            <div className="result-item">
              <span className="label">Objek Terdeteksi:</span>
              <span className="value">{result.stage1.detected_object}</span>
            </div>
            <div className="result-item">
              <span className="label">Confidence:</span>
              <span className="value">
                {(result.stage1.confidence * 100).toFixed(2)}%
              </span>
            </div>

            <details className="top5-details">
              <summary>Top 5 Prediksi</summary>
              <ul className="top5-list">
                {result.stage1.top5_predictions.map((pred, idx) => (
                  <li key={idx}>
                    {pred.class}: {(pred.confidence * 100).toFixed(2)}%
                  </li>
                ))}
              </ul>
            </details>
          </div>

          {/* Stage 2: Avocado Ripeness Classification */}
          <div className="result-card">
            <h3>🥑 Tahap 2: Klasifikasi Kematangan Alpukat</h3>
            {result.stage2.is_avocado ? (
              <>
                <div className="result-item highlight">
                  <span className="label">Tingkat Kematangan:</span>
                  <span className="value ripeness">
                    {result.stage2.ripeness.replace("_", " ").toUpperCase()}
                  </span>
                </div>
                <div className="result-item">
                  <span className="label">Confidence:</span>
                  <span className="value">
                    {(result.stage2.confidence * 100).toFixed(2)}%
                  </span>
                </div>

                <div className="probabilities">
                  <h4>Probabilitas Semua Kelas:</h4>
                  {Object.entries(result.stage2.all_probabilities).map(
                    ([key, value]) => (
                      <div key={key} className="prob-item">
                        <span>{key.replace("_", " ")}:</span>
                        <div className="prob-bar">
                          <div
                            className="prob-fill"
                            style={{ width: `${value * 100}%` }}></div>
                        </div>
                        <span>{(value * 100).toFixed(1)}%</span>
                      </div>
                    ),
                  )}
                </div>
              </>
            ) : (
              <div className="info-message">
                <p>ℹ️ {result.stage2.message}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default ImageClassifier;

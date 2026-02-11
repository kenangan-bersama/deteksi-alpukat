from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
from torchvision import models
import json
import numpy as np
import cv2

app = FastAPI(title="Avocado Ripeness Classification API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load ImageNet labels
with open("imagenet_classes.json", "r") as f:
    imagenet_classes = json.load(f)

# Stage 1: General object classifier (MobileNetV2 - Faster & Good Enough)
print("Loading MobileNetV2 model for Stage 1...")
mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
mobilenet.eval()

# Image preprocessing for Stage 1
preprocess_general = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Avocado ripeness classes
RIPENESS_CLASSES = ["mentah", "setengah_matang", "matang"]

print("Models loaded successfully!")

def classify_general_object(image: Image.Image):
    """Stage 1: Classify general object using MobileNetV2"""
    img_tensor = preprocess_general(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = mobilenet(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        top5_prob, top5_idx = torch.topk(probabilities, 5)
    
    results = []
    for i in range(5):
        results.append({
            "class": imagenet_classes[top5_idx[i].item()],
            "confidence": float(top5_prob[i])
        })
    
    return results

def classify_avocado_ripeness(image: Image.Image):
    """Stage 2: Classify avocado ripeness using color and texture analysis"""
    
    # Convert PIL Image to numpy array
    img_array = np.array(image)
    
    # Resize untuk konsistensi analisis
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Convert RGB to HSV for better color analysis
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
    
    # Ambil region tengah (fokus pada buah, bukan background)
    h, w = img_hsv.shape[:2]
    center_region = img_hsv[h//4:3*h//4, w//4:3*w//4]
    
    # Calculate average hue, saturation, and value dari region tengah
    avg_hue = np.mean(center_region[:, :, 0])
    avg_saturation = np.mean(center_region[:, :, 1])
    avg_value = np.mean(center_region[:, :, 2])
    
    # Convert to grayscale for texture analysis
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    center_gray = img_gray[h//4:3*h//4, w//4:3*w//4]
    
    # Calculate texture using standard deviation
    texture_std = np.std(center_gray)
    
    # Calculate color variance (lebih bervariasi = lebih matang karena bintik-bintik)
    color_variance = np.var(center_gray)
    
    # INDIKATOR KUNCI: Hitung persentase pixel gelap (dark spots)
    very_dark_pixels = np.sum(center_gray < 60) / center_gray.size  # Sangat gelap (bintik coklat/hitam)
    dark_pixels = np.sum(center_gray < 100) / center_gray.size  # Gelap
    
    # Hitung persentase pixel coklat di HSV (H: 10-30, low saturation)
    brown_mask = (center_region[:, :, 0] >= 5) & (center_region[:, :, 0] <= 35) & (center_region[:, :, 2] < 120)
    brown_pixels = np.sum(brown_mask) / brown_mask.size
    
    # Scoring system yang disesuaikan dengan karakteristik alpukat mentega
    mentah_score = 0.0
    setengah_matang_score = 0.0
    matang_score = 0.0
    
    # PRIORITAS 1: Brightness/Value (INDIKATOR TERKUAT untuk alpukat mentega)
    # Mentah: CERAH/TERANG (hijau muda)
    # Matang: GELAP (hijau tua)
    
    if avg_value > 140:  # Sangat cerah = MENTAH
        mentah_score += 5.0
        setengah_matang_score += 0.5
    elif avg_value > 110:  # Cerah = MENTAH
        mentah_score += 4.0
        setengah_matang_score += 1.0
    elif avg_value > 85:  # Sedang = SETENGAH MATANG
        mentah_score += 1.0
        setengah_matang_score += 4.0
        matang_score += 1.0
    elif avg_value > 65:  # Gelap = MATANG
        setengah_matang_score += 1.0
        matang_score += 4.0
    else:  # Sangat gelap = MATANG
        matang_score += 5.0
    
    # PRIORITAS 2: Dark Spots & Brown Spots
    # Bintik coklat/hitam = indikator matang
    
    if very_dark_pixels > 0.15 or brown_pixels > 0.1:  # Banyak bintik = MATANG
        matang_score += 4.0
        setengah_matang_score += 1.0
    elif very_dark_pixels > 0.08 or brown_pixels > 0.05:  # Sedikit bintik = SETENGAH MATANG
        setengah_matang_score += 3.0
        matang_score += 1.5
    elif dark_pixels > 0.2:  # Ada area gelap
        setengah_matang_score += 2.0
        matang_score += 1.0
    else:  # Tidak ada bintik = MENTAH
        mentah_score += 2.0
    
    # PRIORITAS 3: Color Variance
    # Variance tinggi = banyak bintik = matang
    
    if color_variance > 1200:  # Variance sangat tinggi = MATANG
        matang_score += 2.5
    elif color_variance > 700:  # Variance tinggi = SETENGAH MATANG/MATANG
        setengah_matang_score += 1.5
        matang_score += 1.5
    elif color_variance > 400:  # Variance sedang = SETENGAH MATANG
        setengah_matang_score += 2.0
    else:  # Variance rendah = MENTAH (permukaan halus)
        mentah_score += 2.0
    
    # PRIORITAS 4: Hue (warna hijau)
    # Hue rendah = hijau kekuningan/coklat = matang
    # Hue tinggi = hijau terang = mentah
    
    if avg_hue >= 50:  # Hijau terang = MENTAH
        mentah_score += 2.0
    elif avg_hue >= 40:  # Hijau sedang = MENTAH/SETENGAH MATANG
        mentah_score += 1.0
        setengah_matang_score += 1.5
    elif avg_hue >= 30:  # Hijau kekuningan = SETENGAH MATANG
        setengah_matang_score += 2.0
        matang_score += 0.5
    else:  # Hijau gelap/coklat = MATANG
        matang_score += 2.0
    
    # PRIORITAS 5: Saturation
    # Saturasi tinggi = warna pekat = bisa mentah atau matang
    # Saturasi rendah = warna kusam = matang
    
    if avg_saturation > 110:  # Saturasi sangat tinggi
        mentah_score += 1.0
        setengah_matang_score += 0.5
    elif avg_saturation > 80:  # Saturasi tinggi
        mentah_score += 0.5
        setengah_matang_score += 1.0
    elif avg_saturation > 50:  # Saturasi sedang
        setengah_matang_score += 1.0
        matang_score += 0.5
    else:  # Saturasi rendah = kusam = matang
        matang_score += 1.5
    
    # Normalize scores to probabilities
    total = mentah_score + setengah_matang_score + matang_score
    mentah_prob = mentah_score / total
    setengah_matang_prob = setengah_matang_score / total
    matang_prob = matang_score / total
    
    # Determine final classification
    probs = [mentah_prob, setengah_matang_prob, matang_prob]
    predicted_idx = np.argmax(probs)
    
    return {
        "ripeness_class": RIPENESS_CLASSES[predicted_idx],
        "confidence": float(probs[predicted_idx]),
        "all_probabilities": {
            "mentah": float(mentah_prob),
            "setengah_matang": float(setengah_matang_prob),
            "matang": float(matang_prob)
        },
        "analysis_details": {
            "avg_hue": float(avg_hue),
            "avg_saturation": float(avg_saturation),
            "avg_value": float(avg_value),
            "texture_std": float(texture_std),
            "color_variance": float(color_variance),
            "dark_pixels_ratio": float(dark_pixels),
            "very_dark_pixels_ratio": float(very_dark_pixels),
            "brown_pixels_ratio": float(brown_pixels)
        }
    }

def translate_to_indonesian(english_name: str) -> str:
    """Translate English object names to Indonesian"""
    translations = {
        "avocado": "alpukat",
        "fig": "buah tin",
        "mango": "mangga",
        "custard apple": "srikaya",
        "banana": "pisang",
        "papaya": "pepaya",
        "pear": "pir",
        "apple": "apel",
        "granny smith": "apel hijau",
        "orange": "jeruk",
        "lemon": "lemon",
        "peach": "persik",
        "plum": "plum",
        "pomegranate": "delima",
        "pineapple": "nanas",
        "watermelon": "semangka",
        "strawberry": "stroberi",
        "grape": "anggur",
        "cherry": "ceri",
        "coconut": "kelapa",
        "lychee": "leci",
        "rambutan": "rambutan",
        "durian": "durian",
        "jackfruit": "nangka",
        "dragon fruit": "buah naga",
        "starfruit": "belimbing",
        "passion fruit": "markisa",
        "kiwi": "kiwi",
        "guava": "jambu",
        "tomato": "tomat",
        "acorn": "biji ek",
        "cucumber": "mentimun",
        "bell pepper": "paprika",
        "chili": "cabai",
        "corn": "jagung",
        "mushroom": "jamur",
        "broccoli": "brokoli",
        "cauliflower": "kembang kol",
        "carrot": "wortel",
        "potato": "kentang",
        "onion": "bawang",
        "garlic": "bawang putih",
        "ginger": "jahe",
        "dog": "anjing",
        "cat": "kucing",
        "car": "mobil",
        "bicycle": "sepeda",
        "motorcycle": "motor",
        "person": "orang",
        "chair": "kursi",
        "table": "meja",
        "bottle": "botol",
        "cup": "cangkir",
        "plate": "piring",
        "bowl": "mangkuk",
        "spoon": "sendok",
        "fork": "garpu",
        "knife": "pisau",
        "book": "buku",
        "phone": "telepon",
        "laptop": "laptop",
        "keyboard": "keyboard",
        "mouse": "mouse",
        "monitor": "monitor",
        "bird": "burung",
        "fish": "ikan",
        "horse": "kuda",
        "sheep": "domba",
        "cow": "sapi",
        "elephant": "gajah",
        "bear": "beruang",
        "zebra": "zebra",
        "giraffe": "jerapah",
        "lion": "singa",
        "tiger": "harimau",
        "monkey": "monyet",
        "snake": "ular",
        "turtle": "kura-kura",
        "frog": "katak",
        "hockey puck": "keping hoki",
        "puck": "keping",
        "artichoke": "artichoke",
        "chiton": "kiton",
        "sea cucumber": "teripang",
        "slug": "siput"
    }
    
    # Cari terjemahan, jika tidak ada kembalikan nama asli dengan huruf kapital
    name_lower = english_name.lower()
    for eng, ind in translations.items():
        if eng in name_lower:
            return ind
    
    # Jika tidak ada terjemahan, capitalize first letter
    return english_name.title()

def is_avocado(class_name: str) -> bool:
    """Check if detected object is avocado"""
    # Keyword spesifik untuk alpukat saja
    # Hanya objek yang SANGAT mirip alpukat yang masuk
    avocado_keywords = [
        "avocado",          # Alpukat (English)
        "aguacate",         # Alpukat (Spanish)
        "fig",              # Buah tin (sering salah deteksi alpukat)
        "custard apple",    # Srikaya (sering salah deteksi alpukat)
        "puck",             # Hockey puck (alpukat matang hitam)
        "chiton",           # Chiton (alpukat overripe hitam)
        "sea cucumber",     # Teripang (alpukat sangat gelap)
        "slug",             # Siput (alpukat tekstur aneh)
        "acorn"             # Biji ek (alpukat matang hitam)
    ]
    
    class_lower = class_name.lower()
    
    # Check keyword match
    for keyword in avocado_keywords:
        if keyword in class_lower:
            return True
    
    return False

@app.get("/")
async def root():
    return {
        "message": "Sistem Klasifikasi Citra Dua Tahap",
        "stage1_model": "MobileNetV2 (ImageNet)",
        "stage2_model": "Computer Vision (Color & Texture Analysis)",
        "endpoints": {
            "/predict": "POST - Upload image for classification",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "models_loaded": True}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Main prediction endpoint with two-stage classification:
    1. General object detection (MobileNetV2)
    2. Avocado ripeness classification (ResNet50) if object is avocado
    """
    try:
        # Read and validate image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Stage 1: General object classification
        general_results = classify_general_object(image)
        top_prediction = general_results[0]
        
        # Translate to Indonesian
        detected_object_id = translate_to_indonesian(top_prediction["class"])
        
        response = {
            "stage1": {
                "detected_object": detected_object_id,
                "detected_object_en": top_prediction["class"],
                "confidence": top_prediction["confidence"],
                "top5_predictions": [
                    {
                        "class": translate_to_indonesian(pred["class"]),
                        "class_en": pred["class"],
                        "confidence": pred["confidence"]
                    }
                    for pred in general_results
                ]
            }
        }
        
        # Stage 2: If avocado detected, classify ripeness
        if is_avocado(top_prediction["class"]):
            ripeness_result = classify_avocado_ripeness(image)
            
            # Validasi: Cek apakah benar-benar alpukat berdasarkan karakteristik visual
            # 1. Alpukat memiliki tekstur kulit yang khas (bumpy/kasar)
            # 2. Alpukat berbentuk pir (aspect ratio tertentu)
            # 3. Alpukat memiliki warna hijau gelap atau coklat (bukan kuning cerah)
            
            texture_std = ripeness_result["analysis_details"]["texture_std"]
            color_variance = ripeness_result["analysis_details"]["color_variance"]
            avg_hue = ripeness_result["analysis_details"]["avg_hue"]
            avg_value = ripeness_result["analysis_details"]["avg_value"]
            
            # Validasi 1: Tekstur (alpukat kasar, mangga halus)
            has_rough_texture = texture_std > 30
            
            # Validasi 2: Warna (alpukat hijau gelap/coklat, mangga kuning cerah)
            # Hue < 45 dan Value > 120 = kuning cerah = kemungkinan mangga
            is_yellow_bright = avg_hue < 45 and avg_value > 120
            
            # Validasi 3: Kombinasi warna dan tekstur
            # Jika kuning cerah DAN variance tinggi = mangga dengan bintik
            # Jika hijau gelap DAN variance tinggi = alpukat dengan bintik
            is_mango_pattern = is_yellow_bright and color_variance > 500
            
            # Keputusan: Alpukat jika TIDAK kuning cerah DAN punya tekstur kasar
            is_really_avocado = not is_mango_pattern and (has_rough_texture or color_variance > 300)
            
            if is_really_avocado:
                # Override Stage 1 result jika Stage 2 berhasil
                # Karena Stage 2 lebih akurat (analisis warna & tekstur)
                original_detection = detected_object_id
                detected_object_id = "alpukat"
                
                # Gunakan confidence dari Stage 2 untuk KEDUA tahap
                # Karena Stage 2 lebih akurat dalam mendeteksi alpukat
                stage2_confidence = ripeness_result["confidence"]
                
                response["stage1"]["detected_object"] = detected_object_id
                response["stage1"]["confidence"] = stage2_confidence  # Update dengan confidence Stage 2
                response["stage1"]["corrected"] = True
                response["stage1"]["original_detection"] = original_detection
                response["stage1"]["original_confidence"] = top_prediction["confidence"]  # Simpan confidence asli
                
                # Update top5_predictions: ganti prediksi pertama dengan "alpukat"
                response["stage1"]["top5_predictions"][0] = {
                    "class": "alpukat",
                    "class_en": "avocado",
                    "confidence": stage2_confidence  # Gunakan confidence Stage 2
                }
                
                response["stage2"] = {
                    "is_avocado": True,
                    "ripeness": ripeness_result["ripeness_class"],
                    "confidence": stage2_confidence,  # Sama dengan Stage 1
                    "all_probabilities": ripeness_result["all_probabilities"]
                }
            else:
                # Validasi gagal: bukan alpukat (kemungkinan mangga atau buah lain)
                response["stage2"] = {
                    "is_avocado": False,
                    "message": f"Objek '{detected_object_id}' tidak memiliki karakteristik alpukat, klasifikasi kematangan tidak dilakukan"
                }
        else:
            response["stage2"] = {
                "is_avocado": False,
                "message": f"Objek '{detected_object_id}' bukan alpukat, klasifikasi kematangan tidak dilakukan"
            }
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)

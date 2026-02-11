"""
Script untuk testing API endpoint
"""

import requests
import json
from pathlib import Path

API_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("Testing /health endpoint...")
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_predict(image_path):
    """Test predict endpoint"""
    print(f"Testing /predict endpoint with image: {image_path}")
    
    if not Path(image_path).exists():
        print(f"Error: Image file not found: {image_path}")
        return
    
    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f"{API_URL}/predict", files=files)
    
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
        print("="*60)
        
        # Stage 1
        print("\n📊 Stage 1: General Object Detection")
        print(f"Detected Object: {result['stage1']['detected_object']}")
        print(f"Confidence: {result['stage1']['confidence']:.2%}")
        
        print("\nTop 5 Predictions:")
        for i, pred in enumerate(result['stage1']['top5_predictions'], 1):
            print(f"  {i}. {pred['class']}: {pred['confidence']:.2%}")
        
        # Stage 2
        print("\n🥑 Stage 2: Avocado Ripeness Classification")
        if result['stage2']['is_avocado']:
            print(f"Ripeness: {result['stage2']['ripeness']}")
            print(f"Confidence: {result['stage2']['confidence']:.2%}")
            print("\nAll Probabilities:")
            for class_name, prob in result['stage2']['all_probabilities'].items():
                print(f"  {class_name}: {prob:.2%}")
        else:
            print(f"Message: {result['stage2']['message']}")
        
        print("\n" + "="*60)
    else:
        print(f"Error: {response.text}")
    print()

if __name__ == "__main__":
    print("="*60)
    print("API TESTING SCRIPT")
    print("="*60)
    print()
    
    # Test health
    test_health()
    
    # Test predict with sample images
    # Ganti dengan path gambar Anda
    test_images = [
        "test_images/avocado.jpg",
        "test_images/banana.jpg",
        "test_images/dog.jpg"
    ]
    
    for image_path in test_images:
        if Path(image_path).exists():
            test_predict(image_path)
        else:
            print(f"Skipping {image_path} (file not found)")
    
    print("\nNote: Pastikan backend server berjalan di http://localhost:8000")
    print("Jalankan: python main.py")

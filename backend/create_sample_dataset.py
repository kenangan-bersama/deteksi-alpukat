"""
Script untuk membuat struktur folder dataset
Untuk keperluan training model
"""

import os

def create_dataset_structure():
    """Create dataset folder structure"""
    
    base_dir = "dataset"
    splits = ["train", "val"]
    classes = ["mentah", "setengah_matang", "matang"]
    
    print("Creating dataset structure...")
    print(f"Base directory: {base_dir}/")
    
    for split in splits:
        for class_name in classes:
            path = os.path.join(base_dir, split, class_name)
            os.makedirs(path, exist_ok=True)
            print(f"  ✓ Created: {path}/")
    
    print("\nDataset structure created successfully!")
    print("\nNext steps:")
    print("1. Kumpulkan gambar alpukat untuk setiap kelas")
    print("2. Letakkan gambar di folder yang sesuai:")
    print(f"   - {base_dir}/train/mentah/")
    print(f"   - {base_dir}/train/setengah_matang/")
    print(f"   - {base_dir}/train/matang/")
    print(f"   - {base_dir}/val/mentah/")
    print(f"   - {base_dir}/val/setengah_matang/")
    print(f"   - {base_dir}/val/matang/")
    print("\n3. Jalankan training: python train_avocado_model.py")
    
    # Create README in dataset folder
    readme_content = """# Dataset Alpukat

## Struktur Folder

```
dataset/
├── train/
│   ├── mentah/           # Gambar alpukat mentah (hijau tua, keras)
│   ├── setengah_matang/  # Gambar alpukat setengah matang (hijau-coklat)
│   └── matang/           # Gambar alpukat matang (coklat gelap, lunak)
└── val/
    ├── mentah/
    ├── setengah_matang/
    └── matang/
```

## Panduan Pengumpulan Data

### Kelas 1: Mentah
- Warna: Hijau tua
- Tekstur: Keras saat ditekan
- Jumlah minimal: 100 gambar (train), 20 gambar (val)

### Kelas 2: Setengah Matang
- Warna: Hijau kecoklatan
- Tekstur: Sedikit lunak saat ditekan
- Jumlah minimal: 100 gambar (train), 20 gambar (val)

### Kelas 3: Matang
- Warna: Coklat gelap hingga hitam
- Tekstur: Lunak saat ditekan
- Jumlah minimal: 100 gambar (train), 20 gambar (val)

## Tips Pengumpulan Data

1. **Variasi Angle**: Ambil dari berbagai sudut
2. **Variasi Lighting**: Cahaya terang, redup, natural, artificial
3. **Variasi Background**: Background berbeda untuk generalisasi
4. **Resolusi**: Minimal 224x224 pixels
5. **Format**: JPG atau PNG
6. **Balance**: Usahakan jumlah gambar seimbang antar kelas

## Sumber Data

- Foto sendiri dengan smartphone
- Dataset publik (Kaggle, Google Images)
- Augmentasi data (rotation, flip, brightness, dll)

## Lisensi

Pastikan gambar yang digunakan memiliki lisensi yang sesuai untuk penelitian.
"""
    
    with open(os.path.join(base_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)
    
    print(f"\n✓ Created: {base_dir}/README.md")

if __name__ == "__main__":
    create_sample_dataset()

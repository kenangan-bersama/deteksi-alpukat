"""
Script untuk evaluasi model ResNet50
Menghasilkan metrics untuk dokumentasi skripsi
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Konfigurasi
DATA_DIR = "./dataset"
MODEL_PATH = "avocado_resnet50.pth"
BATCH_SIZE = 32
NUM_CLASSES = 3
CLASS_NAMES = ["mentah", "setengah_matang", "matang"]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Transform untuk test data
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
print("Loading test dataset...")
test_dataset = datasets.ImageFolder(
    root=f"{DATA_DIR}/val",
    transform=test_transform
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Test samples: {len(test_dataset)}")
print(f"Classes: {test_dataset.classes}")

# Load model
print("\nLoading trained model...")
model = models.resnet50(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# Evaluation
print("\nEvaluating model...")
all_preds = []
all_labels = []
inference_times = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Measure inference time
        start_time = time.time()
        outputs = model(inputs)
        inference_time = time.time() - start_time
        inference_times.append(inference_time / inputs.size(0))  # Per image
        
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Calculate metrics
print("\n" + "="*60)
print("EVALUATION RESULTS")
print("="*60)

# Classification Report
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

# Accuracy per class
print("\nAccuracy per class:")
for i, class_name in enumerate(CLASS_NAMES):
    class_correct = cm[i, i]
    class_total = cm[i].sum()
    accuracy = 100 * class_correct / class_total if class_total > 0 else 0
    print(f"{class_name}: {accuracy:.2f}% ({class_correct}/{class_total})")

# Overall accuracy
overall_accuracy = 100 * np.trace(cm) / np.sum(cm)
print(f"\nOverall Accuracy: {overall_accuracy:.2f}%")

# Inference time
avg_inference_time = np.mean(inference_times) * 1000  # Convert to ms
print(f"\nAverage Inference Time: {avg_inference_time:.2f} ms per image")

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix - Avocado Ripeness Classification')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix saved as 'confusion_matrix.png'")

# Calculate and plot per-class metrics
from sklearn.metrics import precision_recall_fscore_support

precision, recall, f1, support = precision_recall_fscore_support(
    all_labels, all_preds, average=None
)

# Plot metrics
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(CLASS_NAMES))
width = 0.25

ax.bar(x - width, precision, width, label='Precision', color='skyblue')
ax.bar(x, recall, width, label='Recall', color='lightgreen')
ax.bar(x + width, f1, width, label='F1-Score', color='salmon')

ax.set_xlabel('Class')
ax.set_ylabel('Score')
ax.set_title('Performance Metrics per Class')
ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('metrics_per_class.png', dpi=300, bbox_inches='tight')
print("✓ Metrics plot saved as 'metrics_per_class.png'")

print("\n" + "="*60)
print("Evaluation completed!")
print("="*60)

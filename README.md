# Medical-ViT-vs-CNN: Benchmarking ResNet and Vision Transformers on Chest X-Ray Classification

## 📌 Overview
This repository contains a comparative study benchmarking traditional Convolutional Neural Networks (**ResNet50**) against modern Attention-based architectures (**Vision Transformer ViT-B/16**) for binary medical classification (Normal vs. Pneumonia). 

The core objective is to evaluate how inductive biases in CNNs perform compared to the global context capture of Transformers on a highly sensitive medical imaging dataset.

---

## 🏗️ Technical Highlights
* **Robust Pipeline:** Modularity-first approach using structured PyTorch modules.
* **Domain Optimization:** Clinically-sound data augmentations engineered via `Albumentations`.
* **Explainable AI (XAI):** Interpretability layer featuring native **Grad-CAM** and attention mapping implementations to debug decision-making regions.

---

## 📊 Dataset Structure
This framework is built to directly ingest the **Kaggle Chest X-Ray Images (Pneumonia)** dataset. Download it from Kaggle and place it in your local directory matching the structure below:

```text
data/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── val/
        ├── NORMAL/
        └── PNEUMONIA/
```
*Dataset Source:* [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---

## 📈 Experiments & Results

| Architecture Backbone | Accuracy | F1-Score | Sensitivity (Recall) | Specificity | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 
| **ViT-B/16** | 


### 🔍 Explainability Analysis (XAI)


---

## ⚙️ How to Run

### 1. Installation
Clone the repository and install all required scientific and deep learning dependencies:
```bash
git clone [https://github.com/koudous25/Medical-ViT-vs-CNN](https://github.com/koudous25/Medical-ViT-vs-CNN)
cd Medical-ViT-vs-CNN
pip install -r requirements.txt
```

### 2. Execution & Training Pipelines
Train the networks utilizing native Automated Mixed Precision (AMP) to save GPU memory and accelerate computation:

```bash
# Train the Convolutional Network (ResNet50)
python3 train.py --data_dir ./data/chest_xray --model resnet50 --epochs 10 --batch_size 32 --lr 1e-4

# Train the Vision Transformer (ViT-B/16)
python3 train.py --data_dir ./data/chest_xray --model vit --epochs 10 --batch_size 16 --lr 5e-5
```

### 3. Generate Interpretability Maps (XAI)
Inspect your model's visual reasoning by executing the XAI tool on a validation image:

```bash
python3 interpretability.py --image_path ./data/chest_xray/val/PNEUMONIA/person1946_bacteria_4874.jpeg --model_type resnet50 --checkpoint ./checkpoints/best_resnet50.pth
```

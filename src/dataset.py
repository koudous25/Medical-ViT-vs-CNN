import os
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, List

class ChestXRayDataset(Dataset):
    """
    Custom Dataset for loading chest X-ray images.
    Expects standard Kaggle directory structure (train/test/val -> NORMAL/PNEUMONIA).
    """
    def __init__(self, root_dir: str, transform: A.Compose = None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        
        self.class_to_idx = {"NORMAL": 0, "PNEUMONIA": 1}
        
        # Traverse folders and parse image paths and labels
        for class_name, class_idx in self.class_to_idx.items():
            class_folder = os.path.join(root_dir, class_name)
            if not os.path.exists(class_folder):
                continue
            for img_name in os.listdir(class_folder):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(class_folder, img_name))
                    self.labels.append(class_idx)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        
        # Load via OpenCV (BGR) and convert to RGB for pre-trained models
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, torch.tensor(label, dtype=torch.long)

def get_transforms(img_size: int = 224) -> Tuple[A.Compose, A.Compose]:
    """
    Defines data augmentation pipelines for training and validation sets.
    Uses clinical-safe augmentations (avoiding extreme color distortions).
    """
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.RandomBrightnessContrast(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    val_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    return train_transform, val_transform

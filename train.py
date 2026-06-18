import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from src.dataset import ChestXRayDataset, get_transforms
from src.models import get_model
from src.utils import calculate_metrics

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """Executes a full training epoch utilizing mixed-precision training."""
    model.train()
    running_loss = 0.0
    
    for images, labels in tqdm(dataloader, desc="Training Batches", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        # Native Automatic Mixed Precision execution
        with torch.amp.autocast(device_type=device.type):
            outputs = model(images)
            loss = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * images.size(0)
        
    return running_loss / len(dataloader.dataset)

@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Evaluates the model on validation data and extracts complete metrics."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        with torch.amp.autocast(device_type=device.type):
            outputs = model(images)
            loss = criterion(outputs, labels)
            
        running_loss += loss.item() * images.size(0)
        
        probs = torch.softmax(outputs, dim=1)[:, 1]
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.float().cpu().numpy())
        
    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = calculate_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = epoch_loss
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Benchmarking Framework: CNN vs ViT on Chest X-Rays")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory containing train/val splits")
    parser.add_argument("--model", type=str, choices=["resnet50", "vit"], default="resnet50", help="Architecture backbone")
    parser.add_argument("--epochs", type=int, default=10, help="Number of full training loops")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate initialization")
    args = parser.parse_args()
    
    # Check execution target (CUDA is preferred for benchmarking)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing workflow on target hardware: {device} | Architecture selected: {args.model}")
    
    # 1. Pipeline Instantiation
    train_transform, val_transform = get_transforms()
    train_dataset = ChestXRayDataset(os.path.join(args.data_dir, 'train'), transform=train_transform)
    val_dataset = ChestXRayDataset(os.path.join(args.data_dir, 'val'), transform=val_transform)
    
    use_pin_memory = (device.type == 'cuda')
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=use_pin_memory)
    
    # 2. Network Configurations
    model = get_model(args.model, num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=(device.type == 'cuda'))
    
    # 3. Main Benchmarking Loop
    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        print(f"📌 Epoch [{epoch}/{args.epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        print(f"📊 Val Metrics -> Accuracy: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1_score']:.4f} | Sensitivity: {val_metrics['sensitivity_recall']:.4f} | AUC: {val_metrics['auc']:.4f}\n")
        
        # Save checkpoints based on optimization criteria (F1-Score)
        if val_metrics['f1_score'] > best_f1:
            best_f1 = val_metrics['f1_score']
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/best_{args.model}.pth")
            print(f"💾 Optimized model serialization checkpoint reached! Saved 'best_{args.model}.pth' with F1: {best_f1:.4f}")

if __name__ == "__main__":
    main()

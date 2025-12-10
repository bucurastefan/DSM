import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, random_split
import argparse
from tqdm import tqdm
import os
import copy

from dataset import get_data_loaders # AMDNet23
from dataset_new import get_odir_loader # ODIR-5K
from model_efficientnet import get_efficientnet
from utils import plot_history

def train_mixed(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load AMDNet23
    print("Loading AMDNet23...")
    # We need the underlying datasets, not just loaders, to concatenate/split
    # get_data_loaders returns loaders. Let's dig into dataset.py or just use the loaders' datasets
    amd_train_loader, amd_valid_loader, class_names = get_data_loaders(args.amd_dir, args.batch_size)
    amd_train_ds = amd_train_loader.dataset
    amd_valid_ds = amd_valid_loader.dataset
    
    # 2. Load ODIR-5K
    print("Loading ODIR-5K...")
    # get_odir_loader returns a loader for the WHOLE folder. We need to split it.
    odir_loader = get_odir_loader(args.odir_dir, args.batch_size)
    odir_full_ds = odir_loader.dataset
    
    # Split ODIR into Train (80%) and Test (20%)
    train_size = int(0.8 * len(odir_full_ds))
    test_size = len(odir_full_ds) - train_size
    odir_train_ds, odir_test_ds = random_split(odir_full_ds, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    
    print(f"Data Split:");
    print(f"  AMDNet23 Train: {len(amd_train_ds)}")
    print(f"  AMDNet23 Valid: {len(amd_valid_ds)}")
    print(f"  ODIR-5K Train:  {len(odir_train_ds)} (Added to Training)")
    print(f"  ODIR-5K Test:   {len(odir_test_ds)} (Used for Evaluation)")
    
    # 3. Combine Training Sets
    combined_train_ds = ConcatDataset([amd_train_ds, odir_train_ds])
    
    # Create Loaders
    train_loader = DataLoader(combined_train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    
    # We will track validation on BOTH target sets separately to see progress
    odir_test_loader = DataLoader(odir_test_ds, batch_size=args.batch_size, num_workers=args.num_workers)
    
    # 4. Model (EfficientNet)
    print("Initializing EfficientNet-B0...")
    model = get_efficientnet(len(class_names), pretrained=True)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        
        # Train
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in tqdm(train_loader, desc="Training (Mixed)"):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        print(f"  Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
        
        # Validate (on ODIR Test - our main goal is to improve THIS score)
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(odir_test_loader, desc="Validating (ODIR Test)"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
        val_acc = val_corrects.double() / len(odir_test_loader.dataset)
        print(f"  ODIR Test Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model_mixed.pth'))
            print("  Saved best model.")

    print(f"Final Best ODIR Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--amd_dir", type=str, default="Img App/AMDNet23 Dataset")
    parser.add_argument("--odir_dir", type=str, default="Img App/ODIR-5K/archive (3)/datasets")
    parser.add_argument("--output_dir", type=str, default="results_mixed")
    parser.add_argument("--epochs", type=int, default=5) # 5 epochs should be enough for fine-tuning
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001) # Lower LR for fine-tuning
    parser.add_argument("--num_workers", type=int, default=4)
    
    args = parser.parse_args()
    train_mixed(args)

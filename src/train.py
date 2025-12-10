import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
from tqdm import tqdm
from dataset import get_data_loaders
from model import get_model
from model_efficientnet import get_efficientnet
from utils import plot_history

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Data Loaders
    train_loader, valid_loader, class_names = get_data_loaders(args.data_dir, args.batch_size, args.num_workers)
    print(f"Classes: {class_names}")

    # Model
    # Model
    if args.model == 'efficientnet':
        print("Initializing EfficientNet-B0...")
        model = get_efficientnet(len(class_names), pretrained=True)
        model_save_name = 'best_model_efficientnet.pth'
    else:
        print("Initializing ResNet18...")
        model = get_model(len(class_names), pretrained=True)
        model_save_name = 'best_model.pth'
        
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training Loop
    best_acc = 0.0
    train_losses, valid_losses = [], []
    train_accs, valid_accs = [], []

    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        
        # Training Phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in tqdm(train_loader, desc="Training"):
            inputs = inputs.to(device)
            labels = labels.to(device)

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
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())
        
        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # Validation Phase
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(valid_loader, desc="Validation"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(valid_loader.dataset)
        epoch_acc = running_corrects.double() / len(valid_loader.dataset)
        valid_losses.append(epoch_loss)
        valid_accs.append(epoch_acc.item())
        
        print(f"Valid Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # Save Best Model
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, model_save_name))
            print("Saved best model.")

    print(f"Best Validation Accuracy: {best_acc:.4f}")
    
    # Plot History
    plot_history(train_losses, valid_losses, train_accs, valid_accs, args.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Baseline Model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    parser.add_argument("--model", type=str, default='resnet', choices=['resnet', 'efficientnet'], help="Model architecture")
    
    args = parser.parse_args()
    train(args)

import torch
import torch.nn as nn
import os
import argparse
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import cv2

from dataset import get_data_loaders
from dataset_new import get_odir_loader
from model import get_model
from model_efficientnet import get_efficientnet
from gradcam import GradCAM, overlay_heatmap

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Loaders
    if args.test_odir:
        print("Loading ODIR-5K Dataset...")
        valid_loader = get_odir_loader(args.data_dir, args.batch_size, args.num_workers)
        class_names = ['amd', 'cataract', 'diabetes', 'normal'] # Standard mapping for ODIR loader
        dataset_name = "ODIR-5K"
    else:
        print("Loading Valid Dataset...")
        _, valid_loader, class_names = get_data_loaders(args.data_dir, args.batch_size, args.num_workers)
        dataset_name = "AMDNet23"
    
    # Model
    if args.model == 'efficientnet':
        print("Loading EfficientNet...")
        model = get_efficientnet(len(class_names), pretrained=False)
    else:
        print("Loading ResNet...")
        model = get_model(len(class_names), pretrained=False)
        
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(valid_loader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    print("\nClassification Report:")
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Save Report
    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.DataFrame(report).transpose()
    df.to_csv(os.path.join(args.output_dir, f'classification_report_{dataset_name}.csv'))

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {dataset_name}')
    plt.savefig(os.path.join(args.output_dir, f'confusion_matrix_{dataset_name}.png'))
    plt.close()
    
    # Grad-CAM Visualization (Only for standard validation pass or if requested)
    if args.visualize_cam:
        print("Generating Grad-CAM visualization...")
        generate_gradcam(model, valid_loader, class_names, device, args.output_dir)

def generate_gradcam(model, dataloader, class_names, device, output_dir):
    # Determine target layer
    if isinstance(model, torch.nn.DataParallel):
        raw_model = model.module
    else:
        raw_model = model

    # Detect model type to pick layer
    target_layer = None
    if hasattr(raw_model, 'features'): # EfficientNet
        target_layer = raw_model.features[-1] 
    elif hasattr(raw_model, 'layer4'): # ResNet
        target_layer = raw_model.layer4[-1].conv2
        
    if target_layer is None:
        print("Could not find target layer for Grad-CAM. Skipping.")
        return

    grad_cam = GradCAM(model=raw_model, target_layer=target_layer)
    
    # Select unique classes
    samples_found = {}
    
    # Require grad for GradCAM
    model.eval() 
    for param in model.parameters():
        param.requires_grad = True
    
    # Iterate through loader to find one example of each class
    for images, labels in dataloader:
        images = images.to(device)
        for i in range(len(labels)):
            lbl = labels[i].item()
            if lbl not in samples_found:
                samples_found[lbl] = images[i:i+1] # Store the tensor
            if len(samples_found) == 4:
                break
        if len(samples_found) == 4:
            break
            
    # Plot
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    
    inv_normalize = lambda x: x * np.array([0.229, 0.224, 0.225])[:, None, None] + np.array([0.485, 0.456, 0.406])[:, None, None]
    
    sorted_cls = sorted(samples_found.keys())
    
    for row in range(4):
        if row < len(sorted_cls):
            cls_idx = sorted_cls[row]
            input_tensor = samples_found[cls_idx]
            
            orig_img = input_tensor.cpu().detach().numpy()[0]
            orig_img = inv_normalize(orig_img)
            orig_img = np.transpose(orig_img, (1, 2, 0))
            orig_img = np.clip(orig_img, 0, 1)
            
            cam = grad_cam(input_tensor, class_idx=cls_idx)
            overlay = overlay_heatmap(orig_img, cam)
            
            cls_name = class_names[cls_idx]
            
            axes[row, 0].imshow(orig_img)
            axes[row, 0].set_title(f"Original: {cls_name}")
            axes[row, 0].axis('off')
            
            axes[row, 1].imshow(cam, cmap='jet')
            axes[row, 1].set_title(f"Heatmap")
            axes[row, 1].axis('off')
            
            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title(f"Overlay")
            axes[row, 2].axis('off')
        else:
            # Hide empty axes completely
            axes[row, 0].axis('off')
            axes[row, 1].axis('off')
            axes[row, 2].axis('off')
            axes[row, 0].set_visible(False)
            axes[row, 1].set_visible(False)
            axes[row, 2].set_visible(False)
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gradcam_visualization.png'))
    print(f"Grad-CAM saved to {output_dir}/gradcam_visualization.png")
    
    # Cleanup
    for param in model.parameters():
        param.requires_grad = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    parser.add_argument("--model", type=str, default='resnet', choices=['resnet', 'efficientnet'], help="Model architecture")
    parser.add_argument("--test_odir", action='store_true', help="Use ODIR-5K dataset instead of standard validation")
    parser.add_argument("--visualize_cam", action='store_true', help="Generate Grad-CAM")
    
    args = parser.parse_args()
    evaluate(args)

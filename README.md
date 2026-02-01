# Medical Image Disease Detection: Deep Learning for Retinal Diagnosis

## Overview
This project implements an advanced deep learning system for the automated detection of multiple retinal diseases, including **Age-related Macular Degeneration (AMD)**, **Cataracts**, and **Diabetic Retinopathy**. 

The system evolves from a standard baseline to a robust, clinical-grade solution by addressing key challenges in medical imaging: **Efficiency**, **Explainability**, and **Domain Robustness**.

## Key Features

### 1. EfficientNet Architecture
We utilize **EfficientNet-B0** to achieve state-of-the-art accuracy with significantly fewer parameters than traditional ResNet models (5.3M vs 11M). This ensures the model is lightweight enough for potential deployment on edge devices or mobile applications.

### 2. Domain Adaptation & Robustness (Sim-to-Real)
A critical contribution of this project is solving the "Domain Shift" problem. 
- **Challenge**: Models trained on standard datasets (AMDNet23) often fail on images from different clinics (ODIR-5K) due to lighting and camera variations (Warm vs. Cold color profiles).
- **Solution**: We implemented a Mixed-Domain Training strategy that boosts performance on external datasets from **18.9% to 85.0%**, ensuring the model relies on structural pathology rather than color statistics.

### 3. Explainable AI (Grad-CAM)
To build trust with clinicians, the system includes **Grad-CAM (Gradient-weighted Class Activation Mapping)**. This visualizes the regions of the retina the model focuses on (e.g., optical disc, lesions) to make its prediction, transforming the "black box" into an interpretable diagnostic tool.

## Results

| Model | Parameters | Internal Accuracy (AMDNet23) | External Robustness (ODIR-5K) |
|-------|------------|----------------------------|-------------------------------|
| Baseline (ResNet18) | 11M | 96.0% | 18.9% |
| **Our Solution (EfficientNet)** | **5.3M** | **96.0%** | **85.0%** |

## Technology Stack
- **Deep Learning**: PyTorch, Torchvision
- **Architectures**: EfficientNet-B0, ResNet18
- **Visualization**: Matplotlib, Grad-CAM, Seaborn
- **Data Processing**: NumPy, Pandas

## Project Structure
- `src/`: Source code for model training, evaluation, and utilities.
- `M1 State-of-the-Art Review.pdf`: Initial research and literature review.
- `M2 Report Dataset Collection and Baseline Results.pdf`: Documentation of dataset preparation and baseline experiments.
- `M3 Report Enhanced Architecture and Domain Robustness.pdf`: Final report detailing the domain adaptation strategy and advanced architecture.

## Author
**Bucura Stefan-Alexandru**
University POLITEHNICA of Bucharest
Faculty of Automatic Control and Computers

import torch
import torch.nn.functional as F
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        """
        Args:
            model (nn.Module): The model to visualize.
            target_layer (nn.Module): The layer to capture gradients from.
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hook for gradients
        self.target_layer.register_backward_hook(self.save_gradient)
        # Hook for activations
        self.target_layer.register_forward_hook(self.save_activation)
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def __call__(self, x, class_idx=None):
        """
        Args:
            x (tensor): Input image tensor (1, C, H, W).
            class_idx (int, optional): The class index to visualize. 
                                       If None, uses the highest probability class.
        """
        # Forward pass
        # model.eval() should be set outside if needed, but we need grad so...
        # GradCAM requires gradients, so we usually run in standard mode (no torch.no_grad)
        
        output = self.model(x)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # Zero grads
        self.model.zero_grad()
        
        # Backward pass for the specific class
        score = output[0, class_idx]
        score.backward()
        
        # Get gradients and activations (captured by hooks)
        gradients = self.gradients
        activations = self.activations
        
        # 1. Global Average Pooling of gradients
        # gradients shape: [1, k, u, v]
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # 2. Weighted sum of activations
        # activations shape: [1, k, u, v]
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        
        # 3. ReLU activation
        cam = F.relu(cam)
        
        # 4. Normalize to 0-1
        cam = cam - torch.min(cam)
        cam = cam / (torch.max(cam) + 1e-8)
        
        # Resize to input image size
        cam = cam.detach().cpu().numpy()[0, 0, :, :]
        # Resize to 224x224 (std input size)
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        
        return cam

def overlay_heatmap(img_np, cam, alpha=0.4):
    """
    Overlays the CAM heatmap on the original image.
    Args:
        img_np: Original image numpy array (H, W, 3) in range [0, 1] or [0, 255].
        cam: Heatmap numpy array (H, W) in range [0, 1].
        alpha: Transparency factor.
    """
    # Create heatmap colormap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Ensure img_np is uint8 0-255
    if img_np.max() <= 1.0:
        img_np = np.uint8(255 * img_np)
        
    # Superimpose
    superimposed_img = heatmap * alpha + img_np * (1 - alpha)
    superimposed_img = np.uint8(superimposed_img)
    
    return superimposed_img

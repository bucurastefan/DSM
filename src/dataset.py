import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    """
    Creates DataLoaders for train and validation sets.
    
    Args:
        data_dir (str): Path to the dataset directory containing 'train' and 'valid' folders.
        batch_size (int): Batch size for training and validation.
        num_workers (int): Number of workers for data loading.
        
    Returns:
        train_loader, valid_loader, class_names
    """
    
    # Define transforms
    # ResNet expects 224x224 images
    # Normalization values are standard for ImageNet pretrained models
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'valid': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),
                                              data_transforms[x])
                      for x in ['train', 'valid']}

    dataloaders = {x: DataLoader(image_datasets[x], batch_size=batch_size,
                                 shuffle=True if x == 'train' else False,
                                 num_workers=num_workers)
                   for x in ['train', 'valid']}

    class_names = image_datasets['train'].classes
    
    return dataloaders['train'], dataloaders['valid'], class_names

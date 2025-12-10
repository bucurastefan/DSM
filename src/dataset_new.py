import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_odir_loader(data_dir, batch_size=32, num_workers=4):
    """
    Creates a DataLoader for the ODIR-5K dataset (treated as a Test Set).
    """
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 1. Load ALL folders
    full_dataset = datasets.ImageFolder(data_dir, transform=transform)
    
    # 2. Define our target mapping
    # We want: amd->0, cataract->1, diabetes->2, normal->3
    # ODIR folders: ageDegeneration, cataract, diabetes, normal, ...
    
    target_class_map = {
        'ageDegeneration': 0, 
        'cataract': 1,        
        'diabetes': 2,        
        'normal': 3           
    }
    
    # 3. Filter samples
    filtered_samples = []
    
    # full_dataset.class_to_idx maps 'ageDegeneration' -> some_int
    # We need to translate that 'some_int' to OUR int (0)
    
    # Invert the auto-generated mapping
    idx_to_class = {v: k for k, v in full_dataset.class_to_idx.items()}
    
    for path, original_idx in full_dataset.samples:
        class_name = idx_to_class[original_idx]
        if class_name in target_class_map:
            new_label = target_class_map[class_name]
            filtered_samples.append((path, new_label))
            
    if len(filtered_samples) == 0:
        raise ValueError(f"No samples found for target classes in {data_dir}. Found classes: {full_dataset.classes}")
        
    # 4. Overwrite dataset properties
    full_dataset.samples = filtered_samples
    full_dataset.targets = [s[1] for s in filtered_samples]
    full_dataset.classes = ['amd', 'cataract', 'diabetes', 'normal']
    full_dataset.class_to_idx = {'amd': 0, 'cataract': 1, 'diabetes': 2, 'normal': 3}
    
    # Debug print
    print(f"ODIR-5K Loaded: {len(filtered_samples)} images.")
    
    dataloader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return dataloader

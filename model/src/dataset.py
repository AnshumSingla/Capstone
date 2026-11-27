import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from sklearn.model_selection import train_test_split


class FootThermographyDataset(Dataset):
    """
    Expects folder structure under root:
        root/
        ├── train/
        │   ├── Control Group/
        │   └── DM Group/
        └── val/
            ├── Control Group/
            └── DM Group/

    It consolidates all images and performs a stratified train/val/test split.
    """

    def __init__(self, root, split='train', transform=None,
                 val_ratio=0.15, test_ratio=0.15, seed=42):
        assert split in ('train', 'val', 'test'), f"Invalid split: {split}"
        self.transform = transform

        self.class_to_idx = {
            'Control Group': 0,  # Non-diabetic
            'DM Group': 1        # Diabetic Mellitus
        }
        
        # Collect all (path, label) pairs across train and val folders
        all_paths = []
        all_labels = []
        
        for folder_name in ['train', 'val']:
            folder_path = os.path.join(root, folder_name)
            if not os.path.exists(folder_path):
                continue
                
            for cls_name, cls_idx in self.class_to_idx.items():
                cls_dir = os.path.join(folder_path, cls_name)
                if not os.path.exists(cls_dir):
                    continue
                    
                for fname in os.listdir(cls_dir):
                    fpath = os.path.join(cls_dir, fname)
                    if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        all_paths.append(fpath)
                        all_labels.append(cls_idx)

        print(f"[Dataset] Total images found under '{root}': {len(all_paths)}")
        for cls_name, cls_idx in self.class_to_idx.items():
            count = sum(1 for l in all_labels if l == cls_idx)
            print(f"  {cls_name} (label={cls_idx}): {count} images")

        if len(all_paths) == 0:
            raise ValueError(f"No images found in {root}. Check the path.")

        # Stratified split: first separate test, then split remaining into train/val
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            all_paths, all_labels,
            test_size=test_ratio,
            stratify=all_labels,
            random_state=seed
        )

        val_adjusted = val_ratio / (1 - test_ratio)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_adjusted,
            stratify=train_val_labels,
            random_state=seed
        )

        split_map = {
            'train': (train_paths, train_labels),
            'val':   (val_paths, val_labels),
            'test':  (test_paths, test_labels),
        }

        self.paths, self.labels = split_map[split]
        print(f"[Dataset] {split} split size: {len(self.paths)} images")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

    def get_pos_weight(self):
        """Compute pos_weight for BCEWithLogitsLoss to handle class imbalance."""
        n_pos = sum(self.labels)
        n_neg = len(self.labels) - n_pos
        if n_pos == 0:
            return torch.tensor([1.0])
        return torch.tensor([n_neg / n_pos])

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json
from datetime import datetime

# Add parent dir to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import FootThermographyDataset
from src.model import FootClassifier


def get_transforms(split):
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += len(labels)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += len(labels)

        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    # Compute AUC
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    return total_loss / total, correct / total, auc


def main():
    parser = argparse.ArgumentParser(description="Train foot thermography classifier")
    parser.add_argument('--data', type=str, required=True, help="Path to dataset root folder")
    parser.add_argument('--output', type=str, default='checkpoints', help="Output dir for checkpoints")
    parser.add_argument('--batch', type=int, default=32, help="Batch size")
    parser.add_argument('--phase_a_epochs', type=int, default=10, help="Phase A epochs (head only)")
    parser.add_argument('--phase_b_epochs', type=int, default=20, help="Phase B epochs (fine-tune)")
    parser.add_argument('--phase_a_lr', type=float, default=1e-3, help="Phase A learning rate")
    parser.add_argument('--phase_b_lr', type=float, default=1e-5, help="Phase B learning rate")
    parser.add_argument('--workers', type=int, default=4, help="DataLoader workers")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  FLIR Foot Thermography Classifier - Training")
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"  Dataset: {args.data}")
    print(f"{'='*60}\n")

    # Datasets
    train_ds = FootThermographyDataset(args.data, split='train', transform=get_transforms('train'))
    val_ds   = FootThermographyDataset(args.data, split='val',   transform=get_transforms('val'))
    test_ds  = FootThermographyDataset(args.data, split='test',  transform=get_transforms('val'))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    # Model
    model = FootClassifier(freeze_backbone=True).to(device)

    # Loss with class imbalance handling
    pos_weight = train_ds.get_pos_weight().to(device)
    print(f"[Loss] pos_weight = {pos_weight.item():.3f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # TensorBoard
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=os.path.join('runs', run_name))

    best_auc = 0.0
    best_path = os.path.join(args.output, 'best.pth')
    history = []

    # ========== PHASE A: Head only ==========
    print(f"\n{'='*60}")
    print(f"  PHASE A - Head Only Training ({args.phase_a_epochs} epochs, lr={args.phase_a_lr})")
    print(f"{'='*60}\n")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.phase_a_lr
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    for epoch in range(1, args.phase_a_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc = validate(model, val_loader, criterion, device)
        scheduler.step(val_auc)

        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:02d}/{args.phase_a_epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  val_auc={val_auc:.3f}  lr={lr:.1e}")

        writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
        writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
        writer.add_scalar('AUC/val', val_auc, epoch)
        writer.add_scalar('LR', lr, epoch)

        history.append({
            'phase': 'A', 'epoch': epoch,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'val_auc': val_auc
        })

        if val_auc > best_auc:
            best_auc = val_auc
            model.save(best_path)
            print(f"  >> New best AUC: {best_auc:.4f} - saved!")

    # ========== PHASE B: Fine-tune ==========
    print(f"\n{'='*60}")
    print(f"  PHASE B - Fine-Tune Last 2 Blocks ({args.phase_b_epochs} epochs, lr={args.phase_b_lr})")
    print(f"{'='*60}\n")

    model.unfreeze_last_n_blocks(n=2)

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.phase_b_lr, momentum=0.9, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    offset = args.phase_a_epochs
    for epoch in range(1, args.phase_b_epochs + 1):
        global_epoch = offset + epoch
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc = validate(model, val_loader, criterion, device)
        scheduler.step(val_auc)

        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch:02d}/{args.phase_b_epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  val_auc={val_auc:.3f}  lr={lr:.1e}")

        writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, global_epoch)
        writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, global_epoch)
        writer.add_scalar('AUC/val', val_auc, global_epoch)
        writer.add_scalar('LR', lr, global_epoch)

        history.append({
            'phase': 'B', 'epoch': global_epoch,
            'train_loss': train_loss, 'train_acc': train_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'val_auc': val_auc
        })

        if val_auc > best_auc:
            best_auc = val_auc
            model.save(best_path)
            print(f"  >> New best AUC: {best_auc:.4f} - saved!")

    # Save final model + history
    model.save(os.path.join(args.output, 'final.pth'))
    with open(os.path.join(args.output, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    writer.close()

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Val AUC: {best_auc:.4f}")
    print(f"  Best checkpoint: {best_path}")
    print(f"  TensorBoard: tensorboard --logdir runs/")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

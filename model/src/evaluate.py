import os
import sys
import argparse
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    confusion_matrix, classification_report,
    roc_curve
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import FootThermographyDataset
from src.model import FootClassifier


def main():
    parser = argparse.ArgumentParser(description="Evaluate foot thermography classifier")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument('--data', type=str, required=True, help="Path to dataset root folder")
    parser.add_argument('--output', type=str, default='checkpoints', help="Output dir for reports")
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model = FootClassifier.load(args.checkpoint, freeze_backbone=False).to(device)
    model.eval()

    # Load test set
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_ds = FootThermographyDataset(args.data, split='test', transform=test_transform)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    print(f"\n{'='*60}")
    print(f"  Evaluating on TEST set ({len(test_ds)} images)")
    print(f"  Model: {args.checkpoint}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # Inference
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().tolist()
            all_probs.extend(probs)
            all_labels.extend(labels.tolist())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels).astype(int)
    all_preds = (all_probs >= args.threshold).astype(int)

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    cm = confusion_matrix(all_labels, all_preds)

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    report = classification_report(all_labels, all_preds, target_names=['Non-diabetic', 'Diabetic'])

    print(f"  Accuracy:    {acc:.4f}")
    print(f"  AUC-ROC:     {auc:.4f}")
    print(f"  F1 Score:    {f1:.4f}")
    print(f"  Sensitivity: {sensitivity:.4f}  (recall for diabetic)")
    print(f"  Specificity: {specificity:.4f}  (recall for non-diabetic)")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"\n{report}")

    # Save JSON report
    results = {
        'accuracy': acc, 'auc_roc': auc, 'f1_score': f1,
        'sensitivity': sensitivity, 'specificity': specificity,
        'confusion_matrix': {'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)},
        'threshold': args.threshold,
        'test_size': len(test_ds),
        'checkpoint': args.checkpoint,
    }
    report_path = os.path.join(args.output, 'eval_report.json')
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Report saved to {report_path}")

    # Confusion matrix plot
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Non-diabetic', 'Diabetic'],
                yticklabels=['Non-diabetic', 'Diabetic'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (AUC={auc:.3f})')
    plt.tight_layout()
    cm_path = os.path.join(args.output, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    print(f"  Confusion matrix plot saved to {cm_path}")

    # ROC curve
    if len(np.unique(all_labels)) > 1:
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc:.3f}')
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve — Foot Thermography Classifier')
        plt.legend(loc='lower right')
        plt.tight_layout()
        roc_path = os.path.join(args.output, 'roc_curve.png')
        plt.savefig(roc_path, dpi=150)
        print(f"  ROC curve saved to {roc_path}")

    print(f"\n{'='*60}")
    print(f"  Evaluation Complete!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

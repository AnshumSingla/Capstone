# Walkthrough — DS-001 Foot Thermography Classifier Training Results

We have successfully trained the binary CNN classifier on the **Thermography Images of Diabetic Foot** (DS-001) dataset. The model achieved high performance metrics on the held-out test split, establishing a robust pre-trained baseline.

---

## 1. Summary of Changes & Files Created

Under the `model/` directory:
- **`src/dataset.py`**: A PyTorch `Dataset` loader that dynamically consolidates `train/` and `val/` subfolders for `Control Group` and `DM Group`, then performs a stratified 70/15/15 train/val/test split.
- **`src/model.py`**: A `FootClassifier` model wrapper wrapping ImageNet-pretrained `MobileNetV3-Small` with custom classifier head and unfreezing capabilities.
- **`src/train.py`**: A two-stage training loop:
  - **Phase A (Epochs 1-10)**: Training the classifier head with backbone frozen, learning rate $1\times 10^{-3}$ and Adam.
  - **Phase B (Epochs 11-30)**: Fine-tuning the last two feature blocks with SGD, learning rate $1\times 10^{-5}$.
- **`src/evaluate.py`**: An evaluation script returning classification reports, confusion matrix heatmaps, and ROC curves on the test set.
- **`checkpoints/best.pth`**: Saved PyTorch weights achieving the highest validation AUC-ROC.
- **`checkpoints/eval_report.json`**: JSON export of the final test metrics.

---

## 2. Model Performance on Held-Out Test Set (N=280)

After training was complete, we evaluated the best model checkpoint (`checkpoints/best.pth`) on the test split.

### Key Metrics

| Metric | Score | Clinical Interpretation |
|---|---|---|
| **Accuracy** | **90.00%** | 252 out of 280 test images classified correctly |
| **AUC-ROC** | **97.18%** | Exceptionally high ability to distinguish diabetic vs. control cases |
| **F1 Score** | **90.54%** | Strong balance between Precision and Recall |
| **Sensitivity (Diabetic Recall)** | **91.78%** | **Only 12 false negatives** (diabetics missed) out of 146 |
| **Specificity (Control Recall)** | **88.06%** | Correctly filters out 118 out of 134 healthy controls |

### Confusion Matrix

```
                 Predicted Non-diabetic   Predicted Diabetic
Actual Control            118 (TN)             16 (FP)
Actual Diabetic            12 (FN)            134 (TP)
```

- **True Negatives (TN)**: 118 controls correctly identified.
- **False Positives (FP)**: 16 controls flagged as diabetic.
- **False Negatives (FN)**: 12 diabetics missed (this is the key metric we minimized via positive weight loss adjustment).
- **True Positives (TP)**: 134 diabetics correctly identified.

---

## 3. Visual Artifacts Saved

The evaluation script saved the following visual diagnostics under `d:\VS\Capstone\model\checkpoints\`:
1. `confusion_matrix.png`: Heatmap visual of correct vs. incorrect predictions.
2. `roc_curve.png`: Receiver Operating Characteristic curve demonstrating threshold performance.

---

## 4. Next Steps: Leveraging Pre-trained Weights

These trained weights can be directly loaded into the **Feet branch** of your future multi-modal T2D system (as outlined in `architecture.md` §5). 

When you have collected ~50+ patients with glucose data, load these weights to warm-start the model:

```python
# Instantiate the visual feature extractor
model = mobilenet_v3_small()

# Load the saved state dict from your DS-001 checkpoint
checkpoint = torch.load('checkpoints/best.pth')

# Load the feature extractor weights (ignoring the classifier head)
model.features.load_state_dict(checkpoint['backbone_state_dict'])

# -> The model starts with high-quality thermal foot feature detectors!
```

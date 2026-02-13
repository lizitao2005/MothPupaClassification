# Deep learning-based image classification of pupae from 11 Lepidoptera pest species



---

## Overview

The morphological identification of lepidopteran pest pupae has long been a difficult task. To explore automated solutions, this study established a standardized, multi-angle image dataset of pupae from 11 economically important lepidopteran pests. We then systematically evaluated six deep learning models, including both convolutional neural networks and Transformer architectures. The results show that all models successfully learned to distinguish the vast majority of species, with ConvNeXt-B achieving the highest F1-score (98.21%) and ViT-Small attaining the highest accuracy (98.31%). This confirms that pupal morphology provides sufficient discriminative visual information to support highly accurate automated identification. However, all models exhibited consistent, minor confusion among *Helicoverpa armigera*, *Mythimna separata* and *Spodoptera exigua*. Analysis revealed these errors originated from specific viewing angles of a limited number of specimens, underscoring the value of the multi-angle imaging protocol used in this study. This study transforms pupal identification from a traditional taxonomic difficulty into a solvable computer vision task, providing a dataset, methodological benchmarks, and a feasibility validation for developing image-based tools for pupal-stage pest surveillance. 

---

## Project Structure

```
Results/
├── train.py    # Model training script
├── Grad-CAM/
│   └── grad_cam.py          # Grad-CAM visualization script
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Requirements

### Python Dependencies

```bash
pip install -r requirements.txt
```

**Core dependencies**:
- `torch`, `torchvision` - Deep learning framework
- `timm` - vit, swin, and other Transformer models (for Grad-CAM and training)
- `opencv-python` - Grad-CAM heatmap generation
- `matplotlib`, `seaborn` - Visualization
- `scikit-learn` - Evaluation metrics
- `Pillow`, `numpy`, `pandas`, `tqdm`

> **Note**: If using the `vit_small` model, the training script requires `safetensors` to load pretrained weights.

---

## Dataset Format

Organize your dataset in ImageFolder structure:

```
data_dir/
├── train/
│   ├── class_1/
│   │   ├── img1.jpg
│   │   └── ...
│   └── class_2/
│       └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

---

## Usage

### 1. Model Training

```bash
python train.py \
    --data_dir /path/to/your/dataset \
    --model_type resnet \
    --batch_size 128 \
    --num_epochs 30 \
    --lr 0.00005 \
    --output_dir outputs_lr0001/ \
    --save_interval 5
```

#### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | required | Root directory of the dataset |
| `--model_type` | `resnet` | Model architecture |
| `--batch_size` | 128 | Batch size |
| `--num_epochs` | 30 | Number of training epochs |
| `--lr` | 0.00005 | Learning rate |
| `--output_dir` | `outputs_lr0001/` | Output directory |
| `--freeze_backbone` | - | Freeze backbone and train only the classification head |
| `--unfreeze_layers` | 0 | Number of ViT encoder layers to unfreeze (used with freeze_backbone) |

#### Supported Models

`efficientnet` | `resnet` | `swin_tiny` | `mobilenet` | `inception` | `vit` | `convnext` | `vit_small`

---

### 2. Grad-CAM Visualization

After training, generate Grad-CAM heatmaps:

```bash
python Grad-CAM/grad_cam.py \
    --model_type resnet50 \
    --model_path outputs_lr0001/resnet_xxx/best_model.pth \
    --class_names_file outputs_lr0001/resnet_xxx/classes.json \
    --test_dir /path/to/dataset/test \
    --output_dir gradcam_results \
    --num_images_per_class 10
```

#### Key Arguments

| Argument | Description |
|----------|-------------|
| `--model_type` | Model architecture (must match training) |
| `--model_path` | Path to trained model weights |
| `--class_names_file` | JSON file containing class names |
| `--test_dir` | Test set directory (organized by class subfolders) |
| `--num_images_per_class` | Number of images per class to process; -1 for all |

#### Supported Models

`resnet50` | `efficientnet_b0` | `mobilenet_v2` | `vit_small` | `swin_tiny` | `convnext`

> **Model type mapping**: Training `--model_type resnet` corresponds to Grad-CAM `resnet50`; `vit` corresponds to `vit_small` (when using timm's vit_small).

---

## Training Outputs

The training script generates the following in `output_dir`:

- `best_model.pth` - Best model (highest validation accuracy)
- `training_history.png` - Loss and accuracy curves
- `confusion_matrix.png` - Confusion matrix visualization
- `classification_report.json` - Classification metrics
- `test_results.json` - Full test results
- `classes.json` - Class names (for Grad-CAM)
- `training_config.json` - Training configuration

---

## Evaluation Metrics

- Accuracy
- Macro average: Precision, Recall, F1-Score
- Per-class Precision, Recall, F1-Score
- Confusion matrix (raw counts and normalized)


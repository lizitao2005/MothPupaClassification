import os
import json
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support, accuracy_score
import seaborn as sns
import timm


from matplotlib.backends.backend_pdf import PdfPages

# set seed to make results reproducible
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# define command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description='--FruitFyl---')
    parser.add_argument('--data_dir', type=str, default='', help='Dataset root directory')
    parser.add_argument('--model_type', type=str, default='resnet', 
                        choices=['efficientnet', 'resnet', 'swin_tiny','mobilenet','inception','vit','convnext','vit_small'], help='Model type')  
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=60, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', 
                        help='Training device')
    parser.add_argument('--output_dir', type=str, default='outputs_lr0001/', help='Output directory')
    parser.add_argument('--save_interval', type=int, default=5, 
                        help='Epoch interval to save model checkpoints (default: 5)')
    parser.add_argument('--freeze_backbone', action='store_true', 
                        help='Freeze backbone and only train classification head (especially for ViT with few classes)')
    parser.add_argument('--unfreeze_layers', type=int, default=0,
                        help='Number of ViT encoder layers to unfreeze for fine-tuning (default: 0, only train head)')
    return parser.parse_args()

# data augmentation
def get_data_loaders(data_dir, batch_size, model_type='resnet'):

    if model_type == 'inception':
        input_size = 299
    else:
        input_size = 224

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_test_transform)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=val_test_transform)
    

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    

    class_names = train_dataset.classes
    num_classes = len(class_names)
    
    return train_loader, val_loader, test_loader, class_names, num_classes

# get pretrained model and modify the last classification layer
def get_model(model_type, num_classes, device, freeze_backbone=False,unfreeze_layers=0):
    if model_type == 'efficientnet':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
    
    elif model_type == 'resnet':
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.fc.parameters():
                param.requires_grad = True
        
    elif model_type == 'swin_tiny':

        model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        model.head = nn.Linear(model.head.in_features, num_classes)
        

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.head.parameters():
                param.requires_grad = True
        
    elif model_type == 'mobilenet':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        
    elif model_type == 'inception':
        model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.fc.parameters():
                param.requires_grad = True
            for param in model.AuxLogits.parameters():
                param.requires_grad = True
        
    elif model_type == 'vit':
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        if freeze_backbone:
            total_layers = len(model.encoder.layers)
            print(f"ViT has {total_layers} encoder layers")
            
            if unfreeze_layers == 0:
                print("Freezing entire ViT backbone, only training classification head...")
                for param in model.encoder.parameters():
                    param.requires_grad = False
                for param in model.conv_proj.parameters():
                    param.requires_grad = False
            else:
                print(f"Freezing ViT backbone except last {unfreeze_layers} layers...")

                for param in model.encoder.parameters():
                    param.requires_grad = False

                for i in range(total_layers - unfreeze_layers, total_layers):
                    for param in model.encoder.layers[i].parameters():
                        param.requires_grad = True

                for param in model.heads.parameters():
                    param.requires_grad = True
                

    elif model_type == 'vit_small':
        model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)

        weight_path = "/public/home/2023002/zitaoli/resnet/resnet50/Model_Vit_Small/model.safetensors"  # vit_small path as needed
        
        from safetensors import safe_open
        state_dict = {}
        with safe_open(weight_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
        
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if not k.startswith('head.'):
                filtered_state_dict[k] = v
            else:
                print(f"Skipping classification head weights: {k} (shape: {v.shape})")

        missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
        print("Backbone pretrained weights loaded successfully.")
        print(f"   Classification head will remain randomly initialized to accommodate {num_classes} classes.")
        if missing_keys:
            print(f"   Note: Missing keys (can be ignored): {missing_keys}")
        if unexpected_keys:
            print(f"   Note: Unexpected keys detected (can be ignored): {unexpected_keys}")
        
        # Freezing logic
        if freeze_backbone:
            total_layers = len(model.blocks)
            print(f"ViT Small has {total_layers} encoder layers")
            
            if unfreeze_layers == 0:
                print("Freezing entire ViT Small backbone, only training classification head...")
                for param in model.patch_embed.parameters():
                    param.requires_grad = False
                for param in model.blocks.parameters():
                    param.requires_grad = False
                for param in model.norm.parameters():
                    param.requires_grad = False
            else:
                print(f"Freezing ViT Small backbone except last {unfreeze_layers} layers...")
                

                for param in model.blocks.parameters():
                    param.requires_grad = False
                

                for i in range(total_layers - unfreeze_layers, total_layers):
                    for param in model.blocks[i].parameters():
                        param.requires_grad = True

                for param in model.head.parameters():
                    param.requires_grad = True
                for param in model.norm.parameters():
                    param.requires_grad = True
        
    elif model_type == 'convnext':
        model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
       
    return model.to(device)

# train function
def train_model(model, dataloaders, criterion, optimizer, scheduler, device, num_epochs, save_dir, save_interval=5, model_type='resnet', freeze_backbone=False):
    since = time.time()
    val_acc_history = []
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_model_path = os.path.join(save_dir, 'best_model.pth')
    
    # create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # record training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.2f}%)")
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # each epoch has train and val phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # set model to train mode
            else:
                model.eval()   # set model to eval mode
                
            running_loss = 0.0
            running_corrects = 0
            
            # iterate over data
            for inputs, labels in tqdm(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # zero gradients
                optimizer.zero_grad()
                
                # forward pass
                with torch.set_grad_enabled(phase == 'train'):
                    if model_type == 'inception' and phase == 'train':

                        outputs, aux_outputs = model(inputs)
                        loss1 = criterion(outputs, labels)
                        loss2 = criterion(aux_outputs, labels)
                        loss = loss1 + 0.4 * loss2  
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    
                    _, preds = torch.max(outputs, 1)
                    
                    # backward pass + optimization (only in train phase)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                
                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            # record history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
                # update learning rate scheduler
                if scheduler is not None:
                    scheduler.step()
                    current_lr = optimizer.param_groups[0]['lr']
                    history['lr'].append(current_lr)
                    print(f'Current learning rate: {current_lr:.6f}')
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                
            # if best val accuracy, save model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                # save best model and delete previous best model
                torch.save(model.state_dict(), best_model_path)
                print(f'New best model saved with accuracy: {best_acc:.4f}')

        if save_interval > 0 and (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(save_dir, f'epoch_{epoch+1}.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f'Checkpoint saved at epoch {epoch+1} to {checkpoint_path}')
        
        print()
    
    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val accuracy: {best_acc:4f}')
    
    # save training history
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f)
    
    # Save complete training history (including detailed information for all epochs)
    full_history = {
        'epochs': list(range(1, len(history['train_loss']) + 1)),
        'train_loss': history['train_loss'],
        'train_acc': history['train_acc'],
        'val_loss': history['val_loss'],
        'val_acc': history['val_acc'],
        'lr': history['lr'] if 'lr' in history else []
    }
    with open(os.path.join(save_dir, 'full_history.json'), 'w') as f:
        json.dump(full_history, f, indent=2)
    
    # plot training process
    plot_training_history(history, save_dir)
    
    # load best model weights
    model.load_state_dict(best_model_wts)
    return model

# plot training history
def plot_training_history(history, save_dir):
    # set plot style
    plt.style.use('seaborn-v0_8-dark')
    
    # set Times New Roman font
    import matplotlib.font_manager as fm
    
    # try to use Times New Roman font, if not exist, use default font
    try:
        times_font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
        if not os.path.exists(times_font_path):
            times_font_path = fm.findfont('Times New Roman')
        font_prop = fm.FontProperties(fname=times_font_path)
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
    except:
        # if font setting failed, use default font
        font_prop = fm.FontProperties()
    
    # create square subplot - modify figsize to square ratio
    plt.figure(figsize=(12, 6))
    
    # plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Training Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss', fontproperties=font_prop, fontsize=14, fontweight='bold')
    plt.ylabel('Loss', fontproperties=font_prop, fontsize=12)
    plt.xlabel('Epoch', fontproperties=font_prop, fontsize=12)
    plt.legend(prop=font_prop)
    plt.grid(True, alpha=0.3)
    
    # plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Training Accuracy', linewidth=2)
    plt.plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy', fontproperties=font_prop, fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy', fontproperties=font_prop, fontsize=12)
    plt.xlabel('Epoch', fontproperties=font_prop, fontsize=12)
    plt.legend(prop=font_prop)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    # save PNG format (high DPI)
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    # save SVG format
    plt.savefig(os.path.join(save_dir, 'training_history.svg'), format='svg', bbox_inches='tight')
    # Additionally save in PDF format
    plt.savefig(os.path.join(save_dir, 'training_history.pdf'), format='pdf', bbox_inches='tight')
    plt.close()

def evaluate_model(model, test_loader, criterion, device, class_names, save_dir):
    model.eval()
    
    test_loss = 0.0
    test_corrects = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            
            test_loss += loss.item() * inputs.size(0)
            test_corrects += torch.sum(preds == labels.data)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_loss = test_loss / len(test_loader.dataset)
    test_acc = test_corrects.double() / len(test_loader.dataset)
    
    print(f'Test Loss: {test_loss:.4f} Test Accuracy: {test_acc:.4f}')
    
    # analyze test set class distribution
    unique_labels, counts = np.unique(all_labels, return_counts=True)
    
    print(f"\nTest set class distribution:")
    for i, (label_idx, count) in enumerate(zip(unique_labels, counts)):
        print(f"{class_names[label_idx]}: {count} samples")
    
    # calculate detailed classification metrics - use weighted average
    print("\n=== Detailed Classification Metrics ===")
    
    # overall metrics - calculate both macro and weighted averages
    overall_accuracy = accuracy_score(all_labels, all_preds)
   
    # Macro average
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
   
    # Weighted average
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
   )
    
    print(f"\nMain Evaluation Metrics:")
    print(f"Overall Accuracy: {overall_accuracy:.4f}")
    print(f"Macro Average Precision: {precision_macro:.4f}")
    print(f"Macro Average Recall: {recall_macro:.4f}")
    print(f"Macro Average F1-Score: {f1_macro:.4f}")
    print(f"Weighted Average Precision: {precision_weighted:.4f}")
    print(f"Weighted Average Recall: {recall_weighted:.4f}")
    print(f"Weighted Average F1-Score: {f1_weighted:.4f}")
    
    # detailed metrics for each class
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    print(f"\nDetailed Classification Metrics:")
    print(f"{'Class':<25} {'Precision':<10} {'Recall':<10} {'F1 Score':<10} {'Samples':<10}")
    print("-" * 75)
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<25} {precision_per_class[i]:<10.4f} {recall_per_class[i]:<10.4f} "
              f"{f1_per_class[i]:<10.4f} {support_per_class[i]:<10}")
    
    # calculate precision for each class
    class_correct = list(0. for i in range(len(class_names)))
    class_total = list(0. for i in range(len(class_names)))
    
    for label, pred in zip(all_labels, all_preds):
        if label == pred:
            class_correct[label] += 1
        class_total[label] += 1
    
    # fix class distribution dictionary creation
    class_distribution = {}
    for label_idx, count in zip(unique_labels, counts):
        class_distribution[class_names[label_idx]] = int(count)
    
    # save test results
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc.item(),
        'dataset_analysis': {
            'class_distribution': class_distribution
        },
        'overall_metrics': {
            'accuracy': overall_accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted
        },
        'class_metrics': {},
        'class_accuracy': {}
    }
    
    # save detailed metrics for each class
    for i, class_name in enumerate(class_names):
        results['class_metrics'][class_name] = {
            'precision': float(precision_per_class[i]),
            'recall': float(recall_per_class[i]),
            'f1_score': float(f1_per_class[i]),
            'support': int(support_per_class[i])
        }
        
        if class_total[i] > 0:
            accuracy = class_correct[i] / class_total[i]
            results['class_accuracy'][class_name] = float(accuracy)
    
    # Generate confusion matrix and visualization
    cm = plot_confusion_matrix(all_labels, all_preds, class_names, save_dir)
    
    # Save confusion matrix in JSON format
    cm_dict = {
        'confusion_matrix': cm.tolist(),
        'class_names': class_names
    }
    with open(os.path.join(save_dir, 'confusion_matrix.json'), 'w') as f:
        json.dump(cm_dict, f, indent=2)
    
    # Save confusion matrix in NumPy format
    np.save(os.path.join(save_dir, 'confusion_matrix.npy'), cm)
    
    # Generate classification report and save as JSON
    report = classification_report(all_labels, all_preds, target_names=class_names, 
                                 output_dict=True, zero_division=0)
    results['classification_report'] = report
    
    # Save classification report as separate JSON file
    with open(os.path.join(save_dir, 'classification_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    
    # Save test results
    with open(os.path.join(save_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # save a readable text report
    with open(os.path.join(save_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write("=== Moth Image Classification Model Evaluation Report ===\n\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        
        f.write("Main Evaluation Metrics:\n")
        f.write(f"Overall Accuracy: {overall_accuracy:.4f}\n")
        f.write(f"Macro Average Precision: {precision_macro:.4f}\n")
        f.write(f"Macro Average Recall: {recall_macro:.4f}\n")
        f.write(f"Macro Average F1-Score: {f1_macro:.4f}\n")
        f.write(f"Weighted Average Precision: {precision_weighted:.4f}\n")
        f.write(f"Weighted Average Recall: {recall_weighted:.4f}\n")
        f.write(f"Weighted Average F1-Score: {f1_weighted:.4f}\n\n")
        
        f.write("Detailed Classification Metrics:\n")
        f.write(f"{'Class':<25} {'Precision':<10} {'Recall':<10} {'F1 Score':<10} {'Samples':<10}\n")
        f.write("-" * 75 + "\n")
        for i, class_name in enumerate(class_names):
            f.write(f"{class_name:<25} {precision_per_class[i]:<10.4f} {recall_per_class[i]:<10.4f} "
                   f"{f1_per_class[i]:<10.4f} {support_per_class[i]:<10}\n")
        
        f.write(f"\nDetailed Classification Report:\n")
        f.write(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    return results

# plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, class_names, save_dir):
    # set Times New Roman font
    import matplotlib.font_manager as fm
    
    try:
        times_font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
        times_italic_font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf'
        
        if not os.path.exists(times_font_path):
            times_font_path = fm.findfont('Times New Roman')
            times_italic_font_path = times_font_path
        
        font_prop = fm.FontProperties(fname=times_font_path)
        font_prop_italic = fm.FontProperties(fname=times_italic_font_path)
        
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman']
        plt.rcParams['pdf.fonttype'] = 42  # Ensure text in PDF is editable (Type 42 font)
    except:
        # If font setup fails, use default font
        font_prop = fm.FontProperties()
        font_prop_italic = fm.FontProperties()
    
    # calculate confusion matrix - original number version
    cm = confusion_matrix(y_true, y_pred)
    
    # Create first figure: heatmap with raw counts
    plt.figure(figsize=(10, 8))
    
    # plot heatmap - use original number (not normalized)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Confusion Matrix', fontproperties=font_prop)
    plt.ylabel('True Label', fontproperties=font_prop)
    plt.xlabel('Predicted Label', fontproperties=font_prop)
    
    # set tick labels to italic
    plt.xticks(fontproperties=font_prop_italic, rotation=45, ha='right')
    plt.yticks(fontproperties=font_prop_italic)
    
    plt.tight_layout()
    
    # save PNG format (high DPI)
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300)
    # save SVG format
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.svg'), format='svg')
    plt.close()
    
    # Create second figure: normalized confusion matrix (percentage)
    plt.figure(figsize=(10, 8))
    
    # Compute normalized confusion matrix (row-normalized, showing recall)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Handle division-by-zero cases
    
    # Plot normalized heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1)
    
    plt.title('Normalized Confusion Matrix (Recall)', fontproperties=font_prop)
    plt.ylabel('True Label', fontproperties=font_prop)
    plt.xlabel('Predicted Label', fontproperties=font_prop)
    
    # set tick labels to italic
    plt.xticks(fontproperties=font_prop_italic, rotation=45, ha='right')
    plt.yticks(fontproperties=font_prop_italic)
    
    plt.tight_layout()
    
    # Save normalized confusion matrix
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_normalized.png'), dpi=300)
    plt.savefig(os.path.join(save_dir, 'confusion_matrix_normalized.svg'), format='svg')
    plt.close()
    
    # Create confusion matrix in PDF format (vector format, text editable)
    # Use PdfPages to create multi-page PDF
    with PdfPages(os.path.join(save_dir, 'confusion_matrix.pdf')) as pdf:
        # Page 1: Raw confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        
        plt.title('Confusion Matrix (Counts)', fontproperties=font_prop, fontsize=14)
        plt.ylabel('True Label', fontproperties=font_prop, fontsize=12)
        plt.xlabel('Predicted Label', fontproperties=font_prop, fontsize=12)
        
        plt.xticks(fontproperties=font_prop_italic, rotation=45, ha='right')
        plt.yticks(fontproperties=font_prop_italic)
        
        plt.tight_layout()
        pdf.savefig(dpi=300)
        plt.close()
        
        # Page 2: Normalized confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    vmin=0, vmax=1)
        
        plt.title('Normalized Confusion Matrix (Recall)', fontproperties=font_prop, fontsize=14)
        plt.ylabel('True Label', fontproperties=font_prop, fontsize=12)
        plt.xlabel('Predicted Label', fontproperties=font_prop, fontsize=12)
        
        plt.xticks(fontproperties=font_prop_italic, rotation=45, ha='right')
        plt.yticks(fontproperties=font_prop_italic)
        
        plt.tight_layout()
        pdf.savefig(dpi=300)
        plt.close()
    
    return cm

def main():
    args = parse_args()
    set_seed(42)
    
    # create output directory
    output_dir = os.path.join(args.output_dir, f"{args.model_type}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(output_dir, exist_ok=True)
        
    # Save training configuration
    config = {
        'data_dir': args.data_dir,
        'model_type': args.model_type,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.lr,
        'device': args.device,
        'freeze_backbone': args.freeze_backbone,
        'unfreeze_layers': args.unfreeze_layers,
        'save_interval': args.save_interval
    }
    with open(os.path.join(output_dir, 'training_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # load data
    print("Loading data...")
    train_loader, val_loader, test_loader, class_names, num_classes = get_data_loaders(
        args.data_dir, args.batch_size, args.model_type)
    
    dataloaders = {
        'train': train_loader,
        'val': val_loader
    }
    
    # save class information
    with open(os.path.join(output_dir, 'classes.json'), 'w') as f:
        json.dump(class_names, f)
    
    print(f"Detected {num_classes} classes: {class_names}")
    
    # initialize model
    print(f"Initializing {args.model_type} model...")
    model = get_model(args.model_type, num_classes, args.device, args.freeze_backbone, args.unfreeze_layers)
    
    # If freeze_backbone is enabled, optimizer only updates parameters that require gradients
    if args.freeze_backbone:
        print("Using frozen backbone - only training specified layers")
        # Optimize only parameters that require gradients
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), 
            lr=args.lr, weight_decay=0.01
        )
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # define loss function
    criterion = nn.CrossEntropyLoss()
    
    #use CosineAnnealingLR scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs, eta_min=args.lr * 0.01
     )
    
    # train model
    print("Starting training...")
    model = train_model(model, dataloaders, criterion, optimizer, 
                        scheduler, args.device, args.num_epochs, output_dir,
                        save_interval=args.save_interval, model_type=args.model_type,
                        freeze_backbone=args.freeze_backbone)
    
    # Save model in PyTorch format
    torch.save(model.state_dict(), os.path.join(output_dir, 'pytorch_model.bin'))
    
    # Create README file
    with open(os.path.join(output_dir, 'README.md'), 'w') as f:
        f.write(f"# Model Training Results\n\n")
        f.write(f"**Model Type**: {args.model_type}\n")
        f.write(f"**Training Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Number of Classes**: {num_classes}\n")
        f.write(f"**Classes**: {', '.join(class_names)}\n")
        f.write(f"**Freeze Backbone**: {args.freeze_backbone}\n")
        f.write(f"**Unfreeze Layers**: {args.unfreeze_layers}\n\n")
        
        f.write("## Files\n\n")
        f.write("- `best_model.pth`: Best model weights (PyTorch format)\n")
        f.write("- `pytorch_model.bin`: Model weights in binary format\n")
        f.write("- `epoch_*.pth`: Model checkpoints at different epochs\n")
        f.write("- `training_history.png/svg/pdf`: Training loss and accuracy plots\n")
        f.write("- `confusion_matrix.png/svg/pdf`: Confusion matrix visualizations\n")
        f.write("- `confusion_matrix.json`: Confusion matrix data in JSON format\n")
        f.write("- `confusion_matrix.npy`: Confusion matrix data in numpy format\n")
        f.write("- `classification_report.json`: Detailed classification metrics\n")
        f.write("- `test_results.json`: Complete test results\n")
        f.write("- `training_config.json`: Training configuration\n")
        f.write("- `classes.json`: Class names\n")
        f.write("- `history.json`: Training history\n")
        f.write("- `full_history.json`: Complete training history with all epochs\n")
    
    # test model
    print("Evaluating model on test set...")
    results = evaluate_model(model, test_loader, criterion, args.device, class_names, output_dir)
    
    print(f"All results and models saved to {output_dir}")
    
    # Print file list
    print(f"\nGenerated files in {output_dir}:")
    for file in sorted(os.listdir(output_dir)):
        file_path = os.path.join(output_dir, file)
        if os.path.isfile(file_path):
            size = os.path.getsize(file_path)
            size_kb = size / 1024
            if size_kb < 1:
                size_str = f"{size} B"
            elif size_kb < 1024:
                size_str = f"{size_kb:.1f} KB"
            else:
                size_str = f"{size_kb/1024:.1f} MB"
            print(f"  - {file}: {size_str}")

if __name__ == "__main__":
    main()
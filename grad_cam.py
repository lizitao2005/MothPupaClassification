import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import cv2
from PIL import Image
import os
import json
from tqdm import tqdm
import argparse
import timm
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            # Ensure that we obtain tensors rather than tuples
            if isinstance(output, tuple):
                self.activations = output[0].detach()
            else:
                self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            # Ensure that we obtain tensors rather than tuples
            if grad_output is not None:
                if isinstance(grad_output, tuple):
                    self.gradients = grad_output[0].detach()
                else:
                    self.gradients = grad_output.detach()
            else:
                self.gradients = None
        
        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_full_backward_hook(backward_hook)
        self.hook_handles = [forward_handle, backward_handle]
    
    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()
    
    def generate_cam(self, input_tensor, target_class=None):
        self.model.zero_grad()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Verify gradients and activations are valid
        if self.gradients is None or self.activations is None:
            print(f"Warning: Gradients or activations are None")
            cam = np.zeros((14, 14), dtype=np.float32)  # ViT default 14x14 feature map
            return cam, target_class, output
        
        gradients = self.gradients[0].cpu().numpy()
        activations = self.activations[0].cpu().numpy()
        
        # Print shapes for debugging purposes
        print(f"Gradient shape: {gradients.shape}, Activation shape: {activations.shape}")
        
        # Compute weights according to tensor dimensions
        if len(gradients.shape) == 4:
            # 4D shape: [batch, channels, height, width] - CNN
            weights = np.mean(gradients, axis=(2, 3))  # Average over height and width
        elif len(gradients.shape) == 3:
            # 3D shape: may be CNN [channels, height, width] or Transformer [batch, seq_len, features]
            # Check if this is CNN 3D shape (without batch dimension)
            if len(activations.shape) == 3 and activations.shape[1] == gradients.shape[1] and activations.shape[2] == gradients.shape[2]:
                # This is CNN 3D shape: [channels, height, width]
                # Average over height and width
                weights = np.mean(gradients, axis=(1, 2))  # Note: use axis=(1, 2), not axis=1
            else:
                # This is Transformer 3D shape: [batch, seq_len, features]
                # Average over sequence length
                weights = np.mean(gradients, axis=1)
        elif len(gradients.shape) == 2:
            # 2D shape: [seq_len, features] - batch dimension may have been removed
            # Average over sequence length
            weights = np.mean(gradients, axis=0)
        else:
            print(f"Unknown gradient shape: {gradients.shape}")
            cam = np.zeros((14, 14), dtype=np.float32)
            return cam, target_class, output
        
        # Print weight shape for debugging
        print(f"Weight shape: {weights.shape}")
        
        # Compute CAM
        if len(activations.shape) == 4:
            # CNN: [batch, channels, height, width]
            cam = np.zeros(activations.shape[2:], dtype=np.float32)
            for i, w in enumerate(weights[0]):
                cam += w * activations[0, i, :, :]
        elif len(activations.shape) == 3:
            # May be CNN 3D or Transformer 3D
            if activations.shape[1] == gradients.shape[1] and activations.shape[2] == gradients.shape[2]:
                # This is CNN 3D: [channels, height, width]
                cam = np.zeros(activations.shape[1:], dtype=np.float32)
                for i, w in enumerate(weights):
                    cam += w * activations[i, :, :]
            else:
                # This is Transformer: [batch, seq_len, features]
                cam = np.zeros(activations.shape[1], dtype=np.float32)  # Sequence length
                
                # Ensure weight shape is correct
                if len(weights.shape) == 1:
                    # weights: [features]
                    for i in range(activations.shape[2]):  # Iterate over feature dimension
                        cam += weights[i] * activations[0, :, i]
                elif len(weights.shape) == 2 and weights.shape[0] == 1:
                    # weights: [1, features]
                    for i in range(activations.shape[2]):
                        cam += weights[0, i] * activations[0, :, i]
                else:
                    print(f"Weight shape mismatch: {weights.shape}")
                    cam = np.zeros((14, 14), dtype=np.float32)
                    return cam, target_class, output
                
                # For ViT, reshape sequence length to 2D
                seq_len = cam.shape[0]
                
                if seq_len == 197:
                    # Remove class token (first element)
                    cam = cam[1:]  # Now 196 patches remain
                    # Reshape to 14x14 (assuming image size 224, patch size 16)
                    cam = cam.reshape(14, 14)
                elif seq_len == 196:
                    # Already image patches
                    cam = cam.reshape(14, 14)
                else:
                    # Automatically compute grid size
                    grid_size = int(np.sqrt(seq_len))
                    if grid_size * grid_size == seq_len:
                        cam = cam.reshape(grid_size, grid_size)
                    else:
                        # If not a perfect square, use nearest valid size
                        new_size = int(np.sqrt(seq_len))
                        cam = cam[:new_size*new_size].reshape(new_size, new_size)
                        print(f"  Reshaped to {new_size}x{new_size}")
        
        elif len(activations.shape) == 2:
            # 2D: [seq_len, features]
            cam = np.zeros(activations.shape[0], dtype=np.float32)
            
            for i in range(activations.shape[1]):
                cam += weights[i] * activations[:, i]
            
            # Reshape to 2D
            seq_len = cam.shape[0]
            grid_size = int(np.sqrt(seq_len))
            if grid_size * grid_size == seq_len:
                cam = cam.reshape(grid_size, grid_size)
            else:
                new_size = int(np.sqrt(seq_len))
                cam = cam[:new_size*new_size].reshape(new_size, new_size)
        else:
            print(f"Unknown activation shape: {activations.shape}")
            cam = np.zeros((14, 14), dtype=np.float32)
            return cam, target_class, output
        
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam - np.min(cam)
            cam = cam / (np.max(cam) + 1e-8)
        
        return cam, target_class, output


def preprocess_image(image_path, size=(224, 224)):
    """Preprocess input image for model inference."""
    try:
        image = Image.open(image_path).convert('RGB')
        
        transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(image).unsqueeze(0)
        return input_tensor, image
    except Exception as e:
        print(f"Error preprocessing image {image_path}: {e}")
        return None, None


def save_gradcam(cam, original_image, save_path, alpha=0.5):
    """Save Grad-CAM visualization results."""
    try:
        cam = cv2.resize(cam, (original_image.width, original_image.height))
        
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        heatmap = Image.fromarray(heatmap)
        overlayed = Image.blend(original_image, heatmap, alpha)
        
        overlayed.save(save_path)
        return True
    except Exception as e:
        print(f"Error saving Grad-CAM: {e}")
        return False


def load_model(model_type, model_path, num_classes, device):
    """Load model of specified architecture type."""
    print(f"Loading {model_type} model...")
    
    try:
        if model_type == 'resnet50':
            model = models.resnet50(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        
        elif model_type == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=False)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
        elif model_type == 'mobilenet_v2':
            model = models.mobilenet_v2(pretrained=False)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
        elif model_type == 'vit_small':
            model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
        
        elif model_type == 'swin_tiny':
            model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=num_classes)
            
        elif model_type == 'convnext':
            model = models.convnext_base(pretrained=False)
            num_ftrs = model.classifier[2].in_features
            model.classifier[2] = nn.Linear(num_ftrs, num_classes)
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=device)
        
        # Check whether checkpoint contains full model state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        model.to(device)
        
        print(f"{model_type} model loaded successfully")
        return model
    
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def get_target_layer(model, model_type):
    """Retrieve the last convolutional layer of the specified model as the target layer."""
    print(f"Retrieving target layer for {model_type}...")
    
    try:
        if model_type == 'resnet50':
            target_layer = model.layer4[-1].conv3
        
        elif model_type == 'efficientnet_b0':
            # Locate the last Conv2d layer
            last_conv = None
            for module in model.features.modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
            if last_conv is None:
                last_conv = model.features[-1]
            target_layer = last_conv
        
        elif model_type == 'mobilenet_v2':
            last_conv = None
            for module in model.features.modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
            if last_conv is None:
                last_conv = model.features[-1]
            target_layer = last_conv
        
        elif model_type == 'vit_small':
            # Use projection layer of the last attention block
            target_layer = model.blocks[-1].attn.proj
            print(f"  Selected attention projection layer (attn.proj)")
        
        elif model_type == 'swin_tiny':
            # Select attention projection layer of the last block in the final stage
            target_layer = model.layers[-1].blocks[-1].attn.proj
            print(f"  Selected attention projection layer (attn.proj)")
            
        elif model_type == 'convnext':
            target_layer = model.features[-1][-1].block[0]
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        print(f"Target layer: {target_layer}")
        return target_layer
    
    except Exception as e:
        print(f"Error retrieving target layer: {e}")
        raise


def load_class_names_and_count(class_names_file):
    """Load class names from JSON file and compute the number of classes."""
    if not class_names_file or not os.path.exists(class_names_file):
        raise ValueError(f"Class names file does not exist: {class_names_file}")
    
    print(f"Loading class names from file: {class_names_file}")
    with open(class_names_file, 'r') as f:
        class_names = json.load(f)
    
    # Verify that class names are in list format
    if not isinstance(class_names, list):
        raise ValueError(f"Class names file must be a list of strings, but received {type(class_names)}")
    
    # Verify that each element in the list is a string
    for i, name in enumerate(class_names):
        if not isinstance(name, str):
            raise ValueError(f"Element {i} in class names list is not a string: {name}")
    
    num_classes = len(class_names)
    print(f"Inferred {num_classes} classes from class names file")
    
    return class_names, num_classes


def process_images_with_limit(test_dir, output_dir, model, target_layer, class_names, 
                              model_type, device, num_images_per_class=-1):
    """Process images in the test directory with optional limit on number of images per class."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save class names to output directory
    class_names_path = os.path.join(output_dir, "class_names.json")
    with open(class_names_path, 'w') as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)
    print(f"Class names saved to: {class_names_path}")
    
    # Initialize Grad-CAM
    grad_cam = GradCAM(model, target_layer)
    
    # Retrieve all class directories
    classes = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    classes.sort()
    
    # Create mapping from class name to index
    class_to_idx = {class_name: i for i, class_name in enumerate(class_names)}
    
    print(f"Found {len(classes)} class directories: {classes}")
    print(f"Model has {len(class_names)} classes")
    
    # Check whether classes in test directory exist in class names list
    missing_classes = []
    for cls in classes:
        if cls not in class_to_idx:
            missing_classes.append(cls)
    
    if missing_classes:
        print(f"Warning: The following classes in test directory are not in model class list: {missing_classes}")
        print("Images of these classes will be skipped")
    
    # Create output directory for each class
    for cls in classes:
        if cls in class_to_idx:  # Only create directories for existing classes
            os.makedirs(os.path.join(output_dir, cls), exist_ok=True)
    
    # Statistics
    total_images = 0
    processed_images = 0
    failed_images = 0
    skipped_classes = 0
    
    # Iterate over all classes
    for cls_idx, cls in enumerate(classes, 1):
        # Skip if class is not in model class list
        if cls not in class_to_idx:
            print(f"\nSkipping class {cls} (not in model class list)")
            skipped_classes += 1
            continue
        
        print(f"\nProcessing class {cls_idx}/{len(classes)}: {cls}")
        
        class_dir = os.path.join(test_dir, cls)
        
        # Retrieve all supported image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(class_dir) if f.lower().endswith(ext)])
        
        # Sort by filename for reproducibility
        image_files.sort()
        
        # Limit number of images to process per class
        if num_images_per_class > 0 and len(image_files) > num_images_per_class:
            print(f"  Limiting to first {num_images_per_class} images (total: {len(image_files)})")
            image_files = image_files[:num_images_per_class]
        elif num_images_per_class == -1:
            print(f"  Processing all {len(image_files)} images")
        else:
            print(f"  Processing {len(image_files)} images")
        
        total_images += len(image_files)
        
        if not image_files:
            print(f"  No image files found in class {cls}")
            continue
        
        # Process each image in the class
        for img_idx, img_file in enumerate(tqdm(image_files, desc=f"  Processing {cls}"), 1):
            img_path = os.path.join(class_dir, img_file)
            
            try:
                # Preprocess image
                input_tensor, original_image = preprocess_image(img_path)
                if input_tensor is None or original_image is None:
                    failed_images += 1
                    continue
                
                # Move to device
                input_tensor = input_tensor.to(device)
                
                # Generate Grad-CAM
                cam, target_class, output = grad_cam.generate_cam(input_tensor)
                
                # Compute confidence score
                probabilities = torch.nn.functional.softmax(output, dim=1)
                confidence = probabilities[0, target_class].item()
                
                # Get predicted class name
                if target_class < len(class_names):
                    predicted_class = class_names[target_class]
                else:
                    predicted_class = f"Unknown_class_{target_class}"
                
                # Save Grad-CAM result
                base_name = os.path.splitext(img_file)[0]
                save_path = os.path.join(output_dir, cls, f"{base_name}_gradcam.jpg")
                save_success = save_gradcam(cam, original_image, save_path)
                
                if save_success:
                    # Save detailed information
                    info_path = os.path.join(output_dir, cls, f"{base_name}_info.txt")
                    with open(info_path, 'w') as f:
                        f.write(f"Image file: {img_file}\n")
                        f.write(f"Ground truth class: {cls}\n")
                        f.write(f"Ground truth class index: {class_to_idx[cls]}\n")
                        f.write(f"Predicted class: {predicted_class}\n")
                        f.write(f"Predicted class index: {target_class}\n")
                        f.write(f"Confidence: {confidence:.6f}\n")
                        f.write(f"Model type: {model_type}\n")
                        f.write(f"Processing time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    
                    # If prediction is incorrect, save to error directory
                    if predicted_class != cls:
                        error_dir = os.path.join(output_dir, "errors", f"{cls}_to_{predicted_class}")
                        os.makedirs(error_dir, exist_ok=True)
                        error_save_path = os.path.join(error_dir, f"{base_name}_gradcam.jpg")
                        save_gradcam(cam, original_image, error_save_path)
                    
                    processed_images += 1
                else:
                    failed_images += 1
                    
            except Exception as e:
                print(f"\nError processing image {img_file}: {e}")
                failed_images += 1
    
    # Remove hooks
    grad_cam.remove_hooks()
    
    return total_images, processed_images, failed_images, skipped_classes


def save_summary_report(output_dir, model_type, total_images, processed_images, 
                       failed_images, skipped_classes, class_names, num_images_per_class):
    """Save processing summary report."""
    summary_path = os.path.join(output_dir, "processing_summary.txt")
    
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Grad-CAM Processing Summary Report\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Model type: {model_type}\n")
        f.write(f"Processing time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Output directory: {output_dir}\n")
        if num_images_per_class == -1:
            f.write(f"Images per class: All\n")
        else:
            f.write(f"Images per class: {num_images_per_class}\n")
        f.write("\n")
        
        f.write("Processing statistics:\n")
        f.write(f"  Total images: {total_images}\n")
        f.write(f"  Successfully processed: {processed_images}\n")
        f.write(f"  Failed: {failed_images}\n")
        f.write(f"  Skipped classes: {skipped_classes}\n")
        if total_images > 0:
            success_rate = processed_images / total_images * 100
            f.write(f"  Success rate: {success_rate:.2f}%\n\n")
        else:
            f.write(f"  Success rate: 0.00%\n\n")
        
        f.write(f"Class information:\n")
        f.write(f"  Number of classes: {len(class_names)}\n")
        f.write("  Class list:\n")
        for i, name in enumerate(class_names):
            f.write(f"    {i}: {name}\n")
    
    print(f"\nProcessing summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='Multi-model Grad-CAM visualization script')
    
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['resnet50', 'efficientnet_b0', 'mobilenet_v2', 
                               'vit_small', 'swin_tiny', 'convnext'],
                       help='Model architecture to use')
    parser.add_argument('--test_dir', type=str, default='test',
                       help='Directory containing test images (organized by class)')
    parser.add_argument('--output_dir', type=str, default='gradcam_results',
                       help='Directory for saving Grad-CAM results')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model file')
    parser.add_argument('--class_names_file', type=str, required=True,
                       help='JSON file containing class names')
    parser.add_argument('--num_images_per_class', type=int, default=-1,
                       help='Number of images to process per class; -1 for all (default: -1)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda or cpu); auto-detect if not specified')
    
    args = parser.parse_args()
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 60)
    print("Multi-model Grad-CAM Visualization")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Model type: {args.model_type}")
    print(f"Test directory: {args.test_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Model path: {args.model_path}")
    print(f"Class names file: {args.class_names_file}")
    if args.num_images_per_class == -1:
        print(f"Images per class: All")
    else:
        print(f"Images per class: {args.num_images_per_class}")
    
    # Verify test directory exists
    if not os.path.exists(args.test_dir):
        print(f"Error: Test directory does not exist: {args.test_dir}")
        return
    
    # Verify model file exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file does not exist: {args.model_path}")
        return
    
    # Verify class names file exists
    if not os.path.exists(args.class_names_file):
        print(f"Error: Class names file does not exist: {args.class_names_file}")
        return
    
    # For Transformer models, verify timm library is available
    if args.model_type in ['vit_small', 'swin_tiny']:
        try:
            import timm
        except ImportError:
            print("Error: timm library is required for ViT and Swin models")
            print("Please install with: pip install timm")
            return
    
    try:
        # Load class names from JSON file and infer number of classes
        class_names, num_classes = load_class_names_and_count(args.class_names_file)
        print(f"Inferred number of classes: {num_classes}")
        
        # Load model
        model = load_model(args.model_type, args.model_path, num_classes, device)
        
        # Get target layer
        target_layer = get_target_layer(model, args.model_type)
        
        # Process images (supports limiting number of images per class)
        print(f"\nStarting to process images in {args.test_dir}...")
        
        total_images, processed_images, failed_images, skipped_classes = process_images_with_limit(
            args.test_dir, args.output_dir, model, target_layer, 
            class_names, args.model_type, device, args.num_images_per_class
        )
        
        # Save summary report
        save_summary_report(args.output_dir, args.model_type, 
                           total_images, processed_images, failed_images, skipped_classes, 
                           class_names, args.num_images_per_class)
        
        print(f"\nProcessing completed!")
        print(f"Total images: {total_images}, Success: {processed_images}, Failed: {failed_images}, Skipped classes: {skipped_classes}")
        
    except Exception as e:
        print(f"\nError occurred during processing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
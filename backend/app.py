from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import io
import base64

app = Flask(__name__)
CORS(app)

# ============================================
# CONFIGURATION - MATCHES YOUR TRAINING
# ============================================

MODEL_PATH = 'best_model.pth'  # Your trained model
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# These match your training exactly
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ============================================
# ADVANCED MEDICAL PREPROCESSING (FROM YOUR NOTEBOOK)
# ============================================

class AdvancedMedicalPreprocess:
    """
    Exact preprocessing from your training notebook
    """
    def __init__(self, apply_segmentation=True, apply_clahe=True, apply_noise_reduction=True):
        self.apply_segmentation = apply_segmentation
        self.apply_clahe = apply_clahe
        self.apply_noise_reduction = apply_noise_reduction

    def clahe_enhancement(self, img):
        """Contrast Limited Adaptive Histogram Equalization"""
        img = np.array(img)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        return Image.fromarray(img)

    def histogram_equalization(self, img):
        """Global histogram equalization"""
        img = np.array(img)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.equalizeHist(img)
        return Image.fromarray(img)

    def noise_reduction(self, img):
        """Advanced noise reduction using bilateral filter"""
        img = np.array(img)
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.bilateralFilter(img, 9, 75, 75)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.bilateralFilter(img, 9, 75, 75)
        return Image.fromarray(img)

    def lung_segmentation(self, img):
        """Advanced lung segmentation using multiple techniques"""
        img = np.array(img)

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        # Apply Gaussian blur
        blur = cv2.GaussianBlur(gray, (5,5), 0)

        # Otsu's thresholding
        _, otsu_thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological operations
        kernel = np.ones((5,5), np.uint8)
        opening = cv2.morphologyEx(otsu_thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Create mask from contours
        mask = np.zeros_like(gray)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:
                cv2.drawContours(mask, [contour], -1, 255, -1)

        # Apply mask
        if len(img.shape) == 3:
            segmented = cv2.bitwise_and(img, img, mask=mask)
        else:
            segmented = cv2.bitwise_and(gray, gray, mask=mask)

        return Image.fromarray(segmented)

    def edge_enhancement(self, img):
        """Edge enhancement using Laplacian"""
        img = np.array(img)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.uint8(np.absolute(laplacian))

        enhanced = cv2.addWeighted(gray, 0.8, laplacian, 0.2, 0)
        return Image.fromarray(enhanced)

    def __call__(self, img):
        """Apply full preprocessing pipeline"""
        if self.apply_clahe:
            img = self.clahe_enhancement(img)

        if self.apply_noise_reduction:
            img = self.noise_reduction(img)

        if self.apply_segmentation:
            img = self.lung_segmentation(img)

        img = self.edge_enhancement(img)
        img = self.histogram_equalization(img)

        # Ensure 3 channels
        if img.mode != "RGB":
            img = img.convert("RGB")

        return img

# ============================================
# MODEL ARCHITECTURE (FROM YOUR NOTEBOOK)
# ============================================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_ = self.fc(self.max_pool(x).view(x.size(0), -1))
        return self.sigmoid(avg + max_).view(x.size(0), x.size(1), 1, 1)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, max_], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = x * self.channel(x)
        x = x * self.spatial(x)
        return x

class PneumoniaResNet(nn.Module):
    """
    Your exact model architecture
    """
    def __init__(self, attention_type="none", dropout_rate=0.6, freeze_layers=True):
        super().__init__()
        
        self.backbone = models.resnet18(pretrained=False)
        self.attention_type = attention_type

        if freeze_layers:
            for param in self.backbone.parameters():
                param.requires_grad = False
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True

        if attention_type == "cbam":
            self.attention = CBAM(512)
        else:
            self.attention = None

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, 1)
        )

    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        if self.attention is not None:
            x = self.attention(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return self.backbone.fc(x)

# ============================================
# GRAD-CAM IMPLEMENTATION
# ============================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate(self, input_tensor, class_idx=1):
        # Forward pass
        output = self.model(input_tensor)
        
        # Backward pass
        self.model.zero_grad()
        if class_idx == 0:
        # NORMAL: backprop on (1 - sigmoid), i.e. negate
            (-output[0, 0]).backward()
        else:
        # PNEUMONIA: backprop on sigmoid output directly
             output[0, 0].backward()
        
        # Generate Grad-CAM
        gradients = self.gradients.cpu().numpy()[0]
        activations = self.activations.cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        
        return cam

def apply_gradcam_overlay(original_image, cam, alpha=0.5):
    # Use original image dimensions instead of fixed IMG_SIZE
    orig_w, orig_h = original_image.size
    img_array = np.array(original_image)  # keep original size
    
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    # Resize CAM to match original image size
    cam_resized = cv2.resize(cam, (orig_w, orig_h))
    
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    overlayed = cv2.addWeighted(img_array, 1 - alpha, heatmap, alpha, 0)
    return overlayed

# ============================================
# LOAD MODEL
# ============================================

print("Loading model...")

# IMPORTANT: Change attention_type based on which model you're using
# Options: "none" (baseline), "cbam" (CBAM or CBAM+FN)
MODEL_TYPE = "cbam"  # Change this to "none" for baseline model

model = PneumoniaResNet(
    attention_type=MODEL_TYPE,
    dropout_rate=0.6,
    freeze_layers=False
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print(f"✓ Model loaded successfully on {DEVICE}")
print(f"✓ Model type: {MODEL_TYPE}")

# Initialize preprocessing
medical_preprocess = AdvancedMedicalPreprocess(
    apply_segmentation=True,
    apply_clahe=True,
    apply_noise_reduction=True
)

# Validation transforms (same as your training)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# ============================================
# API ENDPOINTS
# ============================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(DEVICE),
        'model_type': MODEL_TYPE
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_xray():
    """
    Main endpoint for X-ray analysis
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400
        
        # Load image
        image = Image.open(file.stream).convert("RGB")
        original_image = image.copy()
        
        # Apply medical preprocessing (EXACTLY like training)
        preprocessed_image = medical_preprocess(image)
        
        # Apply validation transforms
        img_tensor = val_transform(preprocessed_image).unsqueeze(0).to(DEVICE)
        
        # Get prediction
        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.sigmoid(output).item()
            prediction = 1 if prob > 0.5 else 0

        prediction_label = 'PNEUMONIA' if prediction == 1 else 'NORMAL'
        confidence = prob if prediction == 1 else (1 - prob)

        orig_w, orig_h = original_image.size
        # GradCAM needs gradients — run OUTSIDE torch.no_grad()
        target_layer = model.backbone.layer4[-1]
        gradcam = GradCAM(model, target_layer)
        cam = gradcam.generate(img_tensor, class_idx=prediction)  # now safe
        
        # Create overlay
        # Get prediction (no grad needed)

        overlayed_image = apply_gradcam_overlay(original_image, cam)
        
        # Convert to base64
        pil_overlay = Image.fromarray(overlayed_image)
        buffered = io.BytesIO()
        pil_overlay.save(buffered, format="PNG")
        gradcam_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Return response
        response = {
            'prediction': prediction_label,
            'confidence': float(confidence),
            'gradcam_image': f'data:image/png;base64,{gradcam_base64}',
            'probabilities': {
                'NORMAL': float(1 - prob),
                'PNEUMONIA': float(prob)
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ============================================
# RUN SERVER
# ============================================

if __name__ == '__main__':
    print("=" * 50)
    print("Pneumonia Detection API Server")
    print("=" * 50)
    print(f"Model: {MODEL_PATH}")
    print(f"Model Type: {MODEL_TYPE}")
    print(f"Device: {DEVICE}")
    print(f"Medical Preprocessing: ENABLED")
    print("  - CLAHE Enhancement")
    print("  - Noise Reduction")
    print("  - Lung Segmentation")
    print("  - Edge Enhancement")
    print("  - Histogram Equalization")
    print("=" * 50)
    print("\nStarting server on http://localhost:5000")
    print("API endpoint: http://localhost:5000/api/analyze")
    print("\nPress CTRL+C to stop\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)

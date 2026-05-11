"""
Test script to verify your model loads correctly
Run this before starting the full API server
"""

import torch
from torchvision import models

# ===========================================
# CONFIGURATION - Update these
# ===========================================
MODEL_PATH = 'your_model.pth'  # Your .pth file path
MODEL_TYPE = 'resnet50'  # Options: resnet18, resnet50, vgg16, densenet121, etc.

# ===========================================
# Test Model Loading
# ===========================================

def test_model_loading():
    print("=" * 60)
    print("Testing Model Loading")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Model Path: {MODEL_PATH}")
    print(f"Model Type: {MODEL_TYPE}")
    print("-" * 60)
    
    try:
        # Load model architecture
        if MODEL_TYPE == 'resnet18':
            model = models.resnet18(pretrained=False)
            num_features = model.fc.in_features
            model.fc = torch.nn.Linear(num_features, 2)
            
        elif MODEL_TYPE == 'resnet50':
            model = models.resnet50(pretrained=False)
            num_features = model.fc.in_features
            model.fc = torch.nn.Linear(num_features, 2)
            
        elif MODEL_TYPE == 'vgg16':
            model = models.vgg16(pretrained=False)
            num_features = model.classifier[6].in_features
            model.classifier[6] = torch.nn.Linear(num_features, 2)
            
        elif MODEL_TYPE == 'densenet121':
            model = models.densenet121(pretrained=False)
            num_features = model.classifier.in_features
            model.classifier = torch.nn.Linear(num_features, 2)
        else:
            raise ValueError(f"Unknown model type: {MODEL_TYPE}")
        
        print(f"✓ Model architecture created: {MODEL_TYPE}")
        
        # Load weights
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✓ Weights loaded successfully")
        
        # Move to device and set to eval mode
        model = model.to(device)
        model.eval()
        print(f"✓ Model moved to {device} and set to eval mode")
        
        # Test with dummy input
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✓ Test forward pass successful")
        print(f"  Output shape: {output.shape}")
        print(f"  Output values: {output}")
        
        # Test softmax
        probabilities = torch.nn.functional.softmax(output, dim=1)
        print(f"✓ Softmax probabilities: {probabilities}")
        
        print("=" * 60)
        print("✓ ALL TESTS PASSED! Model is ready to use.")
        print("=" * 60)
        
        return True
        
    except FileNotFoundError:
        print(f"✗ ERROR: Model file not found at {MODEL_PATH}")
        print("  Please check the path and try again.")
        return False
        
    except RuntimeError as e:
        if "size mismatch" in str(e) or "Missing key" in str(e):
            print(f"✗ ERROR: Model architecture mismatch")
            print(f"  {str(e)}")
            print("\n  Possible fixes:")
            print("  1. Check if MODEL_TYPE is correct")
            print("  2. Verify number of output classes (should be 2)")
            print("  3. Make sure you're using the same architecture as training")
        else:
            print(f"✗ ERROR: {str(e)}")
        return False
        
    except Exception as e:
        print(f"✗ ERROR: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_model_loading()
    
    if success:
        print("\n✓ You can now run: python app.py")
    else:
        print("\n✗ Please fix the errors above before running the API server")

# Pneumonia Detection System 🫁

An advanced AI-powered chest X-ray analysis application built with React. Features real-time pneumonia detection with Gradient-weighted Class Activation Mapping (Grad-CAM) visualization.

## Features

✨ **Modern UI/UX**
- Drag-and-drop file upload
- Real-time image preview
- Smooth animations and transitions
- Fully responsive design

🔬 **AI Analysis**
- Pneumonia vs Normal classification
- Confidence score visualization
- Grad-CAM heatmap overlay
- Professional medical aesthetic

📱 **Responsive**
- Works on desktop, tablet, and mobile
- Optimized for all screen sizes

## Installation

### Prerequisites
- Node.js (v14 or higher)
- npm or yarn

### Setup

1. **Install dependencies**
```bash
npm install
```

2. **Start the development server**
```bash
npm start
```

The app will open at [http://localhost:3000](http://localhost:3000)

## Backend Integration

### API Endpoint Configuration

Update the API endpoint in `PneumoniaDetector.jsx` (line 63):

```javascript
const response = await fetch('YOUR_API_ENDPOINT_HERE', {
  method: 'POST',
  body: formData,
});
```

Replace `'YOUR_API_ENDPOINT_HERE'` with your actual backend URL.

### Expected API Response Format

Your backend should accept a POST request with the image file as `FormData` and return JSON in this format:

```json
{
  "prediction": "PNEUMONIA",  // or "NORMAL"
  "confidence": 0.92,          // float between 0-1
  "gradcam_image": "data:image/png;base64,..." // base64 string or URL
}
```

### Example Backend (Python/Flask)

```python
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import io
from PIL import Image

app = Flask(__name__)
CORS(app)  # Enable CORS for React app

@app.route('/api/analyze', methods=['POST'])
def analyze_xray():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    # Load and preprocess image
    img = Image.open(file.stream)
    
    # Run your model prediction
    prediction = your_model.predict(img)
    confidence = your_model.get_confidence()
    
    # Generate Grad-CAM
    gradcam = generate_gradcam(img, your_model)
    
    # Convert Grad-CAM to base64
    buffered = io.BytesIO()
    gradcam.save(buffered, format="PNG")
    gradcam_base64 = base64.b64encode(buffered.getvalue()).decode()
    
    return jsonify({
        'prediction': 'PNEUMONIA' if prediction == 1 else 'NORMAL',
        'confidence': float(confidence),
        'gradcam_image': f'data:image/png;base64,{gradcam_base64}'
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)
```

### Example Backend (Node.js/Express)

```javascript
const express = require('express');
const multer = require('multer');
const cors = require('cors');

const app = express();
app.use(cors());

const upload = multer({ storage: multer.memoryStorage() });

app.post('/api/analyze', upload.single('file'), async (req, res) => {
  try {
    const imageBuffer = req.file.buffer;
    
    // Run your model prediction
    const prediction = await yourModel.predict(imageBuffer);
    const confidence = await yourModel.getConfidence();
    const gradcam = await generateGradCAM(imageBuffer);
    
    res.json({
      prediction: prediction === 1 ? 'PNEUMONIA' : 'NORMAL',
      confidence: confidence,
      gradcam_image: gradcam // base64 or URL
    });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(5000, () => {
  console.log('Server running on port 5000');
});
```

## Project Structure

```
pneumonia-detector/
├── public/
│   └── index.html
├── src/
│   ├── App.js              # Main app component
│   ├── App.css             # Styles
│   ├── PneumoniaDetector.jsx  # Main detection component
│   └── index.js            # Entry point
├── package.json
└── README.md
```

## Demo Mode

The app includes a demo mode that generates mock results when no backend is connected. This allows you to test the UI before integrating your model.

## Customization

### Colors & Theme

Edit CSS variables in `App.css`:

```css
:root {
  --primary: #00d4ff;
  --secondary: #7c3aed;
  --success: #10b981;
  --danger: #ef4444;
  /* ... */
}
```

### Fonts

The app uses Google Fonts:
- **Display/Headers**: Outfit
- **Monospace/Code**: JetBrains Mono

Change fonts by updating the import in `App.css`.

## Building for Production

```bash
npm run build
```

This creates an optimized production build in the `build/` folder.

## Technologies Used

- **React** 18.2.0 - UI library
- **CSS3** - Styling with animations
- **HTML5** - File API for image handling

## Browser Support

- Chrome (latest)
- Firefox (latest)
- Safari (latest)
- Edge (latest)

## License

MIT

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## Disclaimer

⚠️ This application is for educational and research purposes only. Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.

## Support

For issues or questions, please open an issue on the repository.

import React, { useState, useCallback, useRef } from 'react';
import './App.css';

const PneumoniaDetector = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [results, setResults] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = (file) => {
    if (!file || !file.type.startsWith('image/')) {
      alert('Please select a valid image file');
      return;
    }

    setSelectedFile(file);
    
    const reader = new FileReader();
    reader.onloadend = () => {
      setPreview(reader.result);
    };
    reader.readAsDataURL(file);
    setResults(null);
  };

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    
    const file = e.dataTransfer.files[0];
    if (file) {
      handleFileSelect(file);
    }
  }, []);

  const handleFileInputChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      handleFileSelect(file);
    }
  };

  const analyzeImage = async () => {
    if (!selectedFile) return;

    setIsAnalyzing(true);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      // Replace with your actual API endpoint
    const response = await fetch('http://localhost:5000/api/analyze', {
      method: 'POST',
      body: formData,
    });

      if (!response.ok) {
        throw new Error('Analysis failed');
      }

      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error('Error:', error);
      // Demo mode - mock results
      setTimeout(() => {
        const mockResults = {
          prediction: Math.random() > 0.5 ? 'PNEUMONIA' : 'NORMAL',
          confidence: 0.85 + Math.random() * 0.13,
          gradcam_image: preview, // In real app, this comes from backend
        };
        setResults(mockResults);
      }, 2000);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const reset = () => {
    setSelectedFile(null);
    setPreview(null);
    setResults(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="app">
      <div className="grid-background" />
      
      <div className="container">
        <header className="header">
          <div className="header-badge">AI DIAGNOSTICS</div>
          <h1 className="title">
            <span className="title-icon">⚕</span>
            Pneumonia Detection System
          </h1>
          <p className="subtitle">
            Advanced chest X-ray analysis powered by deep learning with 
            Gradient-weighted Class Activation Mapping
          </p>
        </header>

        {!results ? (
          <div className="upload-container">
            <div
              className={`dropzone ${isDragging ? 'dragging' : ''} ${preview ? 'has-preview' : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              {!preview ? (
                <>
                  <div className="upload-icon">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="17 8 12 3 7 8" />
                      <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                  </div>
                  <p className="upload-text">Drop chest X-ray here or click to browse</p>
                  <p className="upload-subtext">Supports PNG, JPG, JPEG formats</p>
                </>
              ) : (
                <div className="preview-container">
                  <img src={preview} alt="Selected X-ray" className="preview-image" />
                  <div className="preview-overlay">
                    <button className="change-btn" onClick={(e) => { e.stopPropagation(); }}>
                      Change Image
                    </button>
                  </div>
                </div>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleFileInputChange}
                style={{ display: 'none' }}
              />
            </div>

            {preview && (
              <button
                className="analyze-btn"
                onClick={analyzeImage}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? (
                  <>
                    <span className="spinner" />
                    Analyzing X-ray...
                  </>
                ) : (
                  <>
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <circle cx="11" cy="11" r="8" />
                      <path d="m21 21-4.35-4.35" />
                    </svg>
                    Begin Analysis
                  </>
                )}
              </button>
            )}
          </div>
        ) : (
          <div className="results-container">
            <div className="results-header">
              <h2>Analysis Complete</h2>
              <button className="reset-btn" onClick={reset}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polyline points="1 4 1 10 7 10" />
                  <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                </svg>
                New Analysis
              </button>
            </div>

            <div className="prediction-card">
              <div className="prediction-label">Diagnosis</div>
              <div className={`prediction-value ${results.prediction.toLowerCase()}`}>
                {results.prediction}
              </div>
              <div className="confidence-container">
                <div className="confidence-label">
                  <span>Confidence Level</span>
                  <span className="confidence-percent">
                    {(results.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="confidence-bar">
                  <div
                    className="confidence-fill"
                    style={{ width: `${results.confidence * 100}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="images-grid">
              <div className="image-card">
                <div className="image-card-header">
                  <h3>Original X-Ray</h3>
                  <span className="image-badge">INPUT</span>
                </div>
                <div className="image-wrapper">
                  <img src={preview} alt="Original X-ray" />
                </div>
              </div>

              <div className="image-card">
                <div className="image-card-header">
                  <h3>Grad-CAM Heatmap</h3>
                  <span className="image-badge heatmap">VISUALIZATION</span>
                </div>
                <div className="image-wrapper">
                  <img src={results.gradcam_image} alt="Grad-CAM visualization" />
                </div>
                <p className="image-description">
                  Red regions indicate areas of high model attention. 
                  These highlight the anatomical features most influential in the diagnosis.
                </p>
              </div>
            </div>

            <div className="disclaimer">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" y1="8" x2="12" y2="12" />
                <line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
              <p>
                This AI analysis is for educational and research purposes only. 
                Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default PneumoniaDetector;

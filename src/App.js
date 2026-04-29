import React, { useState, useRef, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs';

function App() {
  const [model, setModel] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [predictions, setPredictions] = useState([]); 
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const imageRef = useRef();

  // --- 1. LOAD MODEL ---
  useEffect(() => {
    const loadModel = async () => {
      try {
        console.log("Loading model...");
        // Using loadGraphModel for better performance with MobileNetV3
        const loadedModel = await tf.loadGraphModel('/model/model.json');
        setModel(loadedModel);
        setLoading(false);
      } catch (err) {
        console.error("Model failed to load", err);
        setError("Failed to load AI model. Check if model.json is in public/model/");
        setLoading(false);
      }
    };
    loadModel();
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setPreviewUrl(URL.createObjectURL(file));
      setPredictions([]); 
    }
  };

  // --- 2. ANALYZE LOGIC ---
  const analyzeTea = async () => {
    if (!model || !imageRef.current) return;

    try {
      const tensor = tf.tidy(() => {
        const img = tf.browser.fromPixels(imageRef.current)
          .resizeBilinear([324, 324])
          .toFloat();
        // Normalization: Scales pixels from [0, 255] to [-1, 1]
        return img.div(127.5).sub(1).expandDims(0);
      });

      const output = await model.predict(tensor);
      const data = await output.data();
      
      const labels = ["TV1", "TV7", "TV20"];
      
      // Map probabilities and sort highest to lowest
      const results = labels.map((label, index) => ({
        name: label,
        probability: (data[index] * 100).toFixed(2)
      })).sort((a, b) => b.probability - a.probability);

      setPredictions(results);
      tensor.dispose();
      output.dispose();
    } catch (err) {
      console.error("Inference error", err);
    }
  };

  return (
    <div style={styles.container}>
      <h1 style={styles.title}>Tea Clone Identifier</h1>
      
      {loading ? (
        <div style={styles.status}>🧠 Loading AI Brain...</div>
      ) : error ? (
        <div style={styles.error}>{error}</div>
      ) : (
        <div style={styles.mainCard}>
          <input 
            type="file" 
            accept="image/*" 
            onChange={handleFileChange} 
            id="upload-button"
            style={{ display: 'none' }} 
          />
          <label htmlFor="upload-button" style={styles.uploadLabel}>
            {previewUrl ? "Change Image" : "Upload Tea Leaf"}
          </label>

          {previewUrl && (
            <div style={styles.previewSection}>
              <img 
                ref={imageRef} 
                src={previewUrl} 
                alt="Preview" 
                style={styles.image} 
              />
              <button onClick={analyzeTea} style={styles.analyzeBtn}>
                Analyze Clone
              </button>
            </div>
          )}

          {predictions.length > 0 && (
            <div style={styles.resultsContainer}>
              <h3 style={{ color: '#2e7d32', borderBottom: '1px solid #eee', paddingBottom: '10px' }}>
                Classification Scores
              </h3>
              {predictions.map((res, i) => (
                <div key={res.name} style={styles.resultRow}>
                  <div style={styles.resultInfo}>
                    <strong>{res.name}</strong>
                    <span>{res.probability}%</span>
                  </div>
                  <div style={styles.progressBg}>
                    <div style={{
                      ...styles.progressBar,
                      width: `${res.probability}%`,
                      backgroundColor: i === 0 ? '#2e7d32' : '#81c784'
                    }} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

const styles = {
  container: {
    fontFamily: 'system-ui, -apple-system, sans-serif',
    backgroundColor: '#f0f4f0',
    minHeight: '100vh',
    padding: '40px 20px',
    textAlign: 'center'
  },
  title: { color: '#1b5e20', fontWeight: '800' },
  status: { color: '#666' },
  error: { color: '#d32f2f', backgroundColor: '#ffebee', padding: '15px', borderRadius: '8px', display: 'inline-block' },
  mainCard: {
    backgroundColor: '#fff',
    maxWidth: '450px',
    margin: '0 auto',
    padding: '25px',
    borderRadius: '20px',
    boxShadow: '0 10px 30px rgba(0,0,0,0.1)'
  },
  uploadLabel: {
    padding: '12px 20px',
    backgroundColor: '#2e7d32',
    color: '#fff',
    borderRadius: '10px',
    cursor: 'pointer',
    fontWeight: '600',
    display: 'inline-block',
    transition: 'opacity 0.2s'
  },
  previewSection: { marginTop: '20px' },
  image: {
    width: '100%',
    borderRadius: '12px',
    marginBottom: '15px'
  },
  analyzeBtn: {
    width: '100%',
    padding: '14px',
    backgroundColor: '#1b5e20',
    color: '#fff',
    border: 'none',
    borderRadius: '10px',
    fontSize: '16px',
    fontWeight: '700',
    cursor: 'pointer'
  },
  resultsContainer: { marginTop: '25px', textAlign: 'left' },
  resultRow: { marginBottom: '15px' },
  resultInfo: { display: 'flex', justifyContent: 'space-between', marginBottom: '4px' },
  progressBg: {
    height: '8px',
    backgroundColor: '#e0e0e0',
    borderRadius: '4px',
    overflow: 'hidden'
  },
  progressBar: {
    height: '100%',
    transition: 'width 1s cubic-bezier(0.175, 0.885, 0.32, 1.275)'
  }
};

export default App;
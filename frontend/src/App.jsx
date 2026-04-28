import React, { useState, useRef, useEffect } from 'react';

const API_BASE_URL = 'http://localhost:8000/api';

function App() {
  const [modelLoading, setModelLoading] = useState(false);
  const [embeddingsDatabase, setEmbeddingsDatabase] = useState([]);
  const [searchImage, setSearchImage] = useState(null);
  const [searchPreview, setSearchPreview] = useState(null);
  const [searchResult, setSearchResult] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.95);
  const [databaseStats, setDatabaseStats] = useState({ total_images: 0, last_updated: null });
  const [backendStatus, setBackendStatus] = useState({ connected: false, message: 'Checking connection...' });
  
  const fileInputRef = useRef(null);
  const importFileRef = useRef(null);

  // Check backend connection and load database on mount
  useEffect(() => {
    checkBackendConnection();
    loadDatabaseStats();
    loadDatabaseList();
  }, []);

  const checkBackendConnection = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/health`);
      if (response.ok) {
        const data = await response.json();
        setBackendStatus({
          connected: true,
          message: `Connected - Model: ${data.model_loaded ? 'Loaded' : 'Loading...'}`
        });
      } else {
        throw new Error('Backend not responding');
      }
    } catch (error) {
      setBackendStatus({
        connected: false,
        message: 'Backend not running. Please start the FastAPI server on port 8000'
      });
    }
  };

  const loadDatabaseStats = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/stats`);
      if (response.ok) {
        const stats = await response.json();
        setDatabaseStats(stats);
      }
    } catch (error) {
      console.error('Failed to load stats:', error);
    }
  };

  const loadDatabaseList = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/database?include_embeddings=false`);
      if (response.ok) {
        const data = await response.json();
        setEmbeddingsDatabase(data.images || []);
      }
    } catch (error) {
      console.error('Failed to load database:', error);
    }
  };

  const addImageToDatabase = async (file) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('similarity_threshold', similarityThreshold.toString());

    try {
      const response = await fetch(`${API_BASE_URL}/add`, {
        method: 'POST',
        body: formData,
      });
      
      const result = await response.json();
      return result;
    } catch (error) {
      return { success: false, message: `Error: ${error.message}` };
    }
  };

  const searchSimilarImages = async (file) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('similarity_threshold', similarityThreshold.toString());
    formData.append('max_results', '5');

    try {
      const response = await fetch(`${API_BASE_URL}/search`, {
        method: 'POST',
        body: formData,
      });
      
      const result = await response.json();
      return result;
    } catch (error) {
      throw new Error(`Search failed: ${error.message}`);
    }
  };

  const handleAddImage = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith('image/')) {
      alert('Please select an image file');
      return;
    }

    setIsProcessing(true);
    setSearchResult(null);

    const result = await addImageToDatabase(file);
    
    if (result.success) {
      alert(result.message);
      await loadDatabaseList();
      await loadDatabaseStats();
      if (fileInputRef.current) fileInputRef.current.value = '';
    } else {
      alert(`Failed to add: ${result.message}`);
    }
    
    setIsProcessing(false);
  };

  const handleSearchImage = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith('image/')) {
      alert('Please select an image file');
      return;
    }

    setIsProcessing(true);
    setSearchImage(file);
    
    const previewUrl = URL.createObjectURL(file);
    setSearchPreview(previewUrl);
    
    try {
      const result = await searchSimilarImages(file);
      setSearchResult(result);
    } catch (err) {
      console.error('Search failed:', err);
      setSearchResult({
        found: false,
        message: `Search failed: ${err.message}`,
        similar_matches: []
      });
    } finally {
      setIsProcessing(false);
    }
  };

  const handleClearDatabase = async () => {
    if (window.confirm('⚠️ Are you sure you want to clear the entire image database? This action cannot be undone.')) {
      try {
        const response = await fetch(`${API_BASE_URL}/database/clear`, {
          method: 'DELETE',
        });
        
        if (response.ok) {
          setEmbeddingsDatabase([]);
          setSearchResult(null);
          await loadDatabaseStats();
          alert('Database cleared successfully');
        } else {
          alert('Failed to clear database');
        }
      } catch (error) {
        alert(`Error: ${error.message}`);
      }
    }
  };

  const handleExportDatabase = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/database/export`, {
        method: 'POST',
      });
      
      if (response.ok) {
        const data = await response.json();
        const dataStr = JSON.stringify(data.database, null, 2);
        const dataUri = 'data:application/json;charset=utf-8,'+ encodeURIComponent(dataStr);
        const exportFileDefaultName = `clip_embeddings_${new Date().toISOString().slice(0,19)}.json`;
        const linkElement = document.createElement('a');
        linkElement.setAttribute('href', dataUri);
        linkElement.setAttribute('download', exportFileDefaultName);
        linkElement.click();
      }
    } catch (error) {
      alert(`Export failed: ${error.message}`);
    }
  };

  const handleImportDatabase = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = async (e) => {
      try {
        const importedData = JSON.parse(e.target?.result);
        
        const importPayload = {
          embeddings: importedData.map(item => ({
            id: item.id,
            filename: item.filename,
            embedding: item.embedding || [],
            timestamp: item.timestamp || Date.now(),
            file_hash: item.file_hash || ''
          }))
        };
        
        const response = await fetch(`${API_BASE_URL}/database/import`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify(importPayload),
        });
        
        if (response.ok) {
          alert(`Successfully imported ${importedData.length} images`);
          await loadDatabaseList();
          await loadDatabaseStats();
        } else {
          alert('Failed to import database');
        }
      } catch (err) {
        alert('Failed to parse JSON file');
      }
    };
    reader.readAsText(file);
    event.target.value = '';
  };

  const handleDeleteImage = async (imageId, filename) => {
    if (window.confirm(`Delete "${filename}" from database?`)) {
      try {
        const response = await fetch(`${API_BASE_URL}/database/${imageId}`, {
          method: 'DELETE',
        });
        
        if (response.ok) {
          await loadDatabaseList();
          await loadDatabaseStats();
          alert('Image deleted successfully');
        } else {
          alert('Failed to delete image');
        }
      } catch (error) {
        alert(`Error: ${error.message}`);
      }
    }
  };

  return (
    <div style={{
      maxWidth: '1400px',
      margin: '0 auto',
      padding: '20px',
      fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    }}>
      <header style={{
        textAlign: 'center',
        marginBottom: '30px',
        padding: '20px',
        background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
        borderRadius: '20px',
        color: 'white',
        boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
      }}>
        <h1 style={{ margin: 0, fontSize: '2.5rem' }}>🔍 CLIP Vision Search</h1>
        <p style={{ margin: '10px 0 0', opacity: 0.9 }}>Exact image duplicate detection & similarity search using AI embeddings</p>
      </header>

      <div style={{
        background: backendStatus.connected ? '#e8f5e9' : '#ffebee',
        padding: '12px 20px',
        borderRadius: '12px',
        marginBottom: '20px',
        borderLeft: `4px solid ${backendStatus.connected ? '#4caf50' : '#f44336'}`,
      }}>
        <span>{backendStatus.connected ? '✅' : '❌'} {backendStatus.message}</span>
        {!backendStatus.connected && (
          <div style={{ marginTop: '8px', fontSize: '0.9rem' }}>
            Make sure to run: <code style={{ background: '#eee', padding: '2px 6px', borderRadius: '4px' }}>uvicorn main:app --reload --port 8000</code>
          </div>
        )}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px', marginBottom: '24px' }}>
        <div style={{
          background: 'white',
          borderRadius: '20px',
          padding: '24px',
          boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
        }}>
          <h2 style={{ marginTop: 0, color: '#333' }}>📤 Add Image to Database</h2>
          <p style={{ color: '#666', fontSize: '0.9rem' }}>Store image embedding for future duplicate detection</p>
          
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleAddImage}
            disabled={isProcessing || !backendStatus.connected}
            style={{
              display: 'block',
              width: '100%',
              padding: '12px',
              margin: '16px 0',
              border: '2px dashed #ccc',
              borderRadius: '12px',
              cursor: 'pointer',
            }}
          />
          
          {isProcessing && <div style={{ color: '#2196f3' }}>🔄 Processing image...</div>}
          
          <div style={{ marginTop: '16px', fontSize: '0.85rem', color: '#666' }}>
            <strong>📌 How it works:</strong> Images are sent to the backend where CLIP generates embeddings and checks for duplicates using cosine similarity.
          </div>
        </div>

        <div style={{
          background: 'white',
          borderRadius: '20px',
          padding: '24px',
          boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
        }}>
          <h2 style={{ marginTop: 0, color: '#333' }}>🔎 Search for Exact Match</h2>
          <p style={{ color: '#666', fontSize: '0.9rem' }}>Upload an image to check if it already exists in database</p>
          
          <input
            type="file"
            accept="image/*"
            onChange={handleSearchImage}
            disabled={isProcessing || !backendStatus.connected}
            style={{
              display: 'block',
              width: '100%',
              padding: '12px',
              margin: '16px 0',
              border: '2px dashed #ccc',
              borderRadius: '12px',
              cursor: 'pointer',
            }}
          />
          
          <div style={{ marginTop: '16px' }}>
            <label style={{ display: 'block', marginBottom: '8px', fontWeight: '500' }}>
              Similarity Threshold: {similarityThreshold}
            </label>
            <input
              type="range"
              min="0.7"
              max="1"
              step="0.01"
              value={similarityThreshold}
              onChange={(e) => setSimilarityThreshold(parseFloat(e.target.value))}
              style={{ width: '100%' }}
            />
            <div style={{ fontSize: '0.8rem', color: '#666', marginTop: '4px' }}>
              Higher threshold = stricter exact match (0.95+ recommended for exact duplicates)
            </div>
          </div>
        </div>
      </div>

      {searchPreview && searchResult && (
        <div style={{
          background: 'white',
          borderRadius: '20px',
          padding: '24px',
          marginBottom: '24px',
          boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
        }}>
          <h3>🔍 Search Results for:</h3>
          <div style={{ display: 'flex', gap: '20px', alignItems: 'flex-start', flexWrap: 'wrap' }}>
            <img src={searchPreview} alt="Search preview" style={{ maxWidth: '200px', maxHeight: '200px', borderRadius: '12px', objectFit: 'contain', border: '1px solid #ddd' }} />
            <div style={{ flex: 1 }}>
              <div style={{
                padding: '16px',
                borderRadius: '12px',
                background: searchResult.found ? '#e8f5e9' : '#fff3e0',
                marginBottom: '16px',
              }}>
                <strong>{searchResult.message || 'Processing...'}</strong>
                {searchResult.similarity_score && (
                  <div style={{ marginTop: '8px', fontSize: '0.9rem' }}>
                    Similarity score: {(searchResult.similarity_score * 100).toFixed(2)}%
                  </div>
                )}
              </div>
              
              {searchResult.exact_match && (
                <div style={{
                  background: '#c8e6c9',
                  padding: '12px',
                  borderRadius: '8px',
                  marginTop: '12px',
                }}>
                  <strong>✅ Exact Match Details:</strong><br />
                  Filename: {searchResult.exact_match.filename}<br />
                  Added: {new Date(searchResult.exact_match.timestamp * 1000).toLocaleString()}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {searchResult?.similar_matches && searchResult.similar_matches.length > 0 && (
        <div style={{
          background: 'white',
          borderRadius: '20px',
          padding: '24px',
          marginBottom: '24px',
          boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
        }}>
          <h3>🖼️ Similar Images in Database (Top {searchResult.similar_matches.length})</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: '16px', marginTop: '16px' }}>
            {searchResult.similar_matches.map((img) => (
              <div key={img.id} style={{
                padding: '12px',
                background: '#f5f5f5',
                borderRadius: '12px',
                textAlign: 'center',
              }}>
                <div style={{ fontSize: '48px' }}>🖼️</div>
                <div style={{ fontSize: '0.85rem', fontWeight: '500', marginTop: '8px', wordBreak: 'break-word' }}>{img.filename}</div>
                <div style={{ fontSize: '0.7rem', color: '#666' }}>ID: {img.id.slice(-8)}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div style={{
        background: 'white',
        borderRadius: '20px',
        padding: '24px',
        marginBottom: '24px',
        boxShadow: '0 4px 12px rgba(0,0,0,0.1)',
      }}>
        <h3>💾 Database Management ({databaseStats.total_images} images stored)</h3>
        
        <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', marginTop: '16px' }}>
          <button
            onClick={handleExportDatabase}
            disabled={embeddingsDatabase.length === 0}
            style={{
              padding: '10px 20px',
              background: '#2196f3',
              color: 'white',
              border: 'none',
              borderRadius: '8px',
              cursor: embeddingsDatabase.length === 0 ? 'not-allowed' : 'pointer',
              opacity: embeddingsDatabase.length === 0 ? 0.5 : 1,
            }}
          >
            📥 Export JSON
          </button>
          
          <label style={{
            padding: '10px 20px',
            background: '#4caf50',
            color: 'white',
            borderRadius: '8px',
            cursor: 'pointer',
            display: 'inline-block',
          }}>
            📂 Import JSON
            <input
              ref={importFileRef}
              type="file"
              accept=".json"
              onChange={handleImportDatabase}
              style={{ display: 'none' }}
            />
          </label>
          
          <button
            onClick={handleClearDatabase}
            style={{
              padding: '10px 20px',
              background: '#f44336',
              color: 'white',
              border: 'none',
              borderRadius: '8px',
              cursor: 'pointer',
            }}
          >
            🗑️ Clear Database
          </button>
        </div>
        
        <div style={{ marginTop: '20px', maxHeight: '300px', overflowY: 'auto', borderTop: '1px solid #eee', paddingTop: '16px' }}>
          <h4 style={{ margin: '0 0 12px 0' }}>Stored Images Preview:</h4>
          {embeddingsDatabase.length === 0 ? (
            <p style={{ color: '#999' }}>No images in database yet. Add some images using the panel above.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {embeddingsDatabase.slice().reverse().map((entry) => (
                <div key={entry.id} style={{
                  padding: '8px 12px',
                  background: '#f9f9f9',
                  borderRadius: '8px',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  fontSize: '0.9rem',
                }}>
                  <span>📷 <strong>{entry.filename}</strong> <span style={{ color: '#666', fontSize: '0.75rem' }}>({new Date(entry.timestamp * 1000).toLocaleString()})</span></span>
                  <button
                    onClick={() => handleDeleteImage(entry.id, entry.filename)}
                    style={{
                      padding: '4px 12px',
                      background: '#ff5722',
                      color: 'white',
                      border: 'none',
                      borderRadius: '6px',
                      cursor: 'pointer',
                      fontSize: '0.75rem',
                    }}
                  >
                    Delete
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div style={{
        textAlign: 'center',
        fontSize: '0.8rem',
        color: '#888',
        marginTop: '20px',
        padding: '16px',
        borderTop: '1px solid #ddd',
      }}>
        Powered by CLIP (Contrastive Language-Image Pre-training) • Backend: FastAPI + Transformers
      </div>
    </div>
  );
}

export default App;
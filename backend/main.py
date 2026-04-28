# main.py - FINAL WORKING VERSION
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import json
import os
import uuid
from datetime import datetime
import numpy as np
from PIL import Image
import io
import torch
from transformers import CLIPProcessor, CLIPModel
import hashlib
import traceback
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="CLIP Image Search API")

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data models
class AddImageResponse(BaseModel):
    success: bool
    message: str
    embedding_id: Optional[str] = None
    error_detail: Optional[str] = None

# Database file path
DB_FILE = "clip_embeddings_db.json"

# Global model variables
model = None
processor = None
device = None

def load_model():
    """Load CLIP model and processor"""
    global model, processor, device
    
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        # Load CLIP model
        logger.info("Loading CLIP model...")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model.to(device)
        model.eval()
        
        # Test the model with a dummy image
        logger.info("Testing model with dummy image...")
        dummy_image = Image.new('RGB', (224, 224), color='white')
        dummy_inputs = processor(images=dummy_image, return_tensors="pt")
        dummy_inputs = {k: v.to(device) for k, v in dummy_inputs.items()}
        
        with torch.no_grad():
            test_output = model.get_image_features(**dummy_inputs)
            
            # Extract tensor from output
            if hasattr(test_output, 'image_embeds'):
                test_features = test_output.image_embeds
                logger.info(f"Extracted image_embeds with shape: {test_features.shape}")
            elif hasattr(test_output, 'pooler_output'):
                test_features = test_output.pooler_output
                logger.info(f"Extracted pooler_output with shape: {test_features.shape}")
            elif isinstance(test_output, torch.Tensor):
                test_features = test_output
                logger.info(f"Got tensor directly with shape: {test_features.shape}")
            else:
                logger.warning(f"Unexpected output type: {type(test_output)}")
        
        logger.info("CLIP model loaded and tested successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.error(traceback.format_exc())
        return False

def load_database() -> List[Dict[str, Any]]:
    """Load embeddings database from JSON file"""
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
                else:
                    return []
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"Error loading database: {e}")
            return []
    return []

def save_database(embeddings: List[Dict[str, Any]]):
    """Save embeddings database to JSON file"""
    try:
        with open(DB_FILE, 'w') as f:
            json.dump(embeddings, f, indent=2)
        logger.info(f"Saved {len(embeddings)} embeddings to database")
        return True
    except IOError as e:
        logger.error(f"Error saving database: {e}")
        return False

def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    try:
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    except Exception as e:
        logger.error(f"Error calculating similarity: {e}")
        return 0.0

def generate_image_hash(image_bytes: bytes) -> str:
    """Generate SHA-256 hash of image for quick duplicate detection"""
    return hashlib.sha256(image_bytes).hexdigest()

def extract_embedding_from_output(output) -> torch.Tensor:
    """Extract the embedding tensor from model output"""
    if hasattr(output, 'image_embeds'):
        return output.image_embeds
    elif hasattr(output, 'pooler_output'):
        return output.pooler_output
    elif isinstance(output, torch.Tensor):
        return output
    elif isinstance(output, (list, tuple)) and len(output) > 0:
        return output[0]
    else:
        raise ValueError(f"Cannot extract embedding from {type(output)}")

def generate_embedding_sync(image_bytes: bytes) -> List[float]:
    """Generate CLIP embedding for an image"""
    global model, processor, device
    
    if model is None or processor is None:
        raise ValueError("Model not loaded")
    
    try:
        # Open image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        logger.info(f"Image opened successfully. Size: {image.size}")
        
        # Process image
        inputs = processor(images=image, return_tensors="pt")
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate embedding
        with torch.no_grad():
            output = model.get_image_features(**inputs)
            
            # Extract the actual tensor from the output
            image_features = extract_embedding_from_output(output)
            
            # Normalize the embedding
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Convert to list
            embedding = image_features.cpu().numpy()[0].tolist()
        
        logger.info(f"Generated embedding with {len(embedding)} dimensions")
        logger.info(f"Embedding sample (first 5 values): {embedding[:5]}")
        return embedding
        
    except Exception as e:
        logger.error(f"Error in generate_embedding_sync: {str(e)}")
        logger.error(traceback.format_exc())
        raise

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    success = load_model()
    if not success:
        logger.error("Failed to load model on startup")

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "CLIP Image Search API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device if device else "not initialized",
        "processor_ready": processor is not None
    }

@app.get("/api/stats")
async def get_stats():
    """Get database statistics"""
    try:
        embeddings = load_database()
        
        last_updated = None
        if embeddings:
            timestamps = [e.get('timestamp', 0) for e in embeddings]
            last_updated = max(timestamps)
        
        return {
            "total_images": len(embeddings),
            "last_updated": last_updated
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/add")
async def add_image(
    file: UploadFile = File(...),
    similarity_threshold: float = 0.95
):
    """
    Add an image to the database.
    Checks for duplicates before adding.
    """
    # Check if model is loaded
    if model is None or processor is None:
        logger.error("Model not loaded")
        return AddImageResponse(
            success=False,
            message="Model not loaded yet. Please wait.",
            error_detail="Model initialization in progress"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        return AddImageResponse(
            success=False,
            message="File must be an image",
            error_detail=f"Invalid content type: {file.content_type}"
        )
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        logger.info(f"Read image: {file.filename}, size: {len(image_bytes)} bytes")
        
        # Generate file hash for quick duplicate check
        file_hash = generate_image_hash(image_bytes)
        
        # Load existing database
        embeddings = load_database()
        
        # Check for exact duplicate by hash (fast check)
        for existing in embeddings:
            if existing.get('file_hash') == file_hash:
                return AddImageResponse(
                    success=False,
                    message=f"Image already exists as '{existing['filename']}' (identical file)",
                    embedding_id=existing['id']
                )
        
        # Generate embedding
        logger.info("Generating embedding...")
        embedding = generate_embedding_sync(image_bytes)
        
        # Check for similar images using cosine similarity
        similar_found = None
        highest_similarity = 0
        
        for existing in embeddings:
            similarity = cosine_similarity(embedding, existing['embedding'])
            if similarity >= similarity_threshold:
                similar_found = existing
                highest_similarity = similarity
                break
        
        if similar_found:
            return AddImageResponse(
                success=False,
                message=f"Similar image found: '{similar_found['filename']}' (similarity: {highest_similarity:.4f})",
                embedding_id=similar_found['id']
            )
        
        # Create new embedding entry
        new_entry = {
            "id": str(uuid.uuid4()),
            "filename": file.filename,
            "embedding": embedding,
            "timestamp": datetime.now().timestamp(),
            "file_hash": file_hash
        }
        
        # Add to database
        embeddings.append(new_entry)
        save_success = save_database(embeddings)
        
        if not save_success:
            return AddImageResponse(
                success=False,
                message="Failed to save to database",
                error_detail="Disk write error"
            )
        
        logger.info(f"Successfully added image: {file.filename}")
        return AddImageResponse(
            success=True,
            message=f"Image '{file.filename}' added successfully",
            embedding_id=new_entry['id']
        )
        
    except Exception as e:
        logger.error(f"Error in add_image: {str(e)}")
        logger.error(traceback.format_exc())
        return AddImageResponse(
            success=False,
            message=f"Error: {str(e)}",
            error_detail=traceback.format_exc()
        )

@app.post("/api/search")
async def search_image(
    file: UploadFile = File(...),
    similarity_threshold: float = 0.95,
    max_results: int = 5
):
    """Search for similar images in the database."""
    
    # Check if model is loaded
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Load database
        embeddings = load_database()
        
        if not embeddings:
            return {
                "found": False,
                "message": "Database is empty. Add some images first.",
                "similar_matches": []
            }
        
        # Generate embedding for search image
        search_embedding = generate_embedding_sync(image_bytes)
        
        # Calculate similarities with all stored images
        similarities = []
        for existing in embeddings:
            similarity = cosine_similarity(search_embedding, existing['embedding'])
            similarities.append({
                'id': existing['id'],
                'filename': existing['filename'],
                'timestamp': existing['timestamp'],
                'similarity': similarity
            })
        
        # Sort by similarity (highest first)
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        
        # Find exact match (similarity >= threshold)
        exact_match = None
        exact_similarity = None
        
        for item in similarities:
            if item['similarity'] >= similarity_threshold:
                exact_match = item
                exact_similarity = item['similarity']
                break
        
        # Get similar matches (excluding exact match if found)
        similar_matches = []
        for item in similarities:
            if len(similar_matches) >= max_results:
                break
            if exact_match and item['id'] == exact_match['id']:
                continue
            similar_matches.append({
                "id": item['id'],
                "filename": item['filename'],
                "timestamp": item['timestamp']
            })
        
        # Prepare response message
        if exact_match:
            message = f"✅ EXACT MATCH FOUND! Image '{exact_match['filename']}' (similarity: {exact_similarity:.4f})"
        elif similar_matches:
            message = f"⚠️ No exact match found. Showing {len(similar_matches)} similar images below."
        else:
            message = "❌ No exact match or similar images found. This image appears to be unique."
        
        return {
            "found": exact_match is not None,
            "exact_match": exact_match,
            "similar_matches": similar_matches,
            "similarity_score": exact_similarity,
            "message": message
        }
        
    except Exception as e:
        logger.error(f"Error in search_image: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/database")
async def get_database(include_embeddings: bool = False):
    """Get all images in the database."""
    try:
        embeddings = load_database()
        
        if not include_embeddings:
            # Return metadata only
            images = [
                {
                    "id": e['id'],
                    "filename": e['filename'],
                    "timestamp": e['timestamp'],
                    "file_hash": e.get('file_hash', '')
                }
                for e in embeddings
            ]
            return {"total": len(images), "images": images}
        else:
            return {"total": len(embeddings), "embeddings": embeddings}
    except Exception as e:
        logger.error(f"Error getting database: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/database/{image_id}")
async def delete_image(image_id: str):
    """Delete an image from the database by ID"""
    try:
        embeddings = load_database()
        
        original_length = len(embeddings)
        new_embeddings = [e for e in embeddings if e['id'] != image_id]
        
        if len(new_embeddings) == original_length:
            raise HTTPException(status_code=404, detail=f"Image with ID {image_id} not found")
        
        save_database(new_embeddings)
        
        return {"success": True, "message": f"Deleted image with ID {image_id}"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/database/clear")
async def clear_database():
    """Clear the entire database"""
    try:
        save_database([])
        return {"success": True, "message": "Database cleared successfully"}
    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/database/export")
async def export_database():
    """Export the entire database as JSON"""
    try:
        embeddings = load_database()
        
        export_data = []
        for e in embeddings:
            export_data.append({
                "id": e['id'],
                "filename": e['filename'],
                "timestamp": e['timestamp'],
                "file_hash": e.get('file_hash', '')
            })
        
        return {"database": export_data, "total": len(export_data)}
    except Exception as e:
        logger.error(f"Error exporting database: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/database/import")
async def import_database(data: dict):
    """Import a database backup."""
    try:
        if 'embeddings' not in data:
            raise HTTPException(status_code=400, detail="Invalid format. Expected {'embeddings': [...]}")
        
        embeddings = data['embeddings']
        
        if not isinstance(embeddings, list):
            raise HTTPException(status_code=400, detail="embeddings must be an array")
        
        for emb in embeddings:
            if not all(k in emb for k in ['id', 'filename', 'embedding', 'timestamp']):
                raise HTTPException(status_code=400, detail="Invalid embedding format")
        
        save_database(embeddings)
        
        return {"success": True, "message": f"Imported {len(embeddings)} images"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error importing database: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
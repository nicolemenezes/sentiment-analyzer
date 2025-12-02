"""
FastAPI Backend for Sentiment Analysis
File: main.py
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import torch
import warnings

# Suppress warnings for cleaner output on Windows
warnings.filterwarnings('ignore')
from transformers import BertTokenizer, BertForSequenceClassification
import uvicorn
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

# ⚠️ CHANGE THIS PATH TO YOUR MODEL FOLDER
MODEL_PATH = "./bert_sentiment_model"  # 👈 Change if your folder has different name

# Device configuration (Windows optimized)
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"🎮 GPU detected: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device('cpu')
    # Set number of threads for CPU on Windows
    torch.set_num_threads(4)  # Adjust based on your CPU cores

# ============================================================================
# LOAD MODEL AND TOKENIZER
# ============================================================================

print("="*60)
print("🚀 Starting Sentiment Analyzer Backend")
print("="*60)
print(f"Loading model from: {MODEL_PATH}")
print(f"Using device: {device}")

try:
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    
    # Load model
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    
    # Print model configuration for debugging
    print("Model configuration:")
    print(f"  Number of labels: {model.config.num_labels}")
    if hasattr(model.config, 'id2label'):
        print(f"  Label mapping: {model.config.id2label}")
    else:
        print("  Label mapping: Using default {0: 'neutral', 1: 'positive', 2: 'negative'}")
    
    print("✅ Model loaded successfully!")
    print("="*60 + "\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Make sure 'bert_sentiment_model' folder contains:")
    print("  - config.json")
    print("  - pytorch_model.bin (or model.safetensors)")
    print("  - tokenizer_config.json")
    print("  - vocab.txt")
    raise

# ============================================================================
# FASTAPI APP INITIALIZATION
# ============================================================================

app = FastAPI(
    title="Sentiment Analyzer API",
    description="AI-powered sentiment analysis using BERT",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# PYDANTIC MODELS (Request/Response schemas)
# ============================================================================

class TextInput(BaseModel):
    text: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "I love this product! It's amazing!"
            }
        }

class BatchTextInput(BaseModel):
    texts: List[str]
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "I love this!",
                    "This is terrible.",
                    "It's okay."
                ]
            }
        }

class SentimentResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]

class BatchSentimentResult(BaseModel):
    results: List[SentimentResult]
    total_analyzed: int

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str

# ============================================================================
# SENTIMENT PREDICTION FUNCTION
# ============================================================================

def predict_sentiment(text: str, max_length: int = 128) -> Dict:
    """
    Predict sentiment for a single text
    
    Args:
        text: Input text string
        max_length: Maximum sequence length
    
    Returns:
        Dictionary with sentiment, confidence, and probabilities
    """
    try:
        # Preprocess text (basic cleaning)
        text = str(text).strip()
        if not text:
            raise ValueError("Empty text provided")
        
        # Tokenize - EXACTLY like Colab inference
        encoded = tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Predict - EXACTLY like Colab inference
        model.eval()
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probs, dim=1)
        
        # CORRECT LABEL MAPPING (same as Colab training)
        # This matches: id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
        label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
        
        pred_idx = prediction.item()
        pred_label = label_map[pred_idx]
        probs_array = probs[0].cpu().numpy()
        
        return {
            'text': text,
            'sentiment': pred_label,
            'confidence': float(probs_array[pred_idx]),
            'probabilities': {
                'negative': float(probs_array[0]),
                'neutral': float(probs_array[1]),
                'positive': float(probs_array[2])
            }
        }
    except Exception as e:
        print(f"Prediction error: {str(e)}")  # Log for debugging
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", tags=["Root"])
async def root():
    """Welcome endpoint"""
    return {
        "message": "🎭 Sentiment Analyzer API",
        "status": "active",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict-batch",
            "docs": "/docs"
        }
    }

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check if the API and model are working"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }

@app.post("/predict", response_model=SentimentResult, tags=["Prediction"])
async def analyze_sentiment(input_data: TextInput):
    """
    Analyze sentiment of a single text
    
    - **text**: The text to analyze (required)
    
    Returns sentiment (positive/negative/neutral), confidence score, and probabilities
    """
    if not input_data.text or input_data.text.strip() == "":
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    result = predict_sentiment(input_data.text)
    return result

@app.post("/predict-batch", response_model=BatchSentimentResult, tags=["Prediction"])
async def analyze_batch_sentiment(input_data: BatchTextInput):
    """
    Analyze sentiment of multiple texts at once
    
    - **texts**: List of texts to analyze (required)
    
    Returns sentiment analysis for each text
    """
    if not input_data.texts or len(input_data.texts) == 0:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    
    results = []
    for text in input_data.texts:
        if text and text.strip():
            result = predict_sentiment(text)
            results.append(result)
    
    return {
        "results": results,
        "total_analyzed": len(results)
    }

@app.get("/debug-model", tags=["Debug"])
async def debug_model():
    """Get model configuration for debugging"""
    return {
        "num_labels": model.config.num_labels,
        "id2label": model.config.id2label if hasattr(model.config, 'id2label') else None,
        "label2id": model.config.label2id if hasattr(model.config, 'label2id') else None,
        "model_type": model.config.model_type,
        "device": str(device)
    }

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    print("\n🌐 Starting FastAPI server...")
    print("📍 API will be available at: http://localhost:8000")
    print("📚 API documentation at: http://localhost:8000/docs")
    print("🔄 Interactive docs at: http://localhost:8000/redoc")
    print("\nPress CTRL+C to stop the server\n")
    
    # Windows-specific: Use 127.0.0.1 instead of 0.0.0.0 for better compatibility
    uvicorn.run(
        "main:app",
        host="127.0.0.1",  # Changed for Windows
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info",
        access_log=False  # Disable access logs for cleaner output
    )
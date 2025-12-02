"""
Test your model locally to diagnose issues
Run this before starting the web app
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
import json

# Model path
MODEL_PATH = "./bert_sentiment_model"

print("="*60)
print("🔍 TESTING MODEL LOCALLY")
print("="*60)

# Test texts
test_texts = [
    "I hate this",
    "I love this",
    "It's okay",
    "This is terrible",
    "This is amazing"
]

try:
    # Load model and tokenizer
    print("\n1. Loading model...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    print("✅ Model loaded successfully")
    
    # Check model config
    print("\n2. Model Configuration:")
    print(f"   Number of labels: {model.config.num_labels}")
    
    # Load config.json directly
    try:
        with open(f"{MODEL_PATH}/config.json", 'r') as f:
            config = json.load(f)
        print(f"   id2label from config.json: {config.get('id2label', 'Not found')}")
        print(f"   label2id from config.json: {config.get('label2id', 'Not found')}")
    except Exception as e:
        print(f"   Could not read config.json: {e}")
    
    if hasattr(model.config, 'id2label'):
        print(f"   id2label from model: {model.config.id2label}")
    else:
        print("   id2label: Not set (will use default)")
    
    # Test predictions
    print("\n3. Testing Predictions:")
    print("-"*60)
    
    for text in test_texts:
        # Tokenize
        encoded = tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1)
        
        # Get label
        pred_idx = prediction.item()
        probs = probabilities[0].cpu().numpy()
        
        # Try different label mappings
        if hasattr(model.config, 'id2label'):
            label_map = model.config.id2label
        else:
            label_map = {0: 'neutral', 1: 'positive', 2: 'negative'}
        
        pred_label = label_map.get(pred_idx, f'label_{pred_idx}')
        
        print(f"\nText: '{text}'")
        print(f"  Predicted: {pred_label} (index: {pred_idx})")
        print(f"  Confidence: {probs[pred_idx]:.2%}")
        print(f"  All probabilities:")
        for idx in range(len(probs)):
            label = label_map.get(idx, f'label_{idx}')
            print(f"    {label}: {probs[idx]:.2%}")
    
    print("\n" + "="*60)
    print("✅ LOCAL TEST COMPLETED")
    print("="*60)
    
    # Recommendations
    print("\n📝 RECOMMENDATIONS:")
    
    # Check if predictions make sense
    print("\nCheck the predictions above:")
    print("  - 'I hate this' should be NEGATIVE")
    print("  - 'I love this' should be POSITIVE")
    print("  - 'It's okay' should be NEUTRAL")
    
    if hasattr(model.config, 'id2label'):
        print(f"\n✅ Your model has label mapping: {model.config.id2label}")
        print("   This is GOOD - the backend will use this mapping")
    else:
        print("\n⚠️  Your model doesn't have id2label in config")
        print("   Using default: {0: 'neutral', 1: 'positive', 2: 'negative'}")
        print("   If predictions are wrong, you may need to update config.json")
    
    print("\n" + "="*60)
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    print("\nPlease check:")
    print("1. Model folder exists: bert_sentiment_model/")
    print("2. All required files are present")
    print("3. Virtual environment is activated")
    
    import traceback
    traceback.print_exc()

print("\nPress Enter to exit...")
input()
"""
Gradio Frontend for Sentiment Analysis
File: app.py
"""

import gradio as gr
import requests
import json
from typing import Dict, Tuple

# ============================================================================
# CONFIGURATION
# ============================================================================

# FastAPI backend URL
API_URL = "http://localhost:8000"  # Change if your backend runs on different port

# Color scheme for sentiments
SENTIMENT_COLORS = {
    'positive': '#10b981',  # Green
    'negative': '#ef4444',  # Red
    'neutral': '#6b7280'    # Gray
}

SENTIMENT_EMOJIS = {
    'positive': '😊',
    'negative': '😞',
    'neutral': '😐'
}

# ============================================================================
# API FUNCTIONS
# ============================================================================

def check_api_health():
    """Check if backend API is available"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def analyze_text(text: str) -> Tuple[str, str, Dict]:
    """
    Send text to backend API and get sentiment analysis
    
    Args:
        text: Input text to analyze
    
    Returns:
        Tuple of (sentiment_html, confidence_html, probabilities_dict)
    """
    if not text or text.strip() == "":
        return (
            "<p style='color: #ef4444;'>⚠️ Please enter some text to analyze</p>",
            "",
            None
        )
    
    # Check if API is available
    if not check_api_health():
        return (
            "<p style='color: #ef4444;'>❌ Backend API is not running. Please start the FastAPI server first.</p>",
            "",
            None
        )
    
    try:
        # Call API
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            
            sentiment = result['sentiment']
            confidence = result['confidence']
            probabilities = result['probabilities']
            
            # Format sentiment display
            color = SENTIMENT_COLORS.get(sentiment, '#6b7280')
            emoji = SENTIMENT_EMOJIS.get(sentiment, '🤔')
            
            sentiment_html = f"""
            <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, {color}22 0%, {color}11 100%); border-radius: 15px; margin: 10px 0;'>
                <div style='font-size: 48px; margin-bottom: 10px;'>{emoji}</div>
                <div style='font-size: 32px; font-weight: bold; color: {color}; text-transform: uppercase; margin-bottom: 5px;'>
                    {sentiment}
                </div>
                <div style='font-size: 18px; color: #64748b;'>
                    Confidence: {confidence:.1%}
                </div>
            </div>
            """
            
            # Format confidence bar
            confidence_html = f"""
            <div style='margin: 20px 0;'>
                <div style='background: #f1f5f9; border-radius: 10px; padding: 3px;'>
                    <div style='background: linear-gradient(90deg, {color} 0%, {color}88 100%); 
                               width: {confidence*100}%; 
                               height: 25px; 
                               border-radius: 8px; 
                               transition: width 0.5s ease;
                               display: flex;
                               align-items: center;
                               justify-content: center;
                               color: white;
                               font-weight: bold;'>
                        {confidence:.1%}
                    </div>
                </div>
            </div>
            """
            
            return sentiment_html, confidence_html, probabilities
        else:
            error_msg = response.json().get('detail', 'Unknown error')
            return (
                f"<p style='color: #ef4444;'>❌ Error: {error_msg}</p>",
                "",
                None
            )
    
    except requests.exceptions.Timeout:
        return (
            "<p style='color: #ef4444;'>⏱️ Request timeout. The server took too long to respond.</p>",
            "",
            None
        )
    except requests.exceptions.ConnectionError:
        return (
            "<p style='color: #ef4444;'>🔌 Connection error. Make sure the backend server is running.</p>",
            "",
            None
        )
    except Exception as e:
        return (
            f"<p style='color: #ef4444;'>❌ Unexpected error: {str(e)}</p>",
            "",
            None
        )

def analyze_batch(text: str) -> str:
    """
    Analyze multiple lines of text
    
    Args:
        text: Multiple lines of text (one per line)
    
    Returns:
        HTML formatted results
    """
    if not text or text.strip() == "":
        return "<p style='color: #ef4444;'>⚠️ Please enter some text to analyze</p>"
    
    if not check_api_health():
        return "<p style='color: #ef4444;'>❌ Backend API is not running. Please start the FastAPI server first.</p>"
    
    # Split text into lines
    texts = [line.strip() for line in text.split('\n') if line.strip()]
    
    if not texts:
        return "<p style='color: #ef4444;'>⚠️ No valid text found</p>"
    
    try:
        response = requests.post(
            f"{API_URL}/predict-batch",
            json={"texts": texts},
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            results = data['results']
            
            html = "<div style='max-height: 600px; overflow-y: auto;'>"
            
            for i, result in enumerate(results, 1):
                sentiment = result['sentiment']
                confidence = result['confidence']
                text = result['text']
                color = SENTIMENT_COLORS.get(sentiment, '#6b7280')
                emoji = SENTIMENT_EMOJIS.get(sentiment, '🤔')
                
                html += f"""
                <div style='background: white; border-left: 4px solid {color}; padding: 15px; margin: 10px 0; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                    <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;'>
                        <span style='font-weight: bold; color: #1e293b;'>#{i}</span>
                        <span style='font-size: 20px;'>{emoji}</span>
                    </div>
                    <div style='color: #475569; margin-bottom: 10px; font-style: italic;'>"{text}"</div>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <span style='color: {color}; font-weight: bold; text-transform: uppercase;'>{sentiment}</span>
                        <span style='color: #64748b;'>{confidence:.1%}</span>
                    </div>
                </div>
                """
            
            html += "</div>"
            return html
        else:
            error_msg = response.json().get('detail', 'Unknown error')
            return f"<p style='color: #ef4444;'>❌ Error: {error_msg}</p>"
    
    except Exception as e:
        return f"<p style='color: #ef4444;'>❌ Error: {str(e)}</p>"

# ============================================================================
# GRADIO INTERFACE
# ============================================================================

# Custom CSS
custom_css = """
.gradio-container {
    font-family: 'Inter', sans-serif;
}

.main-header {
    text-align: center;
    padding: 30px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 15px;
    margin-bottom: 30px;
}

.tab-nav {
    background: #f8fafc;
    border-radius: 10px;
}

footer {
    text-align: center;
    margin-top: 30px;
    color: #64748b;
}
"""

# Create Gradio interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(), title="SentiMind Analyzer") as demo:
    
    # Header
    gr.HTML("""
        <div class='main-header'>
            <h1 style='margin: 0; font-size: 48px; font-weight: 800;'>🎭 SentiMind</h1>
            <p style='margin: 10px 0 0 0; font-size: 18px; opacity: 0.95;'>
                AI-Powered Sentiment Analyzer
            </p>
            <p style='margin: 5px 0 0 0; font-size: 14px; opacity: 0.8;'>
                Analyze emotions and sentiments in text using advanced BERT technology
            </p>
        </div>
    """)
    
    # Status indicator
    with gr.Row():
        status = gr.HTML(
            value="<div style='text-align: center; padding: 10px; background: #dbeafe; color: #1e40af; border-radius: 8px;'>⚡ Checking API status...</div>"
        )
    
    # Tabs
    with gr.Tabs():
        # Single Text Analysis Tab
        with gr.Tab("📝 Single Text Analysis"):
            gr.Markdown("""
                ### Analyze Individual Text
                Enter any text below to analyze its sentiment. The AI will detect whether it's **positive**, **negative**, or **neutral**.
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    input_text = gr.Textbox(
                        label="Enter your text",
                        placeholder="Type or paste your text here... (e.g., 'I absolutely love this product!')",
                        lines=5,
                        max_lines=10
                    )
                    
                    with gr.Row():
                        analyze_btn = gr.Button("🔍 Analyze Sentiment", variant="primary", size="lg")
                        clear_btn = gr.Button("🗑️ Clear", size="lg")
                    
                    # Example texts
                    gr.Examples(
                        examples=[
                            ["I absolutely love this product! It exceeded all my expectations!"],
                            ["This is the worst experience I've ever had. Completely disappointed."],
                            ["It's okay, nothing special. Just average quality."],
                            ["The customer service was fantastic and very helpful!"],
                            ["I'm not sure how I feel about this. It's complicated."]
                        ],
                        inputs=input_text,
                        label="Try these examples:"
                    )
                
                with gr.Column(scale=1):
                    sentiment_output = gr.HTML(label="Sentiment Result")
                    confidence_output = gr.HTML(label="Confidence Level")
                    
                    with gr.Accordion("📊 Detailed Probabilities", open=True):
                        probabilities_output = gr.Label(
                            label="Probability Distribution",
                            num_top_classes=3
                        )
        
        # Batch Analysis Tab
        with gr.Tab("📚 Batch Analysis"):
            gr.Markdown("""
                ### Analyze Multiple Texts
                Enter multiple texts (one per line) to analyze them all at once.
            """)
            
            batch_input = gr.Textbox(
                label="Enter multiple texts (one per line)",
                placeholder="Line 1: First text to analyze\nLine 2: Second text to analyze\nLine 3: Third text to analyze\n...",
                lines=10,
                max_lines=20
            )
            
            with gr.Row():
                batch_analyze_btn = gr.Button("🔍 Analyze All", variant="primary", size="lg")
                batch_clear_btn = gr.Button("🗑️ Clear", size="lg")
            
            batch_output = gr.HTML(label="Batch Results")
            
            # Batch examples
            gr.Examples(
                examples=[
                    ["I love this!\nThis is terrible.\nIt's okay, nothing special."],
                    ["Amazing product, highly recommend!\nWorst purchase ever.\nPretty average experience."]
                ],
                inputs=batch_input,
                label="Try batch examples:"
            )
        
        # About Tab
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
                # About SentiMind Analyzer
                
                ## 🤖 What is this?
                SentiMind is an AI-powered sentiment analysis tool that uses a fine-tuned BERT model to detect emotions in text.
                
                ## 🎯 How does it work?
                1. **Input**: You provide text (reviews, comments, feedback, etc.)
                2. **Processing**: The BERT model analyzes the semantic meaning
                3. **Output**: You get sentiment classification with confidence scores
                
                ## 📊 Sentiment Categories
                - 😊 **Positive**: Happy, satisfied, enthusiastic content
                - 😞 **Negative**: Unhappy, disappointed, critical content
                - 😐 **Neutral**: Objective, balanced, or mixed content
                
                ## 🔧 Technical Details
                - **Model**: BERT (Bidirectional Encoder Representations from Transformers)
                - **Framework**: PyTorch + Transformers
                - **Backend**: FastAPI
                - **Frontend**: Gradio
                
                ## 💡 Use Cases
                - Customer review analysis
                - Social media monitoring
                - Feedback classification
                - Brand sentiment tracking
                - Content moderation
                
                ## 👨‍💻 Developer
                Built with ❤️ using cutting-edge NLP technology
                
                ---
                
                **Version**: 1.0.0  
                **Last Updated**: 2024
            """)
    
    # Footer
    gr.HTML("""
        <footer>
            <p style='font-size: 14px;'>
                Powered by <strong>BERT</strong> • Built with <strong>FastAPI</strong> & <strong>Gradio</strong>
            </p>
            <p style='font-size: 12px; color: #94a3b8;'>
                © 2025 SentiMind Analyzer. All rights reserved.
            </p>
        </footer>
    """)
    
    # Event handlers
    analyze_btn.click(
        fn=analyze_text,
        inputs=[input_text],
        outputs=[sentiment_output, confidence_output, probabilities_output]
    )
    
    clear_btn.click(
        fn=lambda: ("", "", "", None),
        outputs=[input_text, sentiment_output, confidence_output, probabilities_output]
    )
    
    batch_analyze_btn.click(
        fn=analyze_batch,
        inputs=[batch_input],
        outputs=[batch_output]
    )
    
    batch_clear_btn.click(
        fn=lambda: ("", ""),
        outputs=[batch_input, batch_output]
    )
    
    # Check API status on load
    def update_status():
        if check_api_health():
            return "<div style='text-align: center; padding: 10px; background: #dcfce7; color: #166534; border-radius: 8px;'>✅ API Connected</div>"
        else:
            return "<div style='text-align: center; padding: 10px; background: #fee2e2; color: #991b1b; border-radius: 8px;'>❌ API Not Connected - Start backend server</div>"
    
    demo.load(fn=update_status, outputs=[status])

# ============================================================================
# LAUNCH APPLICATION
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("🎭 SentiMind Analyzer - Frontend")
    print("="*60)
    print("Starting Gradio interface...")
    print(f"API Backend: {API_URL}")
    print("\nMake sure FastAPI backend is running on {API_URL}")
    print("="*60 + "\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to create public link
        show_error=True
    )
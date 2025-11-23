import streamlit as st
from transformers import pipeline
import torch
import tempfile
import os

# Page configuration for better performance
st.set_page_config(
    page_title="AI Translator Pro",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Simple CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .stats-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: center;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem;
    }
    .translation-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Optimized language models - Only 10 total
LANGUAGE_MODELS = {
    # Indian Languages (5)
    "English to Hindi": ("Helsinki-NLP/opus-mt-en-hi", "translation"),
    "Hindi to English": ("Helsinki-NLP/opus-mt-hi-en", "translation"),
    "English to Marathi": ("Helsinki-NLP/opus-mt-en-mr", "translation"),
    "Marathi to English": ("Helsinki-NLP/opus-mt-mr-en", "translation"),
    "English to Gujarati": ("Helsinki-NLP/opus-mt-en-gu", "translation"),
    "Gujarati to English": ("Helsinki-NLP/opus-mt-gu-en", "translation"),
    "English to Bengali": ("Helsinki-NLP/opus-mt-en-bn", "translation"),
    "Bengali to English": ("Helsinki-NLP/opus-mt-bn-en", "translation"),
    "English to Tamil": ("Helsinki-NLP/opus-mt-en-ta", "translation"),
    "Tamil to English": ("Helsinki-NLP/opus-mt-ta-en", "translation"),
    
    # International Languages (5)
    "English to Spanish": ("Helsinki-NLP/opus-mt-en-es", "translation"),
    "Spanish to English": ("Helsinki-NLP/opus-mt-es-en", "translation"),
    "English to French": ("Helsinki-NLP/opus-mt-en-fr", "translation"),
    "French to English": ("Helsinki-NLP/opus-mt-fr-en", "translation"),
    "English to German": ("Helsinki-NLP/opus-mt-en-de", "translation"),
    "German to English": ("Helsinki-NLP/opus-mt-de-en", "translation"),
    "English to Chinese": ("Helsinki-NLP/opus-mt-en-zh", "translation"),
    "Chinese to English": ("Helsinki-NLP/opus-mt-zh-en", "translation"),
    "English to Japanese": ("Helsinki-NLP/opus-mt-en-ja", "translation"),
    "Japanese to English": ("Helsinki-NLP/opus-mt-ja-en", "translation")
}

# Cache models for better performance
@st.cache_resource(show_spinner=False)
def load_translation_model(model_name, task):
    """Load translation model with optimized settings"""
    try:
        model = pipeline(task, model=model_name, device=-1)  # Force CPU for stability
        return model
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

def main():
    # Header Section
    st.markdown('<h1 class="main-header">🌍 AI Translator Pro</h1>', unsafe_allow_html=True)
    st.markdown("### Fast & Accurate Language Translation")
    
    # Simple stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.metric("Total Languages", "10")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.metric("Indian Languages", "5")
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.metric("Translation Pairs", "20")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📥 Input")
        
        # Simple translation selection
        translation_option = st.selectbox(
            "Select Translation Direction:",
            list(LANGUAGE_MODELS.keys())
        )
        
        # Text input
        input_text = st.text_area(
            "Enter text to translate:",
            height=120,
            placeholder="Type your text here...",
            key="input_text"
        )
        
        # File upload for text files only (faster)
        uploaded_file = st.file_uploader(
            "Or upload TXT file:",
            type=['txt'],
            help="Upload .txt files for translation"
        )
        
        if uploaded_file is not None:
            try:
                input_text = uploaded_file.read().decode("utf-8")
                st.text_area("Extracted Text:", value=input_text, height=100, key="extracted")
            except:
                st.error("Error reading file")

    with col2:
        st.markdown("### 📤 Output")
        
        translate_btn = st.button("🚀 Translate", type="primary", use_container_width=True)
        
        if translate_btn:
            if not input_text.strip():
                st.warning("Please enter text to translate")
            else:
                with st.spinner("Translating..."):
                    model_name, task = LANGUAGE_MODELS[translation_option]
                    translator = load_translation_model(model_name, task)
                    
                    if translator is not None:
                        try:
                            # Optimized for speed - process in one go for shorter texts
                            if len(input_text) > 1000:
                                # For long texts, show progress
                                chunks = [input_text[i:i+400] for i in range(0, len(input_text), 400)]
                                translated_chunks = []
                                
                                progress_bar = st.progress(0)
                                for i, chunk in enumerate(chunks):
                                    result = translator(chunk)
                                    if isinstance(result, list) and len(result) > 0:
                                        translated_chunks.append(result[0]['translation_text'])
                                    progress_bar.progress((i + 1) / len(chunks))
                                
                                translated_text = " ".join(translated_chunks)
                            else:
                                # Fast path for short texts
                                result = translator(input_text)
                                if isinstance(result, list) and len(result) > 0:
                                    translated_text = result[0]['translation_text']
                                else:
                                    translated_text = str(result)
                            
                            # Display result
                            st.markdown("**Translation Result:**")
                            st.markdown('<div class="translation-box">', unsafe_allow_html=True)
                            st.success(translated_text)
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Copy-friendly version
                            st.code(translated_text, language='text')
                            
                        except Exception as e:
                            st.error(f"Translation failed: {str(e)}")
                    else:
                        st.error("Translation service unavailable")

    # Translation History (Simple)
    st.markdown("---")
    st.markdown("### 📊 Recent Translations")
    
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    # Add to history after successful translation
    if translate_btn and input_text.strip() and 'translated_text' in locals():
        st.session_state.history.append({
            'from': translation_option.split(" to ")[0],
            'to': translation_option.split(" to ")[1],
            'input': input_text[:50] + "..." if len(input_text) > 50 else input_text,
            'output': translated_text[:50] + "..." if len(translated_text) > 50 else translated_text
        })
    
    # Keep only last 5 entries
    if len(st.session_state.history) > 5:
        st.session_state.history = st.session_state.history[-5:]
    
    if st.session_state.history:
        for i, item in enumerate(reversed(st.session_state.history)):
            st.text(f"{i+1}. {item['from']} → {item['to']}: {item['input']}")
    else:
        st.info("No translations yet. Translate something to see history here.")
    
    # Clear history button
    if st.session_state.history and st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

if __name__ == "__main__":
    main()
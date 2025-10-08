import streamlit as st
import pandas as pd
import pickle # Used to load your trained model
import re

# We commented out the unused nltk imports to clean up the code
# from nltk.corpus import stopwords
# from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# --- 1. Load Pre-trained Components ---

# IMPORTANT: The @st.cache_resource decorator ensures the large model files are loaded only once.
@st.cache_resource
def load_model_components():
    # Load the trained ML model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Load the TF-IDF Vectorizer
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    return model, vectorizer

# --- 2. Misinformation Analysis Function (ROBUST AND CORRECTED) ---

def analyze_article(text, ml_model, ml_vectorizer):
    # Step 1: Pre-process the text (match the simple lowercasing from training)
    processed_text = text.lower()
    
    # Step 2: Vectorize the input text
    # The input must be a list of strings
    vectorized_text = ml_vectorizer.transform([processed_text])
    
    # Step 3: Get the predicted label
    # The model was trained on strings ('real', 'fake') so it predicts the string directly.
    # The [0] extracts the string from the resulting array (e.g., 'real' from ['real']).
    predicted_label = ml_model.predict(vectorized_text)[0]
    
    # Step 4: Determine credibility based on the predicted label string
    is_real = (predicted_label == 'real')
    
    # Generate the Credibility Score
    credibility_score = 100 if is_real else 25 # High score for 'Real', low for 'Fake'
    
    # Step 5: Format the report
    summary = f"**Prediction:** {'REAL NEWS' if is_real else 'FAKE NEWS'}.\n\n"
    summary += "--- \n\n"
    summary += f"**Credibility Score:** {credibility_score}/100\n\n"
    summary += "**Summary:** This is where the AI would provide a concise, neutral summary of the article's core facts, but the current simple model only offers classification."
    
    return credibility_score, summary

# --- 3. Streamlit UI (Main Function) ---

def main():
    st.set_page_config(page_title="Credibility Analyzer", layout="wide")
    st.title("📰 AI Credibility Analyzer")
    st.subheader("Analyze articles and get a trustworthy summary.")
    
    # Load components (cached for fast performance)
    try:
        model, vectorizer = load_model_components()
    except Exception as e:
        st.error(f"Error loading model components. Ensure 'model.pkl' and 'vectorizer.pkl' are present in the same directory as this script. Error: {e}")
        return

    # User Input Area
    input_text = st.text_area("Paste your news article text here:", height=300)
    
    # Check if button is clicked AND text is present
    if st.button("Analyze & Summarize", type="primary") and input_text:
        with st.spinner('Analyzing credibility and summarizing...'):
            score, report = analyze_article(input_text, model, vectorizer)
            
            # Display Results
            st.markdown("---")
            st.header("Analysis Results")
            
            # Conditional styling based on score
            if score > 60:
                st.success(f"✅ High Credibility - Score: {score}/100")
            else:
                st.warning(f"⚠️ Low Credibility - Score: {score}/100")
            
            # Display the Summary/Report
            st.markdown(report)

if __name__ == "__main__":
    main()
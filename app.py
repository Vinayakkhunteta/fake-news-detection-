import streamlit as st
import joblib
import time

# Load model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Streamlit Page Config
st.set_page_config(page_title="Fake News Detector 📰", page_icon="🧠", layout="centered")

# Custom CSS Styling
st.markdown("""
    <style>
        body {
            background-color: #f5f7fa;
        }
        .stTextArea textarea {
            border-radius: 12px;
            border: 1px solid #ddd;
            font-size: 16px;
            padding: 15px;
            background-color: black;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border-radius: 8px;
            height: 45px;
            width: 160px;
            font-size: 16px;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #45a049;
            transform: scale(1.05);
        }
        .title {
            text-align: center;
            font-size: 40px;
            color: #222;
            font-weight: bold;
            margin-bottom: 0;
        }
        .sub {
            text-align: center;
            font-size: 18px;
            color: #555;
            margin-bottom: 30px;
        }
        .result-box {
            border-radius: 12px;
            padding: 20px;
            margin-top: 25px;
            text-align: center;
            font-size: 20px;
            font-weight: bold;
        }
        .real {
            background-color: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        .fake {
            background-color: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
    </style>
""", unsafe_allow_html=True)

# Title Section
st.markdown("<h1 class='title'>🧠 Fake News Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub'>An AI-based system to detect whether a news article is Real or Fake</p>", unsafe_allow_html=True)

# Text Input Area
news_input = st.text_area("📰 Enter the news content below:", height=200, placeholder="Type or paste news text here...")

# Button
if st.button("🔍 Check News Authenticity"):
    if news_input.strip() == "":
        st.warning("⚠️ Please enter some news content to analyze.")
    else:
        with st.spinner("Analyzing the news... Please wait ⏳"):
            time.sleep(1.5)
            vectorized_text = vectorizer.transform([news_input])
            prediction = model.predict(vectorized_text)[0]

        if prediction == 1:
            st.markdown(
                "<div class='result-box real'>✅ This news appears to be <b>REAL</b>! 🗞️</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<div class='result-box fake'>🚨 This news seems to be <b>FAKE</b>! ❌</div>",
                unsafe_allow_html=True
            )

# Info Section
with st.expander("ℹ️ About this Project"):
    st.write("""
        **Fake News Detection System** uses **Natural Language Processing (NLP)** and **Machine Learning (Logistic Regression)** 
        to classify news as *Real* or *Fake* based on textual content.

        - Model: Logistic Regression  
        - Vectorization: TF-IDF (Term Frequency – Inverse Document Frequency)  
        - Accuracy: Around 90% (depending on dataset quality)  
        - Tools Used: Python, Scikit-learn, Streamlit, Pandas, NLTK  

        📘 *Developed by Vinayak Khunteta*
    """)

# Footer
st.markdown("<br><hr><center>© 2025 Fake News Detector | Built with ❤️ using Streamlit</center>", unsafe_allow_html=True)

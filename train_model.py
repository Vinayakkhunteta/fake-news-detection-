import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 🧩 Download NLTK stopwords
nltk.download('stopwords')

# ✅ Load dataset safely
print("📥 Loading dataset...")
data = pd.read_csv("FA-KES-Dataset.csv", encoding='latin1')

# ✅ Display dataset structure
print("\n✅ Columns in dataset:", list(data.columns))

# Normalize column names (lowercase, no spaces)
data.columns = [col.strip().lower() for col in data.columns]

# ✅ Try to detect text & label columns automatically
text_col = None
label_col = None

for col in data.columns:
    if 'text' in col or 'content' in col or 'news' in col or 'article' in col:
        text_col = col
    if 'label' in col or 'class' in col or 'target' in col:
        label_col = col

if not text_col or not label_col:
    raise Exception("❌ Could not detect text/label columns. Please check dataset column names.")

print(f"📝 Using '{text_col}' as text column and '{label_col}' as label column.")

# 🧹 Clean and preprocess text
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stopwords.words('english')]
    return ' '.join(text)

print("\n🧹 Cleaning text data...")
data[text_col] = data[text_col].astype(str).apply(clean_text)

# 🔁 Convert labels to numeric
data[label_col] = data[label_col].astype(str).apply(
    lambda x: 1 if x.lower() in ['real', 'true', '1', 'yes'] else 0
)

# 🧪 Split data
X_train, X_test, y_train, y_test = train_test_split(
    data[text_col], data[label_col], test_size=0.2, random_state=42, stratify=data[label_col]
)

# ✨ Vectorize text with TF-IDF
vectorizer = TfidfVectorizer(max_features=8000, stop_words='english', ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 🤖 Train Logistic Regression model
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# 🎯 Evaluate performance
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print("\n✅ Model Evaluation:")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 💾 Save model and vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\n💾 Model and vectorizer saved successfully!")
print("🚀 Training complete. You can now run: streamlit run app.py")


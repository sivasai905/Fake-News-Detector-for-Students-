# train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# --- 1. Load Data ---
print("Loading data...")
df_true = pd.read_csv('True_5000_rows.csv')
df_fake = pd.read_csv('Fake_5000_rows.csv')

# --- 2. Label and Combine ---
df_true['label'] = 0
df_fake['label'] = 1
df_combined = pd.concat([df_true, df_fake], ignore_index=True)
df_combined.fillna('', inplace=True) # Handle any potential missing values

# Use the combined 'title' and 'text' columns as the feature for classification
df_combined['content'] = df_combined['title'] + ' ' + df_combined['text']

X = df_combined['content']
y = df_combined['label']

# --- 3. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Define and Train Pipeline ---
# A pipeline combines the TF-IDF Vectorizer and the Logistic Regression Model
print("Training model pipeline...")
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('clf', LogisticRegression(max_iter=1000, solver='liblinear'))
])

pipeline.fit(X_train, y_train)

# --- 5. Evaluate and Save Model ---
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Training Complete. Accuracy on Test Set: {accuracy:.4f}")

# Save the entire pipeline (Vectorizer + Model)
joblib.dump(pipeline, 'fake_news_detector_model.pkl')
print("\nModel saved as 'fake_news_detector_model.pkl'. Ready for deployment.")

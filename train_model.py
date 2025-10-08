# train_model.py (Updated for Kaggle Fake and Real News Dataset)

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import os

print("--- Starting Model Training with New Dataset ---")

# 1. Load and Combine Data
FAKE_FILE = 'Fake.csv'
TRUE_FILE = 'True.csv'

try:
    # Load and label the fake news dataset
    df_fake = pd.read_csv(FAKE_FILE)
    df_fake['label'] = 'fake'
    print(f"Loaded {len(df_fake)} fake news articles.")

    # Load and label the real news dataset
    df_true = pd.read_csv(TRUE_FILE)
    df_true['label'] = 'real'
    print(f"Loaded {len(df_true)} real news articles.")
    
    # Combine the datasets
    df = pd.concat([df_fake, df_true], ignore_index=True)
    
except FileNotFoundError as e:
    print(f"FATAL ERROR: One or both files not found: {e.filename}")
    print("Please ensure 'Fake.csv' and 'True.csv' are in the project folder.")
    exit()

# Combine title and text for better features
# For this dataset, using just 'text' is often enough, but combining can improve results
df['content'] = df['title'] + ' ' + df['text']

# Set features (X) and target (y)
X = df['content']
y = df['label']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Dataset split: {len(X_train)} training samples, {len(X_test)} test samples.")

# 2. Initialize and Train the Vectorizer (Feature Extractor)
print("Training TfidfVectorizer...")
# Using a larger max_df is appropriate for a much larger dataset
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)
print("Vectorizer fitted.")

# 3. Initialize and Train the Model
print("Training Logistic Regression Model...")
# The Logistic Regression model is robust for this task
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectors, y_train)

# Check accuracy
predictions = model.predict(X_test_vectors)
from sklearn.metrics import classification_report
print("\n--- Model Performance Report ---")
print(classification_report(y_test, predictions, target_names=['fake', 'real']))

# 4. Save the Vectorizer
print("Saving vectorizer.pkl...")
with open('vectorizer.pkl', 'wb') as file:
    pickle.dump(vectorizer, file)

# 5. Save the Model
print("Saving model.pkl...")
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("\n--- Training and Saving Complete! Retraining successful. ---")
import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

print("1. Loading Datasets...")

# Load Enron Dataset
df_enron = pd.read_csv('enron_spam_data.csv')
df_enron = df_enron.dropna(subset=['Message', 'Spam/Ham'])
# Keep only the columns we need and rename them for consistency
df_enron = df_enron[['Message', 'Spam/Ham']].rename(columns={'Message': 'text', 'Spam/Ham': 'label'})
# Convert labels to 1 (Spam) and 0 (Ham) just to be safe
df_enron['label'] = df_enron['label'].apply(lambda x: 1 if str(x).lower() == 'spam' else 0)

# Load SMS Spam Collection
# (This dataset often has weird encoding, so we use 'latin-1')
df_sms = pd.read_csv('spam.csv', encoding='latin-1')
# Kaggle SMS dataset puts labels in 'v1' and text in 'v2'
df_sms = df_sms[['v2', 'v1']].rename(columns={'v2': 'text', 'v1': 'label'})
df_sms['label'] = df_sms['label'].apply(lambda x: 1 if str(x).lower() == 'spam' else 0)

print(f"Loaded {len(df_enron)} Enron emails and {len(df_sms)} SMS messages.")

# --- MERGE DATASETS ---
print("2. Merging and Cleaning Data...")
df_combined = pd.concat([df_enron, df_sms], ignore_index=True)
# Drop any accidental duplicates or empty rows after merging
df_combined = df_combined.drop_duplicates().dropna()

def clean_email_text(text):
    text = str(text).lower()  
    text = re.sub(r'[^a-z0-9\s]', '', text) 
    return text

df_combined['clean_text'] = df_combined['text'].apply(clean_email_text)

print(f"Total Combined Dataset Size: {len(df_combined)} messages.")

# --- TRAIN THE MODEL ---
print("3. Vectorizing with Bigrams...")
X = df_combined['clean_text']
y = df_combined['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# UPGRADE: Using Bigrams (ngram_range=(1,2)) to catch phrases like "free lottery"
vectorizer = TfidfVectorizer(stop_words='english', max_features=8000, ngram_range=(1, 2))

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("4. Training Naïve Bayes Model...")
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# --- EVALUATION ---
print("\n--- NEW MODEL EVALUATION ---")
predictions = model.predict(X_test_vectorized)
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# --- SAVE THE SUPER-MODEL ---
with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print("\n✅ New Advanced Model and Vectorizer saved successfully!")
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

print("Dataset load ho raha hai...")
df = pd.read_csv('enron_spam_data.csv')

# Change 1: 'text' ki jagah 'Message'
df = df.dropna(subset=['Message']) 

def clean_email_text(text):
    text = str(text).lower()  
    text = re.sub(r'[^a-z0-9\s]', '', text) 
    return text

print("Data cleaning start ho chuki hai... isme kuch seconds lag sakte hain.")
# Change 2: 'text' ki jagah 'Message' par clean function lagaya
df['clean_text'] = df['Message'].apply(clean_email_text)

# Change 3: Features aur Labels Set Karna ('spam' ki jagah 'Spam/Ham')
X = df['clean_text']
y = df['Spam/Ham'] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print("Model train ho raha hai...")
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

predictions = model.predict(X_test_vectorized)
accuracy = accuracy_score(y_test, predictions)

print(f"\nTraining Complete! Model Accuracy: {accuracy * 100:.2f}%")
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# --- Yahan se naya code shuru ---

print("\n--- Model Evaluation Report ---")

# 1. Classification Report (Precision, Recall, F1-Score)
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# 2. Confusion Matrix (Visual Graph)
# Yeh check karta hai ki model ne exactly kitne sahi aur kitne galat guess kiye
cm = confusion_matrix(y_test, predictions)

# Matrix ko sundar graph me dikhane ke liye Seaborn ka use
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham (Normal)', 'Spam'], 
            yticklabels=['Ham (Normal)', 'Spam'])
plt.title('Confusion Matrix - Spam Detector')
plt.xlabel('Model Ne Kya Predict Kiya')
plt.ylabel('Asliyat Mein Kya Tha')
plt.show()
import pickle
# Tumhara purana training code yahan aayega...
# model = MultinomialNB()...
# vectorizer = TfidfVectorizer()...

# Code ke bilkul end mein yeh add karo:
with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print("Model aur Vectorizer save ho gaye!")
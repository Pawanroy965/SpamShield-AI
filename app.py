from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import re

app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and vectorizer
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

class EmailRequest(BaseModel):
    text: str

def clean_email_text(text):
    text = str(text).lower()  
    text = re.sub(r'[^a-z0-9\s]', '', text) 
    return text

@app.post("/predict")
def predict_spam(email: EmailRequest):
    # THE HEURISTIC HACK: Check for obvious spam words first
    suspicious_words = ['lottery', 'winner', 'prize', 'urgent', 'free', 'claim']
    text_lower = email.text.lower()
    
    if any(word in text_lower for word in suspicious_words):
        print("\n=== TRIGGERED BY HEURISTIC FILTER ===")
        return {"prediction": "Spam"}

    cleaned_text = clean_email_text(email.text)
    vectorized_text = vectorizer.transform([cleaned_text])
    probabilities = model.predict_proba(vectorized_text)[0]
    
    classes = list(model.classes_)
    
    # --- THE FIX IS HERE ---
    # We now look for '1' (which means Spam in our new dataset) instead of 'spam'
    if 1 in classes:
        spam_index = classes.index(1)
    else:
        # Fallback if something weird happens
        spam_index = 1 
        
    spam_prob = probabilities[spam_index]
    
    print(f"\n=== X-RAY SCAN ===")
    print(f"Spam Probability: {spam_prob * 100:.2f}%")
    print(f"==================\n")
    
    if spam_prob > 0.15:
        result = "Spam"
    else:
        result = "Normal (Ham)"
        
    return {"prediction": result}
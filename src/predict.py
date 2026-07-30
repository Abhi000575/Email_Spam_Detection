import joblib
from preprocess import clean_text

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Ask user to enter email text
email = input("Enter email text: ")

# Clean the text
cleaned_email = clean_text(email)

# Convert text into numbers
email_vector = vectorizer.transform([cleaned_email])

# Predict
prediction = model.predict(email_vector)[0]

print("\nPrediction:", prediction)

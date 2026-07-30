import joblib
from preprocess import clean_text

# Load spam model and vectorizer
spam_model = joblib.load("models/spam_model.pkl")
spam_vectorizer = joblib.load("models/vectorizer.pkl")

# Load priority model and vectorizer
priority_model = joblib.load("models/priority_model.pkl")
priority_vectorizer = joblib.load("models/priority_vectorizer.pkl")

# Get input from user
email = input("Enter email text: ")

# Clean the email
cleaned_email = clean_text(email)

# ---------- Step 1: Spam Prediction ----------
spam_input = spam_vectorizer.transform([cleaned_email])
spam_prediction = spam_model.predict(spam_input)[0]

print("\n------ RESULT ------")
print("Spam Check :", spam_prediction)

if spam_prediction == "ham":
    priority_input = priority_vectorizer.transform([cleaned_email])
    priority_prediction = priority_model.predict(priority_input)[0]
    print("Priority   :", priority_prediction)
else:
    print("Priority   : Not applicable")
print("--------------------")

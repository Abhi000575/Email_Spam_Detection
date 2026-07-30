from preprocess import clean_text

email = "URGENT!!! Your interview is scheduled tomorrow at 10 AM. Visit http://company.com"

cleaned = clean_text(email)

print("Original text:")
print(email)

print("\nCleaned text:")
print(cleaned)

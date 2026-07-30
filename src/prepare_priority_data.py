import pandas as pd
from label_priority import assign_priority

# Load original dataset
df = pd.read_csv("data/emails.csv")

# Keep only ham emails
ham_df = df[df["label"] == "ham"].copy()

# Create priority labels
ham_df["priority"] = ham_df["text"].apply(assign_priority)

# Save new dataset
ham_df.to_csv("data/priority_emails.csv", index=False)

print("Priority dataset created successfully!\n")
print(ham_df[["text", "priority"]])

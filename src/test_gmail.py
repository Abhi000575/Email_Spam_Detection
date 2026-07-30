from gmail_reader import get_latest_emails

emails = get_latest_emails(3)

for i, email in enumerate(emails, start=1):
    print(f"\n----- EMAIL {i} -----")
    print("From   :", email["from"])
    print("Subject:", email["subject"])
    print("Body   :", email["body"][:500])

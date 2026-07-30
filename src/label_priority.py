def assign_priority(text):
    text = text.lower()

    high_keywords = [
        "urgent", "interview", "deadline", "submit today",
        "payment due", "exam", "action required", "immediate"
    ]

    medium_keywords = [
        "meeting", "project", "review", "schedule",
        "seminar", "reminder", "team", "update"
    ]

    low_keywords = [
        "newsletter", "greetings", "announcement",
        "invitation", "thanks", "welcome"
    ]

    for word in high_keywords:
        if word in text:
            return "high"

    for word in medium_keywords:
        if word in text:
            return "medium"

    for word in low_keywords:
        if word in text:
            return "low"

    return "low"

import os
import base64
from email.header import decode_header

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def get_gmail_service():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    creds_path = os.path.join(project_root, "credentials.json")
    token_path = os.path.join(project_root, "token.json")

    creds = None

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                creds_path, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(token_path, "w", encoding="utf-8") as token_file:
            token_file.write(creds.to_json())

    service = build("gmail", "v1", credentials=creds)
    return service


def _decode_base64url(data: str) -> str:
    if not data:
        return ""
    decoded_bytes = base64.urlsafe_b64decode(data.encode("utf-8"))
    return decoded_bytes.decode("utf-8", errors="ignore")


def _decode_header_value(value: str) -> str:
    if not value:
        return ""

    decoded_parts = decode_header(value)
    result = ""

    for part, encoding in decoded_parts:
        if isinstance(part, bytes):
            result += part.decode(encoding or "utf-8", errors="ignore")
        else:
            result += part

    return result


def _extract_plain_text_from_payload(payload: dict) -> str:
    mime_type = payload.get("mimeType", "")
    body = payload.get("body", {})
    data = body.get("data", "")

    if mime_type == "text/plain" and data:
        return _decode_base64url(data)

    for part in payload.get("parts", []):
        part_mime = part.get("mimeType", "")
        part_data = part.get("body", {}).get("data", "")

        if part_mime == "text/plain" and part_data:
            return _decode_base64url(part_data)

        if part.get("parts"):
            nested_text = _extract_plain_text_from_payload(part)
            if nested_text.strip():
                return nested_text

    return ""


def get_latest_emails(max_results=5):
    service = get_gmail_service()

    results = (
        service.users()
        .messages()
        .list(userId="me", maxResults=max_results, labelIds=["INBOX"])
        .execute()
    )

    messages = results.get("messages", [])
    emails = []

    for msg in messages:
        full_message = (
            service.users()
            .messages()
            .get(userId="me", id=msg["id"], format="full")
            .execute()
        )

        payload = full_message.get("payload", {})
        headers = payload.get("headers", [])

        subject = ""
        sender = ""

        for header in headers:
            name = header.get("name", "")
            value = header.get("value", "")

            if name == "Subject":
                subject = _decode_header_value(value)
            elif name == "From":
                sender = _decode_header_value(value)

        body_text = _extract_plain_text_from_payload(payload)
        snippet = full_message.get("snippet", "")

        if not body_text.strip():
            body_text = snippet

        emails.append(
            {
                "id": msg["id"],
                "subject": subject,
                "from": sender,
                "body": body_text,
            }
        )

    return emails


def get_or_create_label(service, label_name):
    labels_response = service.users().labels().list(userId="me").execute()
    labels = labels_response.get("labels", [])

    for label in labels:
        if label["name"] == label_name:
            return label["id"]

    label_object = {
        "name": label_name,
        "labelListVisibility": "labelShow",
        "messageListVisibility": "show",
    }

    created_label = service.users().labels().create(
        userId="me", body=label_object
    ).execute()

    return created_label["id"]


def apply_label_to_email(message_id, label_name):
    service = get_gmail_service()
    label_id = get_or_create_label(service, label_name)

    service.users().messages().modify(
        userId="me",
        id=message_id,
        body={"addLabelIds": [label_id]},
    ).execute()

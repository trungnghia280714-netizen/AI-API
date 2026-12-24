"""Gui email qua Gmail API (HTTPS, khong dung SMTP vi Render free chan cong SMTP)."""
import base64
import os
from email.message import EmailMessage

import requests

CLIENT_ID = os.environ.get("GMAIL_CLIENT_ID", "").strip()
CLIENT_SECRET = os.environ.get("GMAIL_CLIENT_SECRET", "").strip()
REFRESH_TOKEN = os.environ.get("GMAIL_REFRESH_TOKEN", "").strip()
SENDER = os.environ.get("GMAIL_SENDER", "").strip()


def mail_configured() -> bool:
    return all([CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN, SENDER])


def send_mail(to: str, subject: str, text: str) -> None:
    token = requests.post(
        "https://oauth2.googleapis.com/token",
        data={
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "refresh_token": REFRESH_TOKEN,
            "grant_type": "refresh_token",
        },
        timeout=20,
    )
    if not token.ok:
        raise RuntimeError(f"Gmail token loi {token.status_code}: {token.text[:200]}")

    msg = EmailMessage()
    msg["From"] = f"INTELIGENT <{SENDER}>"
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(text)

    resp = requests.post(
        "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
        headers={"Authorization": f"Bearer {token.json()['access_token']}"},
        json={"raw": base64.urlsafe_b64encode(msg.as_bytes()).decode()},
        timeout=20,
    )
    if not resp.ok:
        raise RuntimeError(f"Gmail send loi {resp.status_code}: {resp.text[:200]}")

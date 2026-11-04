
import os
import smtplib
import ssl
from email.message import EmailMessage
from getpass import getpass

SENDER = os.environ.get("GMAIL_ADDRESS")
RECIPIENT = os.environ.get("ALERT_RECIPIENT")

if not SENDER or not RECIPIENT:
    raise SystemExit(
        "Missing GMAIL_ADDRESS or ALERT_RECIPIENT environment variable."
    )

print("SYNTHETIC DEMO ONLY — no patient data will be sent.")
print(f"Sender: {SENDER}")
print(f"Recipient: {RECIPIENT}")
print("Message: example HR 125 bpm (fictional data)")
confirm = input("Type SEND DEMO to send exactly one test email: ")

if confirm != "SEND DEMO":
    raise SystemExit("Cancelled. No email sent.")

password = getpass("Gmail App Password (hidden): ")

message = EmailMessage()
message["Subject"] = "[SYNTHETIC DEMO] ICU Monitor Test Alert"
message["From"] = SENDER
message["To"] = RECIPIENT
message.set_content(
    "SYNTHETIC DEMO ONLY — NOT A REAL PATIENT ALERT\n\n"
    "Example reading: HR 125 bpm (fictional).\n"
    "Example status: DEMO_ALERT\n\n"
    "This is a manually requested email-delivery test for a research "
    "project. It contains no real patient data and must not be used "
    "for clinical decisions."
)

try:
    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        timeout=20,
        context=ssl.create_default_context(),
    ) as smtp:
        smtp.login(SENDER, password)
        smtp.send_message(message)

    print("Synthetic demo email sent successfully.")
except (smtplib.SMTPException, OSError) as exc:
    raise SystemExit(f"Email test failed: {type(exc).__name__}: {exc}")

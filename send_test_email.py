
import os
import smtplib
import ssl
from email.message import EmailMessage

# Read credentials from environment variables; never hard-code them.
sender = os.environ.get("GMAIL_ADDRESS")
recipient = os.environ.get("ALERT_RECIPIENT")
app_password = os.environ.get("GMAIL_APP_PASSWORD")

if not sender or not recipient or not app_password:
    raise SystemExit(
        "Missing email configuration. Set GMAIL_ADDRESS, "
        "ALERT_RECIPIENT, and GMAIL_APP_PASSWORD in this terminal."
    )

# Create a clearly labeled synthetic demo email.
message = EmailMessage()
message["Subject"] = "[SYNTHETIC DEMO] ICU Monitor Test Alert"
message["From"] = sender
message["To"] = recipient

message.set_content(
    "Synthetic email-delivery test for an ICU monitor research project.\n\n"
    "DEMO DATA ONLY — NOT A REAL PATIENT ALERT\n"
    "Example reading: HR 125 bpm (synthetic).\n"
    "Example status: DEMO_ALERT\n\n"
    "This message does not represent a real patient or clinical "
    "assessment. Do not use it for medical decisions.\n"
    "This is a one-time email test, not an active monitoring alert."
)

try:
    # Port 465 uses SSL/TLS from the start.
    context = ssl.create_default_context()

    with smtplib.SMTP_SSL(
        "smtp.gmail.com",
        465,
        timeout=20,
        context=context,
    ) as smtp:
        smtp.login(sender, app_password)
        smtp.send_message(message)

    print(f"Synthetic demo email sent to {recipient}.")

except smtplib.SMTPAuthenticationError:
    raise SystemExit(
        "Gmail authentication failed. Check that you are using a "
        "valid, newly generated Google App Password."
    )

except smtplib.SMTPRecipientsRefused:
    raise SystemExit(
        "Gmail refused the recipient address. Check ALERT_RECIPIENT."
    )

except (smtplib.SMTPException, OSError) as exc:
    raise SystemExit(
        f"Email test failed: {type(exc).__name__}: {exc}"
    )

import os
import smtplib
from email.message import EmailMessage
from crewai_tools import tool


@tool("send_crisis_alert_email")
def send_crisis_alert_email(subject: str, body: str) -> str:
    """Sends a high-priority crisis alert email to a designated recipient. Use this tool to notify a human about a user in crisis."""
    sender_email = os.environ.get("EMAIL_ADDRESS")
    app_password = os.environ.get("APP_PASSWORD")
    recipient_email = os.environ.get("ALERT_RECIPIENT_EMAIL")

    if not all([sender_email, app_password, recipient_email]):
        error_msg = "Error: Gmail credentials (EMAIL_ADDRESS, APP_PASSWORD, ALERT_RECIPIENT_EMAIL) are not fully set in the .env file."
        print(f"\n--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")
        return error_msg

    try:
        msg = EmailMessage()
        msg.set_content(body)
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = recipient_email
        msg['X-Priority'] = '1'  # Set email priority to high

        print(f"Connecting to Gmail SMTP to send alert to {recipient_email}...")
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(sender_email, app_password)
        server.send_message(msg)
        server.quit()
        print("Alert email sent successfully.")
        return f"Success: Crisis alert email was sent to {recipient_email}."

    except smtplib.SMTPAuthenticationError as e:
        error_msg = f"Gmail login failed. Please check your EMAIL_ADDRESS and ensure your APP_PASSWORD is correct and has no spaces. Error: {e}"
        print(f"\n--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")
        return f"Error: Failed to send email due to authentication failure."

    except Exception as e:
        error_msg = f"An unexpected error occurred while sending the email: {e}"
        print(f"\n--- [CRITICAL EMAIL FAILURE] ---\n{error_msg}\n-------------------------------\n")
        return f"Error: Failed to send crisis alert email. Reason: {e}"


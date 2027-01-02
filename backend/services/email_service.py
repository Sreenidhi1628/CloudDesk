"""Brevo HTTPS email API helper for CloudDesk password reset links.

Uses Brevo's REST endpoint (https://api.brevo.com/v3/smtp/email) over HTTPS
instead of SMTP. Reads BREVO_API_KEY, MAIL_FROM, and FRONTEND_URL from env vars.
"""

import json
import logging
import os
from pathlib import Path
import urllib.error
import urllib.request

from dotenv import load_dotenv

logger = logging.getLogger("clouddesk.email")

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"


def is_brevo_configured() -> bool:
    api_key = os.getenv("BREVO_API_KEY", "").strip()
    mail_from = os.getenv("MAIL_FROM", "").strip()
    return bool(api_key and mail_from)


def get_frontend_url() -> str:
    return os.getenv("FRONTEND_URL", "http://localhost:5173").strip().rstrip("/")


def send_password_reset_email(to_email: str, full_name: str, reset_link: str) -> None:
    """Send a password reset email through Brevo's HTTPS API."""
    api_key = os.getenv("BREVO_API_KEY", "").strip()
    mail_from = os.getenv("MAIL_FROM", "").strip()
    if not api_key or not mail_from:
        logger.warning("Brevo email skipped: BREVO_API_KEY or MAIL_FROM is not configured.")
        return

    safe_name = (full_name or "there").strip()
    html_content = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; color: #1f221e; max-width: 520px; margin: 0 auto; padding: 24px; background: #fffdf9; border: 1px solid #d8d2c5; border-radius: 8px;">
      <h2 style="margin: 0 0 12px; font-family: Georgia, serif; font-weight: 500; color: #1f221e;">Reset your CloudDesk password</h2>
      <p style="margin: 0 0 16px; font-size: 15px; line-height: 1.6; color: #3e423b;">Hi {safe_name}, we received a request to reset the password for your CloudDesk account.</p>
      <p style="margin: 0 0 20px;">
        <a href="{reset_link}" style="display: inline-block; padding: 10px 20px; background: #1b5e3f; color: #ffffff; text-decoration: none; border-radius: 4px; font-weight: 600; font-size: 14px;">Set new password</a>
      </p>
      <p style="margin: 0 0 8px; font-size: 13px; line-height: 1.5; color: #5b5f57;">This link expires in 30 minutes and can be used once.</p>
      <p style="margin: 0; font-size: 13px; line-height: 1.5; color: #5b5f57;">If you did not ask for this, you can safely ignore this email.</p>
    </div>
    """.strip()

    payload = {
        "sender": {"name": "CloudDesk", "email": mail_from},
        "to": [{"email": to_email, "name": safe_name}],
        "subject": "Reset your CloudDesk password",
        "htmlContent": html_content,
        "textContent": (
            f"Hi {safe_name},\n\n"
            f"Use this link to reset your CloudDesk password (expires in 30 minutes, single use):\n"
            f"{reset_link}\n\n"
            f"If you did not request this, you can safely ignore this email."
        ),
    }

    req = urllib.request.Request(
        BREVO_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "accept": "application/json",
            "content-type": "application/json",
            "api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            logger.info("brevo_reset_email_sent status=%s", resp.status)
    except urllib.error.HTTPError as exc:
        logger.error("brevo_reset_email_failed status=%s", exc.code)
        raise RuntimeError(f"Email delivery failed ({exc.code}).") from exc
    except Exception as exc:
        logger.error("brevo_reset_email_error err=%s", type(exc).__name__)
        raise RuntimeError("Email delivery failed.") from exc

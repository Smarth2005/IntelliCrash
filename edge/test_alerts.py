#!/usr/bin/env python3
"""
Quick Diagnostic Test for Telegram & Email Alert Dispatch
=========================================================
Runs a live test of the .env credentials for Telegram and Gmail SMTP.
Usage:
    python test_alerts.py
"""
import os
import sys
from pathlib import Path

# Load .env
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)
        print(f"[OK] Loaded .env from {env_file}")
    else:
        print(f"[WARN] .env not found at {env_file}")
except ImportError:
    print("[WARN] python-dotenv not installed. Using raw environment variables.")

from alert_dispatch import AlertDispatcher

def main():
    print("=" * 60)
    print("   INTELLICRASH EMERGENCY ALERT CREDENTIAL TEST")
    print("=" * 60)

    dispatcher = AlertDispatcher()

    print(f"Telegram Configured: {dispatcher.telegram_enabled}")
    print(f"Email Configured:    {dispatcher.email_enabled}")
    print(f"Twilio Configured:   {dispatcher.twilio_enabled}")
    print("-" * 60)

    # 1. Test Telegram
    if dispatcher.telegram_enabled:
        print("[TEST 1/2] Sending Test Message to Telegram...")
        tg_ok = dispatcher.send_telegram_alert(
            crash_id="TEST-001",
            severity="MODERATE (TEST)",
            p_final=0.75,
            csi=0.65,
            peak_accel=18.5,
            gps=(30.3548, 76.3695),
            vehicle_id=os.environ.get("VEHICLE_ID", "PB-11-AB-2027")
        )
        if tg_ok:
            print("  -> [SUCCESS] Telegram test message delivered! Check your phone.")
        else:
            print("  -> [FAILED] Could not send Telegram message. Check Bot Token or Chat ID.")
    else:
        print("[SKIP 1/2] Telegram is not enabled (token/chat_id missing).")

    print("-" * 60)

    # 2. Test Email
    if dispatcher.email_enabled:
        print("[TEST 2/2] Sending Test Email to Hospital Email...")
        email_ok = dispatcher.send_hospital_email(
            crash_id="TEST-001",
            severity="MODERATE (TEST)",
            p_final=0.75,
            csi=0.65,
            peak_accel=18.5,
            gps=(30.3548, 76.3695),
            vehicle_id=os.environ.get("VEHICLE_ID", "PB-11-AB-2027")
        )
        if email_ok:
            print("  -> [SUCCESS] Test email delivered! Check inbox/spam of HOSPITAL_EMAIL.")
        else:
            print("  -> [FAILED] Could not send email. Check SENDER_EMAIL or App Password.")
    else:
        print("[SKIP 2/2] Email is not enabled (credentials missing).")

    print("=" * 60)
    print("Test Complete.")

if __name__ == "__main__":
    main()

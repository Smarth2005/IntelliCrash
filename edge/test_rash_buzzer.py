#!/usr/bin/env python3
"""
IntelliCrash - Test Buzzer on Rash Driving Detection
====================================================
Tests the in-cabin piezo buzzer on BCM GPIO 18 whenever rash driving
is detected, with a 2-second delay between alert beeps.

Supports:
  - Hardware: Raspberry Pi 4/5 via RPi.GPIO or gpiozero
  - Active-High and Active-Low buzzer modules (--active-low)
  - Automatic simulation fallback when run on a PC/laptop

Usage:
  python test_rash_buzzer.py                 # Runs continuous 2s loop on GPIO 18
  python test_rash_buzzer.py --count 5       # Runs 5 alert cycles
  python test_rash_buzzer.py --active-low    # If your buzzer is active-LOW
"""

import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add current directory to path so buzzer.py can be imported
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from buzzer import BuzzerController
except ImportError:
    print("[ERROR] Could not import BuzzerController from buzzer.py. Make sure you run this inside the Raspberry directory.")
    sys.exit(1)

# Color terminal helpers
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def log_rash_event(log_file: Path, maneuver: str, prob: float, peak_g: float):
    """Appends rash driving incident to a dedicated CSV log."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_file.exists()
    
    with open(log_file, "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("timestamp,maneuver_type,probability,peak_acceleration_g,status\n")
        ts = datetime.now().isoformat(timespec="seconds")
        f.write(f"{ts},{maneuver},{prob:.2f},{peak_g:.2f},BUZZER_ACTUATED\n")


def run_buzzer_test(pin: int = 18, active_low: bool = False, delay_seconds: float = 2.0, max_cycles: int = 0):
    print(f"\n{CYAN}{'=' * 65}")
    print(f" {BOLD}INTELLICRASH - RASH DRIVING BUZZER TEST (GPIO {pin}){RESET}{CYAN}")
    print(f"{'=' * 65}{RESET}")
    print(f"• Delay between alerts: {delay_seconds} seconds")
    print(f"• Active-Low Mode:      {active_low}")
    print(f"• Mode:                 {'Continuous (Ctrl+C to stop)' if max_cycles == 0 else f'{max_cycles} cycles'}")
    
    # Initialize buzzer
    buzzer = BuzzerController(pin=pin, enabled=True, active_low=active_low)
    log_file = SCRIPT_DIR / "logs" / "rash_events.csv"
    
    # Sample simulated rash maneuvers for testing
    maneuvers = [
        ("Aggressive Swerve / Lane Whip", 0.92, 1.45),
        ("Harsh Emergency Braking", 0.88, 1.62),
        ("Sudden High-Speed Turn", 0.94, 1.38),
        ("Rapid Acceleration Surge", 0.86, 1.25),
    ]
    
    cycle = 0
    try:
        while True:
            cycle += 1
            maneuver_name, prob, peak_g = maneuvers[(cycle - 1) % len(maneuvers)]
            now_str = datetime.now().strftime("%H:%M:%S")
            
            print(f"\n[{now_str}] {YELLOW}{BOLD}⚠ [PHASE-1 PRE-CRASH DETECTED!]{RESET}")
            print(f"  • Maneuver:    {maneuver_name}")
            print(f"  • Confidence:  {prob * 100:.1f}%")
            print(f"  • Peak G:      {peak_g:.2f}g")
            print(f"  • Action:      {RED}BEEPING BUZZER (GPIO {pin})...{RESET}")
            
            # Beep buzzer: 2 short warning beeps
            buzzer.trigger_rash_alert(count=2, duration=0.15, interval=0.10, blocking=True)
            
            # Log the event
            log_rash_event(log_file, maneuver_name, prob, peak_g)
            print(f"  • Logged to:   {log_file.name}")
            
            if max_cycles > 0 and cycle >= max_cycles:
                print(f"\n{GREEN}[OK] Completed {max_cycles} test cycles.{RESET}")
                break
                
            print(f"  • Waiting {delay_seconds:.1f}s delay before next evaluation window...", flush=True)
            time.sleep(delay_seconds)
            
    except KeyboardInterrupt:
        print(f"\n{YELLOW}[INFO] Test stopped by user.{RESET}")
    finally:
        buzzer.cleanup()
        print(f"{GREEN}[OK] Buzzer cleaned up safely. Exiting.{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test buzzer beeping on rash driving detection with 2s delay.")
    parser.add_argument("--pin", type=int, default=18, help="BCM GPIO pin for buzzer (default: 18)")
    parser.add_argument("--active-low", action="store_true", help="Set flag if your buzzer module is active-LOW")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay in seconds between beeps (default: 2.0s)")
    parser.add_argument("--count", type=int, default=0, help="Number of cycles to run (0 = infinite, default: 0)")
    
    args = parser.parse_args()
    run_buzzer_test(pin=args.pin, active_low=args.active_low, delay_seconds=args.delay, max_cycles=args.count)

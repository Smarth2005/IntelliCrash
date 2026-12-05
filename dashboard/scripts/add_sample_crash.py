"""
Quick test for the Dashcam tab (no Raspberry Pi needed).

  python scripts/add_sample_crash.py path/to/any_video.mp4      add a sample crash + clip
  python scripts/add_sample_crash.py --clear                     remove the sample again

The video is copied to data/evidence/sample_crash.mp4 (converted to H.264 first if ffmpeg is installed
and the file is not already .mp4). A crash row 'SAMPLE-TEST' is added to data/intellicrash.db.
Run from the dashboard project folder; the dashboard can stay running (refresh within ~3 s).
"""
import shutil, sqlite3, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "intellicrash.db"
EV = ROOT / "data" / "evidence"
SID, NAME = "SAMPLE-TEST", "sample_crash"

if not DB.exists():
    sys.exit("data/intellicrash.db not found - start the dashboard once (npm run dev) and sign up, then retry.")
db = sqlite3.connect(DB)
db.execute("PRAGMA foreign_keys=ON")

if "--clear" in sys.argv:
    db.execute("DELETE FROM driving_sessions WHERE session_id=?", (SID,))  # cascades to crash_events
    db.commit()
    for f in EV.glob(NAME + ".*"):
        f.unlink()
    sys.exit("Sample removed.")

if len(sys.argv) < 2 or not Path(sys.argv[1]).is_file():
    sys.exit("Usage: python scripts/add_sample_crash.py path/to/video.mp4   (or --clear)")
src = Path(sys.argv[1])
EV.mkdir(parents=True, exist_ok=True)
dst = EV / (NAME + ".mp4")
if shutil.which("ffmpeg") and src.suffix.lower() != ".mp4":
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(dst)], check=True)
else:
    if src.suffix.lower() != ".mp4":
        print("Warning: ffmpeg not found and the file is not .mp4 - the browser may not play it.")
    shutil.copyfile(src, dst)

now = datetime.now().isoformat(timespec="seconds")
db.execute("INSERT OR IGNORE INTO driving_sessions(session_id, vehicle_id, source, start_time) VALUES (?,?,?,?)",
           (SID, "PB-11-AB-2027", "SAMPLE", now))
db.execute("DELETE FROM crash_events WHERE session_id=?", (SID,))
db.execute("INSERT INTO crash_events(session_id, edge_id, vehicle_id, ts, latitude, longitude, peak_accel, ml_prob, csi_score, "
           "fused_score, severity, video_clip_path) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
           (SID, 1, "PB-11-AB-2027", now, 30.35487, 76.36954, 41.5, 0.92, 0.81, 0.88, "SEVERE", NAME + ".mp4"))
db.commit()
print(f"Done: {dst}\nOpen the Forensic Dashcam tab (it refreshes every 3 s).")

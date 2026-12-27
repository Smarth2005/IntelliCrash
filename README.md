<div align="center">

<img src="docs/assets/intellicrash_header.png" width="400" height="150"/>

## Edge-AI Vehicular Black Box & Closed-Loop Emergency Response System

</div>

<div align ="justify">
  
*Most crash fatalities happen not at impact, but during lost minutes inside the **Golden Hour**. IntelliCrash turns a standalone **Raspberry Pi 4** and industrial **6-DoF IMU** into a complete accident-lifecycle system, warning drivers before collisions, filtering out rough-road shocks via physics-gated deep learning, preserving 30-second H.264 dashcam evidence, and escalating verified trauma dossiers to the nearest hospital in seconds.*

</div>

<div align="center">
  
<a href="#tech-stack">
  <img src="https://skillicons.dev/icons?i=py,pytorch,sklearn,nextjs,react,tailwind,threejs,sqlite,raspberrypi,debian,git,github,vscode" alt="IntelliCrash Tech Stack" />
</a>

</div>

---

## 🧐 Why IntelliCrash ?

| Conventional Trackers | IntelliCrash's Novelty |
|---|---|
| Trigger false alarms on speed bumps & potholes | **Hybrid Fusion + Safeing Gate:** $P_{\text{final}} = 0.60\,P_{\text{LSTM}} + 0.40\,\text{CSI} \ge 0.46$ and $a_{\text{peak}} \ge 16.0\text{ m/s}^2$ (`0.00%` FPR across 210 road shocks) |
| Post-crash logging only; zero active prevention | **Rash Driving Deterrence:** LightGBM over 26 physics features triggers GPIO 18 buzzer in real time before impact |
| Fail in cellular blackouts; unverified 1-way SMS | **Offline-First & Closed-Loop:** Local SQLite store-and-forward queue, 60 s Telegram driver check, and 3-tier hospital `/api/ack` escalation |
| Require costly CAN/OBD-II tapping; no visual proof | **Plug-and-Play Forensics:** Standalone cabin black box locking 30 s H.264 dashcam clips + TreeSHAP feature attribution |

---

## 🗺️ System Overview

<p align="center">
  <img src="docs/diagrams/PNG/07. Comprehensive Architecture.png" width="100%" alt="IntelliCrash End-to-End System Overview" />
</p>

1. **IN-VEHICLE CAPTURE:** <br>
A roof-mounted NEO-8M GNSS antenna (1), windshield Pi Camera Module 3 (2), and under-dashboard Raspberry Pi 4 and ISM330DHCX 6-DoF IMU (3) box stream 100 Hz telemetry into a 26-feature DSP pipeline (`5th-order Butterworth, fc = 1.3 Hz`).

2. DUAL-PHASE EDGE AI: <br>
LightGBM flags rash maneuvers via `GPIO 18` buzzer (A), while Bi-LSTM + deterministic CSI score impact severity behind the `16.0 m/s²` safeing barrier inside a 12.49 ms edge loop (B).

3. **RESILIENT SYNC & TRIAGE:** <br>
Confirmed collisions lock a 30 s MP4 (15s pre-collision + 15s post-collision, transcoded via `ffmpeg` to browser-ready H.264 `yuv420p`), persist rows locally in SQLite WAL, and sync over Wi-Fi / 4G-LTE once reachable. 

---

## 🔄 Closed-Loop Dispatch & Evidence Pipeline

```mermaid
flowchart LR
    A["Validated Crash"] --> B["Telegram Driver Check (60 s: I'm OK / Need Help)"]
    B -->|I'm OK| C["Closed: DRIVER_OK (No Hospital Alert)"]
    B -->|Need Help / Timeout / Bypass| D["Rank Hospitals (hospitals.json) + Alert Contact"]
    D --> E["Hospital Email with /api/ack?token=... (90 s SLA)"]
    E -->|Accepted + ETA| F["Notify Driver & Contact with ETA"]
    E -->|Declined / Timeout| G["Escalate Next Hospital (up to 3) else Call 108/112"]

    A --> H["PiCam 30 s MP4 -> ffprobe / ffmpeg (H.264 +faststart)"]
    H --> I["POST /api/evidence -> HTTP 206 Playback in Dashboard"]
```

---

## 🚗 Physical Prototype Showcase

<div align="jusitfy">

The IntelliCrash prototype brings the proposed crash detection and pre-crash monitoring architecture into a physical, in-vehicle implementation. Built around a Raspberry Pi 4 Model B, it integrates motion sensing, GNSS-based localization, visual evidence capture, and real-time alert mechanisms into a standalone hardware system.

</div>

<p align="center">
  <img src="docs/assets/prototype1.png" width="96%" alt="IntelliCrash complete physical prototype"/>
</p>

<p align="center">
  <img src="docs/assets/prototype.png" width="48%" alt="IntelliCrash prototype side view"/>
  <img src="docs/assets/labelled_components.png" width="48%" alt="IntelliCrash hardware setup"/>
</p>

The prototype integrates the following hardware components, each serving a dedicated role in sensing, edge processing, localization, evidence acquisition, and driver alerting.

| Hardware Module | Interface & Configuration | Function |
|---|---|---|
| **Raspberry Pi 4 Model B** | ARM64 SBC (4 GB RAM, 64-bit Pi OS) | Dual-phase edge AI, SQLite WAL queue, WebSocket & REST sync |
| **SmartElex ISM330DHCX** | I2C-1 (0x6B), 100 Hz (±4g, ±500 dps) | 6-DoF accelerometer & gyroscope telemetry |
| **u-blox NEO-8M** | UART (`/dev/serial0` / auto), 9600 baud | Multi-GNSS NMEA-0183 coordinates & ground speed |
| **Pi Camera Module 3** | MIPI CSI-2, 640×480 @15 fps | 30 s circular video evidence (15s pre-collision + 15s post-collision) |
| **Active Piezo Buzzer** | GPIO 18 (PWM, 2.73 kHz) | In-cabin rash-driving & impact warning |
| **12V-to-5.1V Buck Converter** | Vehicle auxiliary rail (`5.1V / 3.0A`) | Regulated edge node power supply |

---

## 💻 Software Stack

IntelliCrash integrates machine learning, edge inference, modern web technologies, geospatial visualization, and communication APIs to deliver an end-to-end vehicular crash detection and incident management system.

<p align="left">
<img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&labelColor=34495E&logo=python&logoColor=FFD43B"/>
<img src="https://img.shields.io/badge/PyTorch-Bi--LSTM-3776AB?style=for-the-badge&labelColor=34495E&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/ONNX_Runtime-ARM64-3776AB?style=for-the-badge&labelColor=34495E&logo=onnx&logoColor=white"/>
<img src="https://img.shields.io/badge/Next.js-16.2-0891B2?style=for-the-badge&labelColor=34495E&logo=nextdotjs&logoColor=white"/>
<img src="https://img.shields.io/badge/React-19.2-0891B2?style=for-the-badge&labelColor=34495E&logo=react&logoColor=white"/>
<img src="https://img.shields.io/badge/Tailwind_CSS-v4-0891B2?style=for-the-badge&labelColor=34495E&logo=tailwindcss&logoColor=white"/>
<img src="https://img.shields.io/badge/Three.js-3D_Twin-69B34C?style=for-the-badge&labelColor=34495E&logo=threedotjs&logoColor=white"/>
<img src="https://img.shields.io/badge/Leaflet-GIS-69B34C?style=for-the-badge&labelColor=34495E&logo=leaflet&logoColor=white"/>
<img src="https://img.shields.io/badge/OpenStreetMap-Overpass-69B34C?style=for-the-badge&labelColor=34495E&logo=openstreetmap&logoColor=white"/>
<img src="https://img.shields.io/badge/SQLite-WAL_Queue-E67E22?style=for-the-badge&labelColor=34495E&logo=sqlite&logoColor=white"/>
<img src="https://img.shields.io/badge/FFmpeg-H.264-E67E22?style=for-the-badge&labelColor=34495E&logo=ffmpeg&logoColor=white"/>
<img src="https://img.shields.io/badge/Telegram-Bot_API-229ED9?style=for-the-badge&labelColor=34495E&logo=telegram&logoColor=white"/>
</p>

### Technology Breakdown

| Layer | Technologies |
|---|---|
| **Edge Runtime & AI** | Python 3.11+, LightGBM, Scikit-Learn, PyTorch Bi-LSTM, ONNX Runtime, SciPy, NumPy, TreeSHAP |
| **Web & 3D GIS** | Next.js 16.2, React 19.2, Tailwind CSS 4, Three.js, Recharts, Leaflet, OpenStreetMap, Overpass API |
| **Storage, Media & Operations** | SQLite3 / `better-sqlite3` (WAL), Picamera2, OpenCV, FFmpeg / FFprobe, WebSockets, Telegram Bot API, SMTP STARTTLS, Twilio (optional) |

---

## 📶 Validation Results

<table>
  <thead>
    <tr>
      <th>Phase / Component</th>
      <th>Evaluation Dataset / Split</th>
      <th>Measured Performance</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="3" align="center"><strong>PUBLIC BENCHMARKS</strong></td>
    </tr>
    <tr>
      <td><strong>Phase 1: Rash Driving Classification (<code>LightGBM</code>, 6-class)</strong></td>
      <td>IISER Bhopal Telemetry (26,088 windows)</td>
      <td><strong>87.29% Accuracy</strong>, <strong>0.8303 Macro F1</strong> (TOPSIS Rank #1 of 12)</td>
    </tr>
    <tr>
      <td><strong>Phase 2: Crash Detection (<code>Bi-LSTM + CSI</code>, 0.50 : 0.50)</strong></td>
      <td>IISER Bhopal Augmented Corpus (37,268 windows)</td>
      <td><strong>99.30% Accuracy</strong>, <strong>98.83% F1-Score</strong>, <strong>98.03% Recall</strong>, <strong>0.15% FPR</strong></td>
    </tr>
    <tr>
      <td><strong>Phase 2: Cross-Domain Generalization (<code>Bi-LSTM + CSI</code>)</strong></td>
      <td>Hugging Face VZCrash (10% adapted, 12,920 test windows)</td>
      <td><strong>78.67% Accuracy</strong>, <strong>0.7147 AUC-ROC</strong> (up from <code>0.5489</code> zero-shot)</td>
    </tr>
    <tr>
      <td colspan="3" align="center"><strong>IN-VEHICLE SENSOR DATASET (HYUNDAI CRETA + SMARTELEX ISM330DHCX)</strong></td>
    </tr>
    <tr>
      <td><strong>Phase 1: Rash Driving Deterrence (<code>LightGBM</code>, Binary)</strong></td>
      <td>Physical IMU Test Split (457 windows)</td>
      <td><strong>99.78% Accuracy</strong>, <strong>99.78% Macro F1</strong> (<code>0.9939</code> TOPSIS)</td>
    </tr>
    <tr>
      <td><strong>Phase 2: Hybrid Fusion Gate (<code>0.60 Bi-LSTM + 0.40 CSI</code>, τ = 0.46)</strong></td>
      <td>Physical IMU Test Split (406 unseen windows)</td>
      <td><strong>87.93% Accuracy</strong>, <strong>80.45% Recall</strong> (89.25% val), <strong>81.37% F1</strong>, <strong>0.8841 AUC-ROC</strong></td>
    </tr>
    <tr>
      <td><strong>Kinematic Safeing Barrier (<code>a_res ≥ 16.0 m/s²</code>)</strong></td>
      <td>210 physical rough-road shock trials</td>
      <td><strong>0.00% False Positive Rate</strong> (0/210 false alarms)</td>
    </tr>
    <tr>
      <td><strong>Edge Runtime &amp; Closed-Loop Rescue</strong></td>
      <td>Raspberry Pi 4 ARM64 CPU &amp; LTE / Wi-Fi</td>
      <td><strong>12.49 ms</strong> full loop (1.82 ms features, &lt;5 ms ONNX); <strong>&lt;2.5 s</strong> dispatch; <strong>4.2 s</strong> offline sync</td>
    </tr>
  </tbody>
</table>

---

## 🛰️ Live Dashboard & API Reference

The IntelliCrash web portal is built with Next.js 16 and runs on port `3000`. It provides role-based access through scrypt-hashed credentials and cookie-based sessions for `owner`, `responder`, and `engineer` roles.

| Tab | What It Provides |
|---|---|
| **Live Cockpit** | 20 Hz WebSocket telemetry, live waveforms, Three.js 3D vehicle twin (`Car3D`), Pi CPU/RAM/disk monitoring, and automatic `recorded_clips.json` fallback in offline backup mode. |
| **Incident Dossiers** | Verified crash archive featuring `P_final`, CSI breakdown, peak acceleration, and dispatch audit timeline. |
| **Forensic Dashcam** | Authenticated HTML5 video playback with `HTTP 206` range-based seeking and `UPLOADED`, `ON PI ONLY`, and `NO CLIP` status indicators. |
| **GPS & GIS Map** | Leaflet + OpenStreetMap visualization, live vehicle and crash markers, 3-server Overpass hospital lookup with 7-day / 60-day disk caching, and Demo / Live GPS toggle (`demo_config.json`). |
| **Emergency Alerts** | Multi-channel alert log and Hospital Acknowledgement Board tracking `REQUESTED`, `ACCEPTED` (with ETA), `DECLINED`, and `TIMEOUT` states. |
| **Vehicle & Health** | Owner medical profile, emergency contact, vehicle information, and edge-device diagnostics. |
| **Capstone Team** | Project metadata and team roster. |

<details>
<summary><strong>REST & WebSocket Endpoints (Click to Expand)</strong></summary>
  
| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/ingest` | `POST` | `x-ingest-key` | Store-and-forward batch sync (sessions, telemetry, crashes, alerts) |
| `/api/evidence?name=` | `POST` | `x-ingest-key` | Atomic `.part` upload of H.264 MP4 evidence clips (max 200 MB) |
| `/api/evidence/[name]` | `GET` | Session | Authenticated video stream with `206 Partial Content` range support |
| `/api/dispatch` | `POST`, `GET` | `x-ingest-key` | Register hospital requests and poll response / ETA |
| `/api/ack` | `GET`, `POST` | One-time token | Hospital Accept (with ETA) or Cannot-serve confirmation |
| `/api/incidents` | `GET` | Session | Query crash dossiers, alerts, dispatch history, and stats |
| `/api/hospitals` | `GET` | Session | Overpass nearest-hospital lookup with retry backoff & disk cache |
| `/api/profile` | `GET`, `PUT` | Session | Read or update owner medical & vehicle profile |
| `/api/auth/*` | `POST`, `GET` | Public / Session | `register`, `login`, `logout`, `me` |
| `ws://<PI-IP>:8765` | WebSocket | LAN / Hotspot | ~20 Hz live IMU, GPS, model scores, and Pi health telemetry |

</details>

> Dashboard snapshots showcasing the key interfaces and real-time monitoring capabilities are included in the project report.

---

## 🚀 Getting Started

Expand each step below for step-by-step configuration and setup. 
**Prerequisites:** 64-bit Raspberry Pi OS (`ffmpeg`, `python3-picamera2`), and Node.js 20.9+ on your dashboard workstation.

<details>
<summary><strong>Step 1. Raspberry Pi Edge Node Setup (<code>edge/</code>)</strong></summary>

1. Enable **I2C**, **Serial Port hardware** (disable serial login shell), and **Camera** using `sudo raspi-config`.
2. Install system packages, clone the repo, and create the virtual environment (`--system-site-packages` keeps `picamera2` accessible):

```bash
sudo apt-get update && sudo apt-get install -y i2c-tools python3-venv python3-pip python3-picamera2 ffmpeg
git clone https://github.com/Smarth2005/IntelliCrash.git
cd IntelliCrash/edge

python3 -m venv --system-site-packages ~/intelli-crash-venv
source ~/intelli-crash-venv/bin/activate

pip install numpy scipy onnxruntime joblib scikit-learn lightgbm smbus2 pyserial websockets requests opencv-python-headless RPi.GPIO
```

3. Configure credentials & public dashboard link in `edge/.env`:

```bash
cp .env.example .env
nano .env
```

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_DRIVER_CHAT_ID`, SMTP fields (`HOSPITAL_EMAIL`, `SENDER_EMAIL`, `SENDER_PASSWORD`), and `DASHBOARD_PUBLIC_URL=http://<LAPTOP-IP>:3000`.

</details>

<details>
<summary><strong>Step 2. Next.js Web Dashboard Setup (<code>dashboard/</code>)</strong></summary>

1. Copy `.env.local.example` and configure the Pi stream & shared ingest key:

```bash
cd IntelliCrash/dashboard
cp .env.local.example .env.local
```

Edit `dashboard/.env.local`:

```ini
NEXT_PUBLIC_PI_WS_URL=ws://<PI-IP>:8765
INGEST_KEY=intellicrash-demo-key
```

2. Install dependencies and start the server (listens on `0.0.0.0:3000`):

```bash
npm install
npm run dev
```

3. Open `http://localhost:3000`, create an account, and restart `npm run dev` whenever `.env.local` changes.
4. **Windows firewall:** Allow port `3000` (Admin Command Prompt):

```bat
netsh advfirewall firewall add rule name="IntelliCrash 3000" dir=in action=allow protocol=TCP localport=3000
```

</details>

<details>
<summary><strong>Step 3. Headless Run via Raspberry Pi Connect</strong></summary>

**Raspberry Pi Connect** (`https://connect.raspberrypi.com`) gives you remote shell/desktop access to the Pi inside the vehicle over the internet. Because live telemetry (`:8765`) and clip uploads (`:3000`) travel over local LAN, keep **both the Pi and dashboard laptop on the same Wi-Fi or mobile hotspot**:

1. Check IPs on the shared network:
   - On Pi (via Pi Connect terminal): `hostname -I` → `<PI-IP>`
   - On Laptop: `ipconfig` (Windows) or `ip a` (Linux) → `<LAPTOP-IP>`
2. Update `NEXT_PUBLIC_PI_WS_URL=ws://<PI-IP>:8765` in `dashboard/.env.local` and restart `npm run dev`.
3. Confirm `DASHBOARD_PUBLIC_URL=http://<LAPTOP-IP>:3000` in `Raspberry/.env`.
4. Launch the edge daemon on the Pi (`--ingest-key` must equal `INGEST_KEY`):

```bash
source ~/intelli-crash-venv/bin/activate
cd ~/IntelliCrash/edge

# Live vehicle testbed mode
python raspberry_pi_node.py --live --dashboard-url http://<LAPTOP-IP>:3000 --ingest-key intellicrash-demo-key

# Indoor demo mode (adds fallback campus pin tagged DEMO if GPS has no sky fix)
python raspberry_pi_node.py --live --dashboard-url http://<LAPTOP-IP>:3000 --demo-location 30.35487,76.36954
```

**Verify:** Pi prints `dashboard sync OK` and `evidence uploaded: <clip>.mp4`; Laptop Cockpit clears the `BACKUP MODE` banner and displays live gauges.

</details>

<details>
<summary><strong>Step 4. Quick Testing Without Raspberry Pi Hardware</strong></summary>

- **Replay a recorded IMU session:**
  ```bash
  python edge/raspberry_pi_node.py --replay "hardware/latest sensor data/imu_session_0006.csv" --dashboard-url http://localhost:3000
  ```
- **Test Dashcam upload & playback (`--clear` removes the sample):**
  ```bash
  cd dashboard
  python scripts/add_sample_crash.py ../sample_incident_clip.mp4
  ```

</details>

<br>

🐞 **Troubleshooting**

<details>
<summary><strong>Common Issues & Fixes</strong></summary>

| Symptom | Cause & Fix |
|---|---|
| `dashboard sync OFFLINE (URLError / TimeoutError)` | Pi and laptop are on different networks, IP changed, or firewall blocks TCP `3000`. |
| `HTTP 401 - wrong ingest key` | Match `--ingest-key` (or `INTELLICRASH_INGEST_KEY`) to `INGEST_KEY` in `dashboard/.env.local`. |
| Live Cockpit stays in `BACKUP MODE` | Set `NEXT_PUBLIC_PI_WS_URL=ws://<PI-IP>:8765`, restart `npm run dev`, confirm Pi node is running. |
| Clip stays `ON PI ONLY` or won't play | Install `ffmpeg` on Pi (`sudo apt-get install -y ffmpeg`) so clips transcode to H.264 `yuv420p` MP4. |
| Overpass hospital lookup fails indoors | Map auto-falls back to cached hospitals or the pinned Patiala list (`demo_config.json`). |

</details>

---

## 📚 Documentation & References

For complete project details, refer to the **[Project Report](docs/final_deliverables/Final%20Report%20CPG%20257.pdf)**.

Research papers referred to during the literature review are listed under **[Works Cited](docs/research_papers/)**.

---

## 👥 Team & Acknowledgements

This project was developed as a Capstone Project under **CPG No. 2026-257** at the Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology (TIET), Patiala, during the academic year 2026–27, under the mentorship of **Dr. Vibha Jain**.

<p align="center">
  <img src="docs/assets/cpg.png" width="15%" alt="Thapar Institute of Engineering and Technology CPG"/>
  <br/>
  <strong><em>Seeking Excellence Together</em></strong>
</p>

<br>

<p align="center"><strong>Capstone Team</strong></p>

<table align="center">
  <tr>
    <th>Team Member</th>
    <th>Contribution</th>
  </tr>
  <tr>
    <td>Smarth Kaushal</td>
    <td>ML & Predictive Modeling Lead</td>
  </tr>
  <tr>
    <td>Jasjot Singh</td>
    <td>Hardware & Circuit Prototyping Lead</td>
  </tr>
  <tr>
    <td>Hitesh Kumar</td>
    <td>Sensor Integration & Hardware Design</td>
  </tr>
  <tr>
    <td>Himesh Jindal</td>
    <td>Hardware–Software Integration</td>
  </tr>
  <tr>
    <td>Divyam Bansal</td>
    <td>Dashboard & Web Interface Lead</td>
  </tr>
</table>





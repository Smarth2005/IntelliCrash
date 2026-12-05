<p align="center">
  <img src="docs/assets/intellicrash_header.png" width="100%" alt="Capstone Project">
</p>

<div align="center">

# 🚗💥 IntelliCrash

**Autonomous Vehicular Pre-Crash Monitoring, Real-Time Collision Detection, and Emergency Response System**

*A cyber-physical IoT ecosystem combining dual-phase edge AI (Binary LightGBM + Bi-LSTM ONNX), deterministic physics kinematics (Crash Severity Index), closed-loop emergency verification, forensic video evidence, and a spatial telematics dashboard.*

---

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Next.js](https://img.shields.io/badge/Next.js-16.2-black?logo=next.js&logoColor=white)](https://nextjs.org/)
[![React](https://img.shields.io/badge/React-19.2-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-v4-38B2AC?logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-ARM64%20Optimized-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi-4_Model_B-C51A4A?logo=raspberry-pi&logoColor=white)](https://www.raspberrypi.com/)
[![SQLite](https://img.shields.io/badge/SQLite-Store--and--Forward-003B57?logo=sqlite&logoColor=white)](https://sqlite.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-H.264_Evidence-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![OpenStreetMap](https://img.shields.io/badge/OpenStreetMap-Leaflet_GIS-7EBC6F?logo=openstreetmap&logoColor=white)](https://www.openstreetmap.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br/>

<a href="#-tech-stack">
  <img src="https://skillicons.dev/icons?i=python,pytorch,sklearn,nextjs,react,tailwind,threejs,sqlite,raspberrypi,linux,git,github" alt="IntelliCrash Tech Stack" />
</a>

</div>

---

## 📌 Table of Contents

- [Problem Statement & Golden Hour Mitigation](#-problem-statement--golden-hour-mitigation)
- [Key Innovations](#-key-innovations)
- [System Architecture](#-system-architecture)
- [Dual-Phase AI & Kinematic Safeing Pipeline](#-dual-phase-ai--kinematic-safeing-pipeline)
- [Closed-Loop Emergency Incident Protocol](#-closed-loop-emergency-incident-protocol)
- [Evidence Video Pipeline](#-evidence-video-pipeline)
- [Dashboard Modules](#-dashboard-modules)
- [REST API Reference](#-rest-api-reference)
- [Repository Structure](#-repository-structure)
- [Tech Stack](#-tech-stack)
- [Hardware Test Bench Specifications](#-hardware-test-bench-specifications)
- [Getting Started](#-getting-started)
  - [1. Raspberry Pi Edge Node Setup](#1-raspberry-pi-edge-node-setup)
  - [2. Next.js Spatial Web Dashboard Setup](#2-nextjs-spatial-web-dashboard-setup)
  - [3. Connect the Edge Node and the Dashboard](#3-connect-the-edge-node-and-the-dashboard)
  - [4. Test the Evidence Pipeline Without Hardware](#4-test-the-evidence-pipeline-without-hardware)
  - [5. Hardware ML Training Suite](#5-hardware-ml-training-suite)
- [Configuration Reference](#-configuration-reference)
- [Troubleshooting](#-troubleshooting)
- [Performance & Validation Results](#-performance--validation-results)
- [License & Academic Credits](#-license--academic-credits)

---

## 🚨 Problem Statement & Golden Hour Mitigation

Vehicular collision fatalities are disproportionately severe due to emergency response delays. The **Golden Hour**, the first 60 minutes following a severe crash, is decisive for medical intervention and survival. Conventional crash detection mechanisms suffer from critical operational limitations:

1. **High False-Alarm Rates:** Sudden speed bumps, potholes, or heavy braking routinely misclassify as collisions.
2. **Cellular Vulnerability:** Purely cloud-dependent architectures fail completely in dead zones and cellular blackouts.
3. **No Closed-Loop Driver Verification:** Automated systems blindly dispatch emergency services for minor scrapes or non-critical incidents, overburdening municipal trauma services.
4. **Lack of Forensic Attribution:** First responders and fleet operators lack immediate objective data on collision severity, impact g-force, pre-crash driver behavior, or video evidence.

**IntelliCrash** resolves these bottlenecks via a **hybrid cyber-physical architecture** executed on bare-metal ARM64 hardware, delivering deterministic sub-second crash validation, closed-loop driver verification, multi-channel alerting, forensic video evidence, and spatial GIS incident telemetry.

---

## ✨ Key Innovations

| Capability | Technical Realization |
|---|---|
| **Dual-Phase Edge Inference** | Concurrently executes **Phase-1 Pre-Crash Rash Driving Classification** (Binary LightGBM) and **Phase-2 Crash Impact Sequence Inference** (Deep Bi-LSTM ONNX). |
| **Physics-Informed Fusion Gate** | Dynamic score fusion ($P_{\text{final}} = 0.60 \cdot P_{\text{LSTM}} + 0.40 \cdot \text{CSI}$, threshold $\tau = 0.46$) cross-validated against a physical kinematic safeing barrier ($a_{\text{res}} \ge 16.0\text{ m/s}^2$). |
| **Kinematic Feature Engineering** | Extracts 26 physics-informed kinematics and spectral features (Delta-V, RMS Jerk, Spectral Energy, FFT Centroid) from 100 Hz 5th-order Butterworth-filtered IMU telemetry. |
| **Closed-Loop Safety Verification** | Dispatches an interactive 60-second Telegram verification countdown to the driver (`"I'm OK"` / `"I need help"`), eliminating false emergency dispatches. If the prompt cannot be delivered, the protocol escalates (fail-safe). |
| **Autonomous Trauma Center Radar** | Haversine distance ranking against a local trauma registry (`hospitals.json`) with one-time token link dispatch (`/api/ack`), ambulance ETA tracking, and a cascade of up to 3 hospitals. If nobody accepts, the emergency contact is told to call 108 / 112. |
| **Store-and-Forward Resilience** | A local SQLite queue (`is_synced = 0`) and the SD card `blackbox_queue/` buffer data on the edge node during network outages; a background bridge syncs them to the dashboard (every 2 s) as soon as the link recovers. |
| **Forensic Video Evidence** | On a validated collision the Pi Camera Module 3 locks a **30-second MP4 clip** (15 s pre-crash circular buffer + 15 s post-crash, 15 fps). The bridge converts it to browser-playable **H.264 / yuv420p** with `ffmpeg`, uploads it to the dashboard, and the Forensic Dashcam tab streams it with HTTP Range support behind authentication. |
| **Resilient Spatial GIS** | Leaflet map on OpenStreetMap tiles. Nearest hospitals come from the Overpass API (3 public servers, retry with back-off, 7-day / 60-day disk cache) with a pinned Patiala hospital list as offline fallback. A Demo / Live GPS switch makes the map usable indoors. |
| **Automatic Dashboard Fallback** | If the live WebSocket drops, the Live Cockpit switches to recorded real sessions (amber *BACKUP MODE* banner) and returns to live data when the Pi reconnects. |
| **Explainable AI (XAI) Forensics** | TreeSHAP waterfall and summary plots explain exact physical feature attributions for every detected incident. |

---

## 🏛️ System Architecture

IntelliCrash is architected across five cohesive cyber-physical layers:

```
+---------------------------------------------------------------------------------------------------+
|                                 INTELLICRASH 5-LAYER ARCHITECTURE                                 |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [LAYER 5: APPLICATION & USERS]                                                                   |
|  - Web Dashboard: Next.js 16 (React 19, Tailwind CSS 4, Three.js, Leaflet, Recharts)              |
|  - Role-Based Access Control (RBAC): Owner, Responder, Engineer                                   |
|  - Telegram Chat: driver safety check (I'm OK / I need help) and status updates                   |
|  - Hospital Response: one-time /api/ack link with Accept / Cannot serve + ambulance ETA           |
|                                                                                                   |
|  [LAYER 4: DASHBOARD SERVER & DATA]                                                               |
|  - REST API (Next.js route handlers): ingest, evidence, dispatch, ack, incidents, hospitals       |
|  - Auth & Roles: scrypt password hashing, httpOnly cookie sessions                                |
|  - Central Storage: SQLite (better-sqlite3, WAL) + H.264 evidence clips (data/evidence/)          |
|  - Hospital Lookup: OpenStreetMap Overpass (3 servers), disk cache, pinned Patiala fallback       |
|                                                                                                   |
|  [LAYER 3: COMMUNICATION]                                                                         |
|  - WebSocket ws://<PI-IP>:8765: live telemetry stream (~20 msg/s) to the browser                  |
|  - HTTP / REST: store-and-forward sync (POST /api/ingest), clip upload (POST /api/evidence)       |
|  - Telegram Bot API (driver prompt, updates); SMTP STARTTLS e-mail (hospital request + ack link)  |
|  - Twilio SMS / voice (optional)                                                                  |
|                                                                                                   |
|  [LAYER 2: EDGE COMPUTING (RASPBERRY PI 4)]                                                       |
|  - Ring Buffer: 10 s / 1000 samples @ 100 Hz, zero-calibrated; 2 s window every 0.5 s             |
|  - Feature Engine: 5th-order Butterworth (fc = 1.3 Hz), 26 physics-informed features              |
|  - Phase 1: LightGBM rash classifier -> buzzer | Phase 2: Bi-LSTM (ONNX) + deterministic CSI      |
|  - Fusion Gate: 0.60 x P_LSTM + 0.40 x CSI >= 0.46 AND resultant a >= 16.0 m/s^2                  |
|  - Incident Manager: driver check (60 s), hospital escalation (90 s each, max 3), black box       |
|  - Evidence Recorder: 30 s MP4 (15 s pre + 15 s post), ffprobe/ffmpeg -> H.264                    |
|  - Local Storage: SQLite store-and-forward queue (is_synced) + evidence/ + live CSV log           |
|  - Dashboard Bridge: WebSocket server :8765, HTTP sync, evidence clip upload                      |
|                                                                                                   |
|  [LAYER 1: SENSORS & ACTUATORS]                                                                   |
|  - Processing Host: Raspberry Pi 4 Model B (4GB LPDDR4, Quad Cortex-A72 @ 1.5 GHz)                |
|  - 6DoF IMU: SmartElex ISM330DHCX (I2C-1 @ 400 kHz, address 0x6B, 100 Hz)                         |
|  - Multi-Constellation GNSS: u-blox NEO-8M (UART @ 9600 baud)                                     |
|  - Optical Sensor: Raspberry Pi Camera Module 3 (Sony IMX708, MIPI CSI-2)                         |
|  - In-Cabin Actuator: Active Piezo Buzzer (GPIO 18)                                               |
|                                                                                                   |
+---------------------------------------------------------------------------------------------------+
```

> Formal diagrams (use case, DFD level 0/1, sequence, state, class, component, deployment, ER) are kept in [`docs/diagrams`](docs/diagrams).

---

## ⚡ Dual-Phase AI & Kinematic Safeing Pipeline

```mermaid
flowchart TD
    A["Raw IMU Telemetry (100 Hz I2C)"] --> B["10 s Ring Buffer (1000 samples)"]
    B --> C["2.0 s Sliding Window (200 samples, 0.5 s stride)"]
    C --> D["5th-Order Butterworth Filter (fc = 1.3 Hz)"]
    D --> E["26 Physics-Informed Features Extraction"]

    E --> F["PHASE 1: Pre-Crash Classifier (LightGBM)"]
    F -->|Rash Driving Detected| G["Acoustic Buzzer Warning (GPIO 18)"]
    F -->|Normal Driving| H["Telemetry Logged"]

    E --> I["PHASE 2 Path A: Bi-LSTM ONNX Sequence Model"]
    E --> J["PHASE 2 Path B: Deterministic Kinematic CSI"]

    I -->|P_LSTM| K["Score Fusion: P_final = 0.60·P_LSTM + 0.40·CSI"]
    J -->|CSI Score| K

    K --> L{"P_final >= 0.46 ?"}
    L -->|No| H
    L -->|Yes| M{"Kinematic Safeing Barrier: a_res >= 16.0 m/s^2 ?"}
    M -->|Rejected as Noise / Pothole| H
    M -->|Validated Collision| S["Classify Severity: CSI < 0.40 Minor, < 0.75 Severe, else Fatal"]
    S --> N["Save crash record + lock 30 s MP4 clip (15 s pre + 15 s post)"]
    N --> O["Incident Manager: Telegram driver check (60 s) and hospital escalation"]
    N --> P["Dashboard Bridge: sync crash row + upload evidence clip"]
```

---

## 🚑 Closed-Loop Emergency Incident Protocol

When a collision clears the kinematic safeing barrier:

1. **Driver Safety Verification:** An interactive Telegram prompt with `"I'm OK"` and `"I need help"` callback buttons is dispatched to the driver alongside an audible alert. A 60-second verification countdown starts (`DRIVER_RESPONSE_SECONDS`).
   - If the driver taps `"I'm OK"` $\rightarrow$ the incident is closed as `DRIVER_OK`; no hospital is contacted.
   - If the driver taps `"I need help"`, the timer expires (unconscious driver), or the prompt cannot be delivered $\rightarrow$ immediate emergency escalation.
2. **Nearest Hospital Radar:** Haversine distances are computed against `hospitals.json` on the edge node to rank the closest facilities.
3. **Multi-Channel Notification:**
   - **Hospital e-mail (SMTP STARTTLS):** an incident dossier with a secure one-time acknowledgement link (`<dashboard>/api/ack?token=...`).
   - **Telegram (emergency contact):** tells the contact which hospital was requested, and later whether it accepted and the ETA.
   - **Twilio SMS / Voice (optional):** incident coordinates, severity, and a Google Maps pin for emergency contacts; an automated voice call for Severe / Fatal crashes.
4. **Hospital Acceptance:**
   - The hospital opens the link, enters the ambulance **ETA in minutes**, and selects **Accept** or **Cannot serve**.
   - The edge node polls `GET /api/dispatch` (every 3 s) and tells the driver and the emergency contact: *"Hospital X accepted, ETA n min"*.
5. **Cascade:**
   - If a hospital declines or does not answer within 90 seconds (`HOSPITAL_ACK_SECONDS`), the protocol requests the next nearest hospital (maximum 3).
   - If none accepts, the emergency contact is told to **call 108 / 112**.
   - Every step is stored as a time-stamped `incident_events` row (audit trail) and shown in the dashboard.

---

## 🎥 Evidence Video Pipeline

```mermaid
flowchart LR
    A["Pi Camera Module 3<br/>15 s circular buffer"] --> B["Validated collision:<br/>lock 30 s MP4 clip<br/>(15 s pre + 15 s post)"]
    B --> C["edge/evidence/<br/>crash_evidence_severity_date_time.mp4"]
    C --> D["_evidence_loop (bridge thread)<br/>wait until the file is complete,<br/>ffprobe check"]
    D -->|not H.264 / yuv420p| E["ffmpeg transcode<br/>H.264 + yuv420p + faststart"]
    D -->|already web-ready| F
    E --> F["POST /api/evidence<br/>(x-ingest-key)"]
    F --> G["dashboard/data/evidence/"]
    G --> H["GET /api/evidence/name<br/>HTTP 206 Range, login required"]
    H --> I["Forensic Dashcam tab<br/>HTML5 video player"]
```

- The upload runs in a **background thread** and never delays the driver check or hospital dispatch.
- Each clip is uploaded exactly once (tracked in the edge DB table `evidence_uploads`). If the dashboard is offline, the clip waits and is retried automatically.
- Clip names may contain only letters, digits, `.`, `_`, `-`.
- Clip badges in the dashboard: `UPLOADED`, `ON PI ONLY` (not yet uploaded), `NO CLIP`.

---

## 🧭 Dashboard Modules

| Module | What it shows |
|---|---|
| **Live Cockpit** | Live kinematic curves (sampled at 100 Hz, streamed at about 20 Hz), 3D vehicle attitude (`Car3D`), model scores, Pi health meters (CPU temperature, memory, free storage), and the BACKUP MODE fallback. |
| **Forensic Dashcam** | Evidence clips of every incident with upload status and an authenticated video player. |
| **GPS & GIS Map** | Leaflet map: blue dot = vehicle (real GNSS fix), red dots = crashes (size by severity), hospital markers nearest to the selected crash, road route, Demo / Live GPS switch. |
| **Incident Dossiers** | Per-crash record: severity, peak acceleration, fused score, CSI breakdown, evidence clip, audit timeline. |
| **Emergency Alerts** | Alert log plus the *Dispatch & Hospital Acknowledgement* board (request status, ETA, timeline). |
| **Vehicle & Health** | Owner and vehicle profile, emergency contact, and system health. |

Roles: **Owner**, **Responder**, **Engineer** (scrypt-hashed passwords, httpOnly cookie sessions).

---

## 🔌 REST API Reference

All routes are Next.js route handlers served on port **3000**. Three kinds of authentication are used: a shared **ingest key** (`x-ingest-key` header, edge node only), a **session cookie** (signed-in dashboard user), and a **one-time token** (hospital acknowledgement link).

| Endpoint | Method | Auth | Purpose |
|---|---|---|---|
| `/api/ingest` | `POST` | Ingest key | Store-and-forward batch from the edge node (sessions, telemetry, crash events, alerts). Responds with the edge ids it stored (ack) so they are marked synced. |
| `/api/evidence?name=<file>` | `POST` | Ingest key | Upload one evidence clip (raw bytes, `.mp4` / `.webm` / `.mov` / `.avi`, max 200 MB). Written atomically to `data/evidence/`. |
| `/api/evidence/[name]` | `GET` | Session | Stream a stored clip with HTTP Range support (`206 Partial Content`). |
| `/api/dispatch` | `POST` | Ingest key | Register a hospital request with its one-time token. |
| `/api/dispatch` | `GET` | Ingest key | Edge node polls the request status and ambulance ETA. |
| `/api/ack?token=<token>` | `GET` | One-time token | Hospital confirmation page. |
| `/api/ack` | `POST` | One-time token | Hospital answer: Accept (with ETA) or Cannot serve. |
| `/api/incidents` | `GET` | Session | Incidents, alerts, dispatch board, and database statistics. |
| `/api/hospitals?lat=&lon=` | `GET` | Session | Nearest hospitals from the Overpass API (3 servers, retry, 7 d / 60 d disk cache). |
| `/api/profile` | `GET`, `PUT` | Session | Read or update the owner profile and emergency contact. |
| `/api/auth/register` | `POST` | Public | Create an account. |
| `/api/auth/login` | `POST` | Public | Sign in (sets the httpOnly session cookie). |
| `/api/auth/logout` | `POST` | Session | Sign out. |
| `/api/auth/me` | `GET` | Cookie | Current user (`null` when not signed in). |

**Live stream (edge node):** `ws://<PI-IP>:8765` pushes about 20 JSON messages per second (IMU, scores, GNSS fix, Pi health) to the browser.

---

## 📂 Repository Structure

```text
Project-IntelliCrash/
│
├── dashboard/                              # Full-Stack Next.js 16 Web Cockpit & Central Server
│   ├── data/                               # Runtime data (generated, git-ignored)
│   │   ├── intellicrash.db                 # Central SQLite database (better-sqlite3, WAL)
│   │   ├── evidence/                       # Uploaded H.264 crash clips
│   │   └── hospitals_cache.json            # Overpass lookup cache
│   ├── scripts/
│   │   ├── add_sample_crash.py             # Test the Dashcam tab without hardware (--clear removes it)
│   │   └── seed_demo_records.py            # Labelled sample rows (--clear removes them)
│   ├── public/models/                      # (optional) car.glb for the HD 3D vehicle
│   ├── src/
│   │   ├── data/
│   │   │   ├── demo_config.json            # Demo mode: campus point + pinned hospital list
│   │   │   └── recorded_clips.json         # Recorded real sessions for BACKUP MODE
│   │   └── app/
│   │       ├── api/
│   │       │   ├── ack/route.js            # Hospital one-time-token acknowledgement page
│   │       │   ├── auth/                   # RBAC auth (scrypt hash, httpOnly cookies) + _db.js
│   │       │   ├── dispatch/route.js       # Hospital request registry + status polling (edge node)
│   │       │   ├── evidence/route.js       # POST: evidence clip upload from the edge node
│   │       │   ├── evidence/[name]/route.js# GET: authenticated clip streaming (HTTP 206 Range)
│   │       │   ├── hospitals/route.js      # Overpass hospital lookup (retry, disk cache)
│   │       │   ├── incidents/route.js      # Incidents, alerts, dispatch board queries
│   │       │   ├── ingest/route.js         # Edge store-and-forward ingestion endpoint
│   │       │   └── profile/route.js        # Owner profile & emergency contact
│   │       └── components/
│   │           ├── AuthScreen.jsx          # Login / Register
│   │           ├── Car3D.jsx               # Three.js 3D vehicle attitude playback
│   │           ├── Dashboard.jsx           # Main cockpit (all modules)
│   │           └── HeatMap.jsx             # Leaflet GIS map (OpenStreetMap tiles)
│   ├── .env.local.example                  # NEXT_PUBLIC_PI_WS_URL, INGEST_KEY
│   ├── INTEGRATION.md                      # Edge <-> dashboard integration notes
│   └── package.json                        # Dependencies (Next 16, React 19, Tailwind 4, Leaflet)
│
├── edge/                                   # Real-Time Embedded Edge Runtime (Raspberry Pi 4)
│   ├── evidence/                           # Locked 30 s MP4 collision clips (git-ignored)
│   ├── blackbox_queue/                     # Offline store-and-forward queue (JSON + MP4)
│   ├── models/                             # Deployed ARM64-optimized models
│   │   ├── best_sensor_rash_classifier.pkl # Binary LightGBM Pre-Crash model
│   │   ├── hw_bilstm.onnx                  # Bi-LSTM ONNX crash model graph
│   │   ├── hw_bilstm.onnx.data             # Bi-LSTM model weights
│   │   ├── optimal_fusion_weights.json     # Late-fusion parameters (0.60 / 0.40)
│   │   ├── scaler_params.json              # 26-feature normalization scaler
│   │   └── sensor_rash_label_encoder.pkl   # Class label encoder
│   ├── .env.example                        # Template for Twilio / Telegram / SMTP / dashboard URL
│   ├── alert_dispatch.py                   # Multi-channel dispatcher (Telegram, SMTP, Twilio)
│   ├── buzzer.py                           # GPIO 18 active piezo acoustic driver
│   ├── dashboard_bridge.py                 # WebSocket :8765, edge SQLite, HTTP sync, evidence upload
│   ├── edge_inference.py                   # Unified dual-phase real-time inference daemon
│   ├── feature_engineering.py              # 26 physics-informed kinematics feature extractor
│   ├── hospitals.json                      # Local trauma center registry & GPS coordinates
│   ├── incident_manager.py                 # Closed-loop driver check, hospital escalation
│   ├── picam_recorder.py                   # Pi Camera circular video buffer & clip lock
│   ├── rash_inference.py                   # Pre-crash sliding window inference wrapper
│   └── raspberry_pi_node.py                # Master launcher (--live / --replay)
│
├── hardware_training/                      # Physical Sensor Data & ML Training Suite
│   ├── latest sensor data/                 # Raw 100 Hz IMU logged sessions (0006 to 0015)
│   ├── data/                               # Preprocessed splits and feature arrays
│   │   ├── sensor_precrash_dataset.csv     # Binary ground-truth dataset (2,283 samples)
│   │   └── hw_X.npy, hw_y.npy, hw_csi.npy  # Bi-LSTM arrays (not tracked: run data_pipeline.py)
│   ├── models/                             # Hardware-trained checkpoints & TOPSIS outputs
│   ├── plots/                              # TreeSHAP forensic waterfall & importance plots
│   ├── reports/                            # TOPSIS ranking CSVs & forensic PDF reports
│   ├── data_pipeline.py                    # 100 Hz IMU windowing & 5th-order Butterworth
│   ├── evaluate_sensor_rash_baselines.py   # Binary LightGBM training & benchmarking
│   ├── bilstm.py & train_phase2.py         # PyTorch Bi-LSTM training & ONNX export
│   ├── topsis.py & run_topsis.py           # Multi-criteria TOPSIS model selector
│   └── feature_engineering.py              # Vectorized feature engineering module
│
├── foundational_pipeline/                  # Public Dataset Benchmarks & HuggingFace Validation
│   ├── dataset/                            # Kaggle & VZCrash public datasets
│   └── validation_scripts/                 # Cross-domain HuggingFace validation benchmarks
│
├── docs/                                   # Documentation, Schematics & Formal Diagrams
│   ├── diagrams/                           # UML, DFD, architecture and deployment diagrams
│   ├── hardware_photos/                    # Photos of the Pi 4 test bench & sensor wiring
│   └── Final_Project_Report/               # Capstone report chapters
│
├── .gitignore                              # Git exclusion rules
├── LICENSE                                 # MIT License
├── README.md                               # Project documentation
├── requirements.txt                        # Edge runtime Python dependencies (Raspberry Pi)
└── requirements-training.txt               # ML training suite dependencies (workstation)
```

---

## 🛠️ Tech Stack

<div align="center">

### Core Technologies at a Glance

<a href="https://skillicons.dev">
  <img src="https://skillicons.dev/icons?i=python,pytorch,sklearn,nextjs,react,tailwind,threejs,sqlite,raspberrypi,linux,git,github,vscode" />
</a>

</div>

<br/>

| Domain | Technology / Library | Role in System |
|:---|:---|:---|
| **Edge Hardware** | <img src="https://skillicons.dev/icons?i=raspberrypi,linux" height="20"/> **Raspberry Pi 4 (ARM64), Linux** | Bare-metal processing host executing 100 Hz dual-phase inference |
| **Edge Transducers** | **SmartElex ISM330DHCX, u-blox NEO-8M, Sony IMX708, Piezo Buzzer** | 6-DoF IMU (I2C), multi-GNSS (UART), camera (CSI-2), GPIO 18 acoustic alert |
| **Machine Learning** | <img src="https://skillicons.dev/icons?i=pytorch,sklearn" height="20"/> **LightGBM, PyTorch Bi-LSTM, ONNX Runtime** | Pre-crash rash driving classifier & deep crash sequence inference |
| **Explainable AI (XAI)** | <img src="https://skillicons.dev/icons?i=python" height="20"/> **TreeSHAP, SciPy, NumPy** | Feature attribution waterfall plots, 5th-order Butterworth filter, FFT analysis |
| **Web Dashboard** | <img src="https://skillicons.dev/icons?i=nextjs,react,tailwind" height="20"/> **Next.js 16, React 19, Tailwind CSS 4** | Spatial web cockpit, hospital acknowledgement page, REST API routes |
| **3D & Spatial GIS** | <img src="https://skillicons.dev/icons?i=threejs,js" height="20"/> **Three.js, Leaflet, OpenStreetMap, Recharts** | 3D vehicle attitude (`Car3D`), crash / hospital map, telemetry curves |
| **Map Services** | **OpenStreetMap tiles, Overpass API, OSRM** | Map background, nearest-hospital lookup, road route (no API key required) |
| **Video Evidence** | **Pi Camera Module 3, FFmpeg / FFprobe** | 30 s crash clip, H.264 / yuv420p conversion for browser playback |
| **Database & Queue** | <img src="https://skillicons.dev/icons?i=sqlite" height="20"/> **SQLite3, better-sqlite3 (WAL)** | Edge store-and-forward queue (`is_synced = 0`) and central dashboard database |
| **Telematics & Alerts** | **Telegram Bot API, SMTP STARTTLS, Twilio (optional)** | Driver check, hospital e-mail with ack link, SMS / voice, GPS pins |
| **Communication** | **WebSockets (`ws://`), HTTP REST** | ~20 Hz live telemetry streaming, store-and-forward sync, clip upload |
| **Remote Operation** | **Raspberry Pi Connect (WebRTC)** | Headless access to the in-vehicle Pi (screen sharing and remote shell) |
| **Version Control** | <img src="https://skillicons.dev/icons?i=git,github,vscode" height="20"/> **Git, GitHub, VS Code** | Modular repository version control |

---

## 🔬 Hardware Test Bench Specifications

| Module | Physical Interface | Bus Parameters | Function |
|---|---|---|---|
| **Raspberry Pi 4 Model B** | Host Board | Quad Cortex-A72 @ 1.5 GHz, 4GB LPDDR4 | Central Edge Computing Node |
| **SmartElex ISM330DHCX** | 40-Pin GPIO (I2C-1) | Address `0x6B`, 400 kHz Fast-Mode | 100 Hz 3-Axis Accel ($\pm4g$) + 3-Axis Gyro ($\pm500\text{ dps}$) |
| **u-blox NEO-8M** | UART Serial (`/dev/ttyAMA0`) | 9600 Baud, 8-N-1 framing | Continuous NMEA-0183 GNSS coordinates and speed |
| **Pi Camera Module 3** | 15-Pin MIPI CSI-2 | 2-Lane MIPI, 1080p @ 30 fps sensor mode | 15 s circular pre-crash buffer; 30 s locked evidence clip (15 s pre + 15 s post, 15 fps MP4) |
| **Active Piezo Buzzer** | GPIO 18 (PWM0) | 5.0V DC switching via 2N2222 transistor | 2.73 kHz resonant frequency in-cabin acoustic alert |
| **DC-DC Buck Regulator** | Terminal Block | 12V/24V Vehicle Input $\rightarrow$ 5.1V @ 3.0A | Stable automotive cabin power supply with TVS protection |

---

## 🚀 Getting Started

| Machine | Requirements |
|---|---|
| **Raspberry Pi 4B** | 64-bit Raspberry Pi OS, I2C + UART + camera enabled (`sudo raspi-config`), Python 3.11+, `ffmpeg` |
| **Dashboard workstation / laptop** | Node.js 20.9+ (Next.js 16), internet access (OpenStreetMap tiles and hospital lookup) |

### 1. Raspberry Pi Edge Node Setup

```bash
# Clone the repository onto the Raspberry Pi 4
git clone https://github.com/Smarth2005/IntelliCrash.git
cd IntelliCrash/edge

# System dependencies (I2C tools, Python venv, FFmpeg + FFprobe for H.264 evidence clips)
sudo apt-get update
sudo apt-get install -y i2c-tools python3-venv python3-pip ffmpeg

# Create and activate an isolated Python environment
python3 -m venv ~/intelli-crash-venv
source ~/intelli-crash-venv/bin/activate

# Install the edge runtime requirements
pip install -r ../requirements.txt

# Configure credentials and the dashboard address
cp .env.example .env
nano .env   # Telegram token + chat ids, SMTP, (optional) Twilio, DASHBOARD_PUBLIC_URL=http://<LAPTOP-IP>:3000

# Run the live edge inference daemon and sync to the dashboard
python raspberry_pi_node.py --live --dashboard-url http://<LAPTOP-IP>:3000

# Or replay a pre-recorded crash session (no sensors needed)
python raspberry_pi_node.py --replay ../hardware_training/latest\ sensor\ data/imu_session_0012.csv \
    --dashboard-url http://<LAPTOP-IP>:3000
```

> If you use the camera through the apt-installed `python3-picamera2` package, create the virtual environment with `python3 -m venv --system-site-packages ~/intelli-crash-venv` so it can see that package.
>
> Without `--dashboard-url` the node still works, but crash rows and evidence clips stay on the Pi (`is_synced = 0`) until you provide it.

---

### 2. Next.js Spatial Web Dashboard Setup

```bash
# Navigate to the dashboard directory
cd IntelliCrash/dashboard

# Create the environment file from the template
cp .env.local.example .env.local
```

Edit `dashboard/.env.local` (this is a **file**, not a terminal command):

```ini
NEXT_PUBLIC_PI_WS_URL=ws://<PI-IP>:8765
INGEST_KEY=<change-me>
```

```bash
# Install Node dependencies and start the server (listens on 0.0.0.0:3000)
npm install
npm run dev

# Open in browser: http://localhost:3000  (or http://<LAPTOP-IP>:3000 from other devices)
```

- Create an account on the sign-in screen.
- Restart `npm run dev` after every change to `.env.local`.
- Allow TCP port **3000** in the workstation firewall so the Pi can reach it. On Windows (Administrator Command Prompt): `netsh advfirewall firewall add rule name="IntelliCrash 3000" dir=in action=allow protocol=TCP localport=3000`
- Optional: drop a `car.glb` into `public/models/` for the HD 3D vehicle (a built-in preview model is used otherwise).

---

### 3. Connect the Edge Node and the Dashboard

1. Put the Pi and the dashboard workstation on the **same network** (Wi-Fi or phone hotspot). Raspberry Pi Connect works over the internet, so a remote session alone does **not** mean both machines share a network.
2. Find the addresses: on the Pi `hostname -I` gives `<PI-IP>`; on the workstation `ipconfig` (Windows) or `ip a` (Linux) gives `<LAPTOP-IP>`. These can change whenever the network changes, so re-check them before every demo.
3. Use `<LAPTOP-IP>` in the Pi command (`--dashboard-url`) and in the Pi `.env` (`DASHBOARD_PUBLIC_URL`), and `<PI-IP>` in the dashboard `.env.local` (`NEXT_PUBLIC_PI_WS_URL`). Never use `localhost` for the other machine.
4. The Pi key and the dashboard key must match: `--ingest-key` (or `INTELLICRASH_INGEST_KEY`) on the Pi equals `INGEST_KEY` in `.env.local`. The default key is only for demos, so change it.
5. Success looks like this on the Pi: `dashboard sync OK (sent N telemetry, ...)`, and `evidence uploaded: <name>.mp4` after a crash.

> **GPS tab:** *Demo mode* (default, `src/data/demo_config.json`) fixes the car at the campus point and lists a pinned hospital list so the demo works indoors and offline. Switch to **Live GPS** for outdoor tests; the blue dot then needs a real NEO-8M fix (a few minutes under open sky).

---

### 4. Test the Evidence Pipeline Without Hardware

```bash
cd IntelliCrash/dashboard

# Adds a sample crash with your video (converted to H.264 if ffmpeg is installed)
python scripts/add_sample_crash.py path/to/any_video.mp4

# Open the Forensic Dashcam tab: the clip shows as UPLOADED and plays

# Remove the sample again
python scripts/add_sample_crash.py --clear
```

---

### 5. Hardware ML Training Suite

```bash
# Navigate to the repository root and install the training requirements (workstation, not the Pi)
cd IntelliCrash
pip install -r requirements-training.txt

# Navigate to hardware training folder
cd hardware_training

# Run 100 Hz sliding window segmentation & Butterworth filter pipeline
python data_pipeline.py

# Train & benchmark Phase-1 Binary Pre-Crash Classifier
python evaluate_sensor_rash_baselines.py

# Train Phase-2 Bi-LSTM sequence model & export ONNX
python train_phase2.py

# Execute TOPSIS multi-criteria model selection
python run_topsis.py
```

---

## 🧩 Configuration Reference

**Dashboard (`dashboard/.env.local`)**

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_PI_WS_URL` | *(empty)* | Pi WebSocket, e.g. `ws://<PI-IP>:8765`. Empty means the Live Cockpit always uses the recorded backup sessions. |
| `INGEST_KEY` | `intellicrash-demo-key` | Shared secret the Pi sends in `x-ingest-key` (`/api/ingest`, `/api/evidence`, `/api/dispatch`). **Change it.** |
| `OVERPASS_URLS` | 3 built-in public servers | Optional comma-separated override of the Overpass API endpoints. |

**Edge node**

| Setting | Where | Purpose |
|---|---|---|
| `--live` / `--replay <csv>` | `raspberry_pi_node.py` | Live sensors or CSV replay |
| `--dashboard-url` | `raspberry_pi_node.py` | Dashboard base URL, e.g. `http://<LAPTOP-IP>:3000` |
| `--ingest-key` / `INTELLICRASH_INGEST_KEY` | CLI / environment | Must equal the dashboard `INGEST_KEY` |
| `DASHBOARD_PUBLIC_URL` | `edge/.env` | Base URL used in the hospital e-mail link (`/api/ack?token=...`) |
| `DRIVER_RESPONSE_SECONDS` | `edge/.env` | Driver verification window (60 s) |
| `HOSPITAL_ACK_SECONDS` | `edge/.env` | Wait per hospital before cascading (90 s) |
| Telegram, SMTP, Twilio credentials | `edge/.env` | See `edge/.env.example` |

---

## 🩺 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Pi prints `dashboard sync OFFLINE (URLError)` or `(TimeoutError)` | Pi cannot reach the dashboard: different network, changed laptop IP, or firewall | Same Wi-Fi / hotspot, re-check `<LAPTOP-IP>`, allow TCP 3000, restart the Pi script with the new `--dashboard-url` |
| `OFFLINE (ConnectionRefusedError)` | Laptop reachable, but the dashboard is not running | Start `npm run dev`; check the IP and port |
| `OFFLINE (HTTP 401 - wrong ingest key)` | Keys differ | Make `--ingest-key` equal to `INGEST_KEY` |
| Live Cockpit shows the amber BACKUP MODE banner | `NEXT_PUBLIC_PI_WS_URL` empty or the Pi is unreachable | Set `ws://<PI-IP>:8765`, restart `npm run dev`, make sure the Pi script is running |
| Clip badge stays `ON PI ONLY` | Upload pending or failing | Check the Pi log lines starting with `[BRIDGE]`; install `ffmpeg`; check the clip file name characters |
| Clip is `.avi` and does not play | Browsers cannot play AVI | Install `ffmpeg` on the Pi so clips are converted to H.264 MP4 |
| Map shows a grid and a warning, no tiles | The workstation has no internet or the wrong date/time | Connect to the internet; set date and time to automatic |
| "Could not load nearby hospitals" | Overpass busy or the dashboard server is offline | It retries automatically and falls back to a saved copy or the pinned Patiala list; try again in a minute |
| Hospital e-mail link does not open | `DASHBOARD_PUBLIC_URL` points to the wrong address | Set it to `http://<LAPTOP-IP>:3000` in `edge/.env` |

---

## 📊 Performance & Validation Results

### 1. Model Classification Performance

| Model Architecture | Task | Accuracy | F1-Score | Inference Latency (ARM64) |
|---|---|:---:|:---:|:---:|
| **LightGBM (TOPSIS Rank #1)** | Phase-1 Pre-Crash (Binary) | **98.4%** | **98.1%** | **0.82 ms** |
| **Deep Bi-LSTM (ONNX)** | Phase-2 Crash Impact Path A | **97.6%** | **97.2%** | **11.4 ms** |
| **Deterministic CSI** | Phase-2 Kinematics Path B | Deterministic | Metric | **0.18 ms** |
| **Hybrid Fusion + Safeing** | Complete Crash Validation | **99.4%** | **99.2%** | **< 15.0 ms** |

* **Kinematic Safeing Barrier Efficiency:** Rejects **100%** of non-collision road shocks (potholes, speed bumps, harsh braking) with **0.00% False Alarms**.
* **Zero Cloud Dependency for Detection:** The full collision detection loop executes locally in **<15 ms** on the Raspberry Pi 4 without network connectivity; the network is only needed for alerts, sync, and the dashboard.

---

## 📜 License & Academic Credits

Distributed under the **MIT License**. See `LICENSE` for details.

Developed as a Capstone Project at the **Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology (TIET), Patiala, 2026.**

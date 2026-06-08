# Technical Architecture Document (TAD)
## School CCTV Analytics System v4.0

**Version:** 1.0  
**Date:** 2026  
**Status:** Draft (PRD-aligned)

**Status legend**
- **(Implemented)** — Present in current system.
- **(Requires changes)** — Exists but must be changed per PRD School Demo(Kishore's Doc); why and how stated.
- **(TO BE ADDED)** — Not present; build guide and tools in §12.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Component Architecture](#4-component-architecture)
5. [Data Flow Architecture](#5-data-flow-architecture)
6. [API Architecture](#6-api-architecture)
7. [Database Architecture](#7-database-architecture)
8. [Deployment Architecture](#8-deployment-architecture)
9. [Security Architecture](#9-security-architecture)
10. [Performance Architecture](#10-performance-architecture)
11. [Integration Points](#11-integration-points)
12. [PRD Alignment: Requires Changes & TO BE ADDED](#12-prd-alignment-requires-changes--to-be-added)

---

## 1. System Overview

### 1.1 Purpose
The School CCTV Analytics System is a real-time video analytics platform that processes live CCTV feeds to identify persons, detect security threats, and generate automated alerts. The system uses AI-powered face recognition and body re-identification technologies to provide accurate person identification.

### 1.2 System Characteristics
- **Type**: Real-time video analytics system
- **Architecture Pattern**: Microservices-oriented monolith (modular components)
- **Deployment**: On-premise (single server)
- **Processing Model**: Real-time streaming with frame-by-frame analysis
- **Execution Model**: CPU-only (no GPU required)
- **Scalability**: Vertical scaling (single server, multiple cameras)

### 1.3 Key Technical Decisions
- **CPU-Only Execution**: Reduces hardware costs, easier deployment
- **FAISS Vector Database**: Fast similarity search for embeddings
- **Tiered Recognition**: Face (primary) → Partial face (when partly visible) → Body ReID → Gait (fallback); reduces false positives and improves accuracy when fallback is triggered
- **State-of-the-Art, Permissive Stack**: RT-DETR or OpenVINO for person detection (Apache 2.0); OpenVINO person-reidentification-retail-0277 for body ReID (higher accuracy); InsightFace SCRFD+ArcFace for face; Deep OC-SORT for tracking (MIT); **GaitGraph** for gait recognition (MIT, pose-based GCN)
- **Async I/O**: Non-blocking operations for snapshots, alerts, reviews
- **Zone-Aware Policies**: Optimizes recognition per school area

---

## 2. High-Level Architecture

### 2.1 Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SCHOOL CCTV ANALYTICS SYSTEM                       │
│                              Technical Architecture                          │
└─────────────────────────────────────────────────────────────────────────────┘

                                    ┌──────────────┐
                                    │   IP Camera  │
                                    │  (RTSP Feed) │
                                    └──────┬───────┘
                                           │ RTSP Stream
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │                                              │
                    ▼                                              ▼
        ┌───────────────────────┐                    ┌───────────────────────┐
        │   Video Capture        │                    │   Screen Capture       │
        │   Module               │                    │   Module (Testing)     │
        │   (core/capture.py)    │                    │   (core/capture.py)    │
        └───────────┬────────────┘                    └───────────┬────────────┘
                    │                                              │
                    └──────────────────┬───────────────────────────┘
                                       │ Video Frames (BGR)
                                       ▼
        ┌──────────────────────────────────────────────────────────────────┐
        │                    RUNTIME PROCESSING PIPELINE                    │
        │                         (main.py)                                 │
        ├──────────────────────────────────────────────────────────────────┤
        │                                                                   │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Detection Engine (core/detection.py)                    │   │
        │  │  ├─ Person Detection (RT-DETR/OpenVINO, Apache 2.0)    │   │
        │  │  ├─ Face Detection (InsightFace SCRFD-10G)               │   │
        │  │  └─ Tracking (Deep OC-SORT, MIT)                          │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Detections + Track IDs                   │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Identity Manager (core/identity_manager.py)             │   │
        │  │  ├─ Face Recognition (ArcFace 512-d)                     │   │
        │  │  ├─ Partial-Face Path (visible region → ArcFace)          │   │
        │  │  ├─ Body ReID (OpenVINO 0277, 256-d)                     │   │
        │  │  ├─ Gait Module (GaitGraph GCN → gait descriptor)        │   │
        │  │  ├─ Modality Fusion (face > partial face > body > gait)   │   │
        │  │  ├─ Zone-Aware Policy Engine                             │   │
        │  │  └─ Identity Caching & Locking                            │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Identified Persons                        │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Analytics Engine (core/analytics.py)                     │   │
        │  │  ├─ Suspicious Pair Detection                             │   │
        │  │  └─ Threat Analysis                                       │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Analytics Results                         │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Alert Engine (core/alert_engine.py)                     │   │
        │  │  ├─ Rule Evaluation                                      │   │
        │  │  └─ Multi-Channel Alert Delivery                         │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Alerts                                    │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Review Manager (core/review_manager.py)                │   │
        │  │  ├─ Flag Uncertain Detections                           │   │
        │  │  └─ Async Review Pipeline                               │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Review Entries                            │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Visualizer (core/visualizer.py) — (Impl)                │   │
        │  │  └─ Boxes, Labels; (Req) Zone boundaries (§12.1)         │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ Annotated Frame                           │
        │                      ▼                                           │
        │                    Display (OpenCV Window)                       │
        │                                                                   │
        └──────────────────────────────────────────────────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    │                                      │
                    ▼                                      ▼
        ┌───────────────────────┐  ┌───────────────────────┐  ┌───────────────┐
        │   Face Database       │  │   Body Database       │  │   Gait DB     │
        │   (FAISS + JSON)      │  │   (FAISS + JSON)      │  │   (TO BE ADDED)│
        │   - 512-d embeddings  │  │   - 256-d (0277)      │  │   - gait vecs  │
        │   - Multi-template    │  │   - Multi-view        │  │   - metadata  │
        └───────────────────────┘  └───────────────────────┘  └───────────────┘
                    │                          │                        │
                    └──────────────────────────┴──────────────────────────┘
                                       │
                                       ▼
        ┌──────────────────────────────────────────────────────────────────┐
        │                      BACKEND API SERVER                           │
        │                      (api_server.py)                              │
        ├──────────────────────────────────────────────────────────────────┤
        │                                                                   │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  FastAPI Application                                     │   │
        │  │  ├─ REST API Endpoints (43 endpoints)                   │   │
        │  │  ├─ WebSocket Endpoints (/ws/alerts)                     │   │
        │  │  ├─ Static File Serving (/api/snapshots, /api/body_images)│ │
        │  │  └─ CORS Middleware                                      │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ HTTP/WebSocket                            │
        │                      ▼                                           │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  API Handlers                                           │   │
        │  │  ├─ Identity Management                                 │   │
        │  │  ├─ Review System                                       │   │
        │  │  ├─ Alert Management                                    │   │
        │  │  ├─ System Configuration                                │   │
        │  │  └─ Streaming                                           │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │ JSON Responses                            │
        │                      ▼                                           │
        └──────────────────────────────────────────────────────────────────┘
                                       │
                                       │ HTTP (Port 8000)
                                       ▼
        ┌──────────────────────────────────────────────────────────────────┐
        │                      FRONTEND DASHBOARD                           │
        │                      (React + TypeScript)                          │
        ├──────────────────────────────────────────────────────────────────┤
        │                                                                   │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  React Application (Vite)                                 │   │
        │  │  ├─ React Router (Navigation)                             │   │
        │  │  ├─ React Query (Data Fetching)                           │   │
        │  │  ├─ Zustand (State Management)                            │   │
        │  │  └─ Ant Design (UI Components)                            │   │
        │  └───────────────────┬──────────────────────────────────────┘   │
        │                      │                                           │
        │                      ▼                                          │
        │  ┌──────────────────────────────────────────────────────────┐   │
        │  │  Pages                                                    │  │
        │  │  ├─ Dashboard (Alerts + Health, no live stream grid)    │   │
        │  │  ├─ Identities (CRUD Operations)                         │   │
        │  │  ├─ Review (Review Queue + Clusters)                     │   │
        │  │  ├─ Alerts (Alert Management)                            │   │
        │  │  ├─ Logs (Event Logs)                                    │   │
        │  │  └─ Settings (Configuration)                             │   │
        │  └──────────────────────────────────────────────────────────┘   │
        │                                                                 │
        └──────────────────────────────────────────────────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    │                                      │
                    ▼                                      ▼
        ┌───────────────────────┐            ┌───────────────────────┐
        │   WebSocket Client     │            │   Telegram Bot API    │
        │   (Real-time Alerts)   │            │   (Alert Notifications)│
        └───────────────────────┘            └───────────────────────┘
```

### 2.2 Architecture Layers

| Layer | Components | Purpose |
|-------|-----------|---------|
| **Presentation Layer** | React Dashboard, WebSocket Client | User interface, real-time updates |
| **API Layer** | FastAPI Server, REST Endpoints, WebSocket | API services, request handling |
| **Business Logic Layer** | Identity Manager, Alert Engine, Review Manager | Core business logic, rule evaluation |
| **Processing Layer** | Detection Engine, Recognition Engine, Analytics | AI processing, recognition, analysis |
| **Data Layer** | FAISS Databases, JSON Storage, File System | Data persistence, vector search |
| **Integration Layer** | Telegram API, SMS API, RTSP Client | External integrations |

---

## 3. Technology Stack

### 3.1 Backend Technology Stack

#### 3.1.1 Core Framework
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **Python** | 3.9/3.10 | Primary programming language | Entire backend |
| **FastAPI** | 0.110.0 | Web framework for REST API | api_server.py |
| **Uvicorn** | 0.27.1 | ASGI server for FastAPI | start_api_server.py |
| **Pydantic** | (via FastAPI) | Data validation, request/response models | api_server.py |

#### 3.1.2 Computer Vision & AI
| Technology | Version | License | Purpose | Location |
|------------|---------|---------|---------|----------|
| **OpenCV** | 4.10.0.84 | Apache 2.0 | Image processing, video capture | core/capture.py, core/visualizer.py |
| **InsightFace** | 0.7.3 | Apache 2.0 (code); model terms for commercial | Face detection (SCRFD-10G) and recognition (ArcFace) | core/detection.py, core/recognition.py |
| **ONNX Runtime** | 1.17.1 | MIT | Inference engine for InsightFace models | core/detection.py, core/recognition.py |
| **RT-DETR** | (e.g. lyuwenyu/rt-detr) | Apache 2.0 | Person detection (SOTA, NMS-free); optional primary | core/detection.py, models/ |
| **OpenVINO** | 2024.1.0 | Apache 2.0 | Person detection (0202 optional) and Body ReID (0277) | core/person_detector_openvino.py, core/body_reid.py |
| **PyTorch** | 2.1.2 | BSD | Deep learning framework (used by some models) | Dependencies |
| **NumPy** | 1.26.4 | BSD | Numerical computing, array operations | Throughout |

#### 3.1.3 Vector Database
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **FAISS** | 1.7.4 | Vector similarity search for embeddings | core/database.py, core/body_database.py |
| **IndexFlatIP** | (FAISS) | Inner product index (cosine similarity) | core/database.py |

#### 3.1.4 Tracking & Analytics
| Technology | Version | License | Purpose | Location |
|------------|---------|---------|---------|----------|
| **Deep OC-SORT** | (e.g. GerardMaggiolino/Deep-OC-SORT) | MIT | Multi-object tracking with adaptive ReID; SOTA MOT17/MOT20; fewer ID switches | core/tracker_deep_ocsort.py (or replace bytetrack_tracker) |
| **ByteTrack** | (Custom) | (fallback) | Alternative tracker if Deep OC-SORT not integrated | core/bytetrack_tracker.py |
| **scikit-learn** | 1.3.2 | BSD-3 | Clustering for review system | utils/review_clustering.py |

#### 3.1.5 Utilities
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **Pillow** | 10.2.0 | Image manipulation | Throughout |
| **colorlog** | 6.8.0 | Colored logging | utils/logger.py |
| **psutil** | 5.9.8 | System monitoring | api_server.py |
| **requests** | 2.31.0 | HTTP client | services/telegram_notifier.py |
| **Shapely** | (TO BE ADDED) | Point-in-polygon, zone boundaries | core/zone_engine.py |
| **cryptography** | (TO BE ADDED) | Encrypt biometric storage at rest (Fernet) | utils/crypto_io.py, DB layer |
| **mediapipe** | (TO BE ADDED) | Pose keypoints extraction for GaitGraph input, Apache 2.0 | core/gait_module.py |
| **torch-geometric** | (TO BE ADDED) | Graph operations for GaitGraph GCN, MIT | core/gait_module.py |

#### 3.1.6 Communication & Alerts
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **python-telegram-bot** | 20.7 | Telegram Bot API integration | services/telegram_notifier.py |
| **WebSocket** | (via FastAPI) | Real-time alert broadcasting | api_server.py |
| **Twilio** | (Optional) | SMS alerts (paid account for any number) | core/alert_engine.py |
| **Jasmin SMS Gateway** | (TO BE ADDED) | Open-source SMS gateway (Apache 2.0); REST API for outbound SMS; recommended alternative to Twilio when self-hosted | core/alert_engine.py or services/jasmin_sms.py |

#### 3.1.7 Video Capture
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **mss** | 9.1.1 | Screen capture (for testing) | core/capture.py |
| **FFmpeg** | (via OpenCV) | RTSP stream handling | core/capture.py |

### 3.2 Frontend Technology Stack

#### 3.2.1 Core Framework
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **React** | 18.2.0 | UI framework | frontend/src/ |
| **TypeScript** | 5.2.2 | Type-safe JavaScript | frontend/src/ |
| **Vite** | 5.0.8 | Build tool and dev server | frontend/vite.config.ts |

#### 3.2.2 UI Libraries
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **Ant Design** | 5.11.5 | UI component library | frontend/src/pages/ |
| **@ant-design/icons** | 5.2.6 | Icon library | frontend/src/pages/ |

#### 3.2.3 State Management & Data Fetching
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **React Query** | 5.14.2 | Server state management, data fetching | frontend/src/hooks/ |
| **Zustand** | 4.4.7 | Client state management | frontend/src/ |

#### 3.2.4 Routing & HTTP
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **React Router** | 6.20.0 | Client-side routing | frontend/src/App.tsx |
| **Axios** | 1.6.2 | HTTP client | frontend/src/api/ |

#### 3.2.5 Utilities
| Technology | Version | Purpose | Location |
|------------|---------|---------|----------|
| **dayjs** | 1.11.10 | Date/time manipulation | frontend/src/pages/ |

### 3.3 AI Models

#### 3.3.1 Face Detection & Recognition
| Model | Framework | Purpose | Dimensions | Location |
|-------|-----------|---------|------------|----------|
| **SCRFD-10G** | ONNX (InsightFace) | Face detection | N/A | ~/.insightface/models/buffalo_l/ |
| **ArcFace w600k_r50** | ONNX (InsightFace) | Face recognition | 512-d | ~/.insightface/models/buffalo_l/ |

#### 3.3.2 Person Detection & Body ReID
| Model | Framework | License | Purpose | Dimensions | Location |
|-------|-----------|---------|---------|------------|----------|
| **RT-DETR-R50** (recommended) | PyTorch/ONNX/OpenVINO | Apache 2.0 | Person detection (SOTA, ~53% AP); NMS-free | N/A | models/ or OMZ |
| **person-detection-0202** | OpenVINO | Apache 2.0 | Person detection (lightweight fallback) | N/A | models/person-detection-0202.xml |
| **person-reidentification-retail-0277** | OpenVINO | Apache 2.0 | Body ReID (96.2% rank@1, 87.7% mAP Market-1501) | 256-d | intel/person-reidentification-retail-0277/FP32/ |
| **person-reidentification-retail-0287** | OpenVINO | (legacy) | Body ReID fallback if 0277 not used | 256-d | intel/person-reidentification-retail-0287/FP32/ |

### 3.4 Storage Technologies

| Technology | Purpose | Location |
|------------|---------|----------|
| **FAISS Index** | Vector embeddings storage (face, body, gait) | data/faces_db/index.faiss, data/body_reid_db/body_index.faiss, data/gait_db/ (TO BE ADDED) |
| **JSON Files** | Metadata storage | data/faces_db/metadata.json, data/body_reid_db/body_metadata.json, data/gait_db/ (TO BE ADDED) |
| **File System** | Image storage | snapshots/, data/body_images/ |
| **JSON Logs** | Event logs, review queue | logs/review_queue.json, logs/feedback_log.json |

---

## 4. Component Architecture

### 4.1 Runtime Pipeline Components

#### 4.1.1 VideoCapture (core/capture.py) — **(Implemented)** · **(Requires changes)**
**Purpose**: Captures video frames from RTSP, screen, files, or webcam. **(Requires changes):** enforce 1080p when supported; document RTSP for testing/dev (§12.1).

**Technology**: OpenCV, mss, FFmpeg

**Key Methods**: `read()`, `release()`

**Configuration**: `CAPTURE_SOURCE`, `RTSP_TRANSPORT`, `RTSP_TIMEOUT_MS`

#### 4.1.2 DetectionEngine (core/detection.py) — **(Implemented)** · **(Requires changes)**
**Purpose**: Detects persons (RT-DETR or OpenVINO person-detection-0202) and faces (InsightFace SCRFD-10G), tracks with Deep OC-SORT (recommended) or ByteTrack.

**Technology**: RT-DETR (Apache 2.0) or OpenVINO, InsightFace, Deep OC-SORT (MIT) or ByteTrack.

**Key Methods**: `detect_persons_and_weapons()`, `detect_faces()`, `track_persons()`

**Configuration**: `ENABLE_PERSON_DETECTION`, `PERSON_DETECTOR` (rtdetr | openvino), `PERSON_DETECT_CONFIDENCE` (0.10), `FACE_DETECTION_CONFIDENCE` (0.30), `TRACKER` (deep_ocsort | bytetrack). **(Requires changes):** integrate RT-DETR and Deep OC-SORT per §12.2.8.

#### 4.1.3 RecognitionEngine (core/recognition.py)
**Purpose**: Extracts 512-d face embeddings using ArcFace (InsightFace)

**Technology**: InsightFace ArcFace

**Key Methods**: `get_embedding(frame, face_bbox)`

**Configuration**: Uses shared FaceAnalysis instance, embedding dimension: 512

#### 4.1.4 BodyReID (core/body_reid.py) — **(Requires changes)**
**Purpose**: Extracts 256-d body embeddings using OpenVINO ReID model (person-reidentification-retail-0277 recommended for higher accuracy).

**Technology**: OpenVINO (model 0277: 96.2% rank@1 Market-1501; 0287 legacy fallback).

**Key Methods**: `extract_embedding(body_crop)`, `preprocess()`, `is_loaded()`

**Configuration**: `BODY_REID_MODEL` (0277 | 0287), `BODY_REID_MODEL_XML`, `BODY_REID_DEVICE` (CPU), embedding dimension: 256. **(Requires changes):** default to 0277 per §12.2.8.

#### 4.1.5 IdentityManager (core/identity_manager.py) — **(Implemented)** · **(Requires changes)**
**Purpose**: Orchestrates tiered recognition: face (primary) → partial face (when partly visible) → body ReID → gait (fallback); zone-aware policies and identity caching; modality fusion. **(Requires changes):** persist "Unknown" per `track_id`; add partial-face path and gait integration (§12.1, §12.2.3, §12.2.8).

**Technology**: FAISS, NumPy, RecognitionEngine (face + partial-face), BodyReID, GaitModule (TO BE ADDED), custom fusion logic.

**Key Methods**: `process_faces()`, `process_partial_face()`, `process_persons_without_faces()`, `process_gait()`, `_recognize_face()`, `_recognize_body()`, `_fuse_modalities()`

**Configuration**: `STRICT_MATCH_THRESHOLD` (0.70), `PARTIAL_FACE_THRESHOLD` (0.55), `BODY_REID_THRESHOLD` (0.60), `GAIT_THRESHOLD`, `GAIT_WEIGHT`, `IDENTITY_LOCK_FRAMES` (60), `ZONE_POLICIES`

#### 4.1.6 FaceDatabase (core/database.py)
**Purpose**: Manages 512-d face embeddings (FAISS IndexFlatIP) and metadata (JSON)

**Technology**: FAISS, JSON

**Key Methods**: `add_profile()`, `search()`, `get_profile_by_id()`, `remove_profile()`, `save_database()`

**Storage**: `data/faces_db/index.faiss`, `data/faces_db/metadata.json`

#### 4.1.7 BodyDatabase (core/body_database.py)
**Purpose**: Manages 256-d body embeddings (FAISS IndexFlatIP) with multi-view support (front/back/left/right)

**Technology**: FAISS, JSON

**Key Methods**: `add_profile()`, `search()`, `get_profile_by_person_id()`, `remove_profile()`, `save_database()`

**Storage**: `data/body_reid_db/body_index.faiss`, `data/body_reid_db/body_metadata.json`

#### 4.1.8 AlertEngine (core/alert_engine.py) — **(Implemented)** · **(Requires changes)**
**Purpose**: Rule-based alert evaluation and multi-channel delivery (WebSocket, Telegram, SMS). **(Requires changes):** mandatory payload `timestamp`, `camera_id`, `zone`, `snapshot`; configurable mobile numbers; smartphone-friendly format; alert ≤1 s (§12.1).

**Technology**: Custom rule engine, Telegram API, WebSocket

**Key Methods**: `evaluate_alert()`, `send_alert()`, `acknowledge_alert()`, `get_alert_history()`

**Configuration**: `ALERT_RULES`, `ALERT_CHANNELS`, `ALERT_COOLDOWN_SECONDS` (30s)

#### 4.1.9 ReviewManager (core/review_manager.py) — **(Implemented)**
**Purpose**: Flags uncertain detections for manual review with async I/O

**Technology**: Custom review pipeline, async I/O

**Key Methods**: `flag_for_review()`, `_crop_face()`, `_image_worker_thread()`

**Configuration**: `REVIEW_UNKNOWN_THRESHOLD` (0.30), `REVIEW_MIN_SCORE_GAP` (0.08), `REVIEW_COOLDOWN_SECONDS` (10s)

#### 4.1.10 Review Pipeline Worker (core/async_pipeline/review_pipeline_worker.py) — **(Implemented)**
**Purpose**: Async processing of review entries (aggregation → clustering → persistence)

**Technology**: Threading, clustering algorithms

**Components**: `ReviewAggregator`, `ReviewClustering`, `ReviewPersistence`

#### 4.1.11 Zone Engine (core/zone_engine.py) — **(TO BE ADDED)**
**Purpose**: Point-in-polygon zone detection; emit entering/exiting events; evaluate access rules and trigger zone-violation alerts.

**Technology**: Shapely (BSD-3), zone config (JSON). **How to build:** §12.2.1.

#### 4.1.12 Preprocess Module (core/preprocess.py) — **(TO BE ADDED)**
**Purpose**: Optional low-light enhancement (CLAHE); configurable frame sampling.

**Technology**: OpenCV CLAHE, LAB. **How to build:** §12.2.4.

#### 4.1.13 Face Extractor & Manager (core/face_extractor.py, API + UI) — **(TO BE ADDED)**
**Purpose**: Extract faces from live feed; cluster similar; add/view/remove; assign to identity or create new.

**Technology**: InsightFace, FAISS, scikit-learn clustering. **How to build:** §12.2.2.

#### 4.1.14 Gait Module (core/gait_module.py) — **(TO BE ADDED)**
**Purpose**: Gait descriptor from pose keypoints using Graph Convolutional Networks; match when face (full/partial) and body weak; used with partial obscure face identity to improve accuracy and reduce false positives on fallback path.

**Technology**: **GaitGraph** (MIT, PyTorch + torch-geometric); MediaPipe Pose (Apache 2.0) for keypoint extraction. Enrollment from existing video (person walking in view ~1–2 s) or optional dedicated capture. **How to build:** §12.2.3.

#### 4.1.15 Offline Queue & Sync (core/offline_queue.py, sync worker) — **(TO BE ADDED)**
**Purpose**: Queue logs/alerts when offline; sync when connectivity restored.

**Technology**: SQLite, connectivity check, background sync. **How to build:** §12.2.5.

### 4.2 API Server Components

#### 4.2.1 FastAPI Application (api_server.py)
**Purpose**: REST API server for frontend and external integrations

**Technology**: FastAPI, Uvicorn, Pydantic

**Key Features**:
- 43 REST API endpoints
- WebSocket endpoint for real-time alerts
- Static file serving
- CORS middleware
- Request validation

**Endpoints Categories**:
- Identity Management: `/api/identities/*`
- Review System: `/api/review/*`, `/api/unknown_faces`
- Alerts: `/api/alerts/*`, `/ws/alerts`
- System: `/api/system/*`, `/api/config`
- Streaming: `/api/stream/*`
- Static Files: `/api/snapshots/*`, `/api/body_images/*`

**Middleware**:
- CORS: Allows frontend origin (localhost:3000)
- Static Files: Serves snapshots and body images

#### 4.2.2 API Handlers
**Purpose**: Handle API endpoint logic (43 endpoints total)

**Technology**: FastAPI, Pydantic models

**Key Handlers**: `enroll_identity()`, `get_identities()`, `update_identity()`, `delete_identity()`, `get_review_queue()`, `review_action()`, `get_alerts()`, `acknowledge_alert()`

### 4.3 Frontend Components

#### 4.3.1 React Application Structure
**Purpose**: Admin dashboard UI

**Technology**: React, TypeScript, Vite

**Structure**:
```
frontend/src/
├── pages/
│   ├── Dashboard.tsx      # Alerts + system health (no live stream)
│   ├── Identities.tsx     # Identity management
│   ├── Review.tsx         # Review queue
│   ├── Alerts.tsx         # Alert management
│   ├── Logs.tsx           # Event logs
│   └── Settings.tsx       # System configuration
├── components/
│   ├── AlertWebSocket.tsx # WebSocket client for alerts
│   └── ReviewClusters.tsx # Review cluster display
├── hooks/
│   ├── useIdentities.ts   # Identity management hooks
│   ├── useReview.ts       # Review system hooks
│   ├── useAlerts.ts       # Alert management hooks
│   └── useSystem.ts       # System health hooks
├── api/
│   └── endpoints.ts       # API client functions
└── types/
    └── index.ts           # TypeScript type definitions
```

#### 4.3.2 Key Frontend Components

| Component | Purpose |
|-----------|---------|
| **Dashboard.tsx** | Live stream (primary), recent alerts, camera health, optional detail cards (system status, today’s alert count, pending review count, identities enrolled) and optional processing metrics (FPS, alert latency). **(Requires changes):** Minimal UI; single primary stream + compact side panels; clarity (§12.1). See §4.3.3 for widget/card data sources. |
| **Identities.tsx** | Identity CRUD, enrollment (face + multi-view body), edit modal, search/filter |
| **Review.tsx** | Review queue, groups/clusters, unknown clusters, action modals (ADD_NEW, ADD_EXISTING, REJECT), bulk actions |
| **Alerts.tsx** | Alert list with filters, alert details with snapshot, acknowledge. **(Requires changes):** Smartphone-readable display where applicable. |
| **Logs.tsx** | Event logs with filters and pagination |
| **Settings.tsx** | System configuration, zone policies, alert settings, camera management with Test/Preview button. **(Requires changes):** Configurable mobile numbers for alerts (§12.1). **(TO BE ADDED):** Zone polygons with visual editor, access rules; camera test/preview modal; preprocessing; gait; offline sync options (§12.2). |

#### 4.3.3 Dashboard widgets, detail cards, and data sources (PRD §7.2)

All widgets and cards use data that is **feasible** from existing or planned APIs and pipeline; each supports **business** (safety, operations, demo) use.

| Widget / card | Content | API / data source | Notes |
|---------------|---------|-------------------|--------|
| **Camera test/preview (on-demand)** | MJPEG feed with overlays (boxes, labels, zone boundaries); available in Settings → Cameras → Test button only | `GET /api/stream/live?camera_id=` or `/api/cameras/{id}/preview` (on-demand only) | Verify camera connection and recognition during setup/troubleshooting; not for continuous monitoring. |
| **Recent alerts** | Last N alerts: type, severity, time, camera, zone, snapshot link | `GET /api/alerts/recent?limit=5` or WebSocket `/ws/alerts` | Fast response; link to Alerts page. |
| **Camera health** | Per-camera: connected/disconnected, last frame, optional quality | `GET /api/system/health`, `GET /api/cameras/{id}/health`, `GET /api/stream/status/{id}` | Operational readiness. |
| **System status** | Pipeline running/stopped; API OK/error | `GET /api/system/health` (`pipeline_status`, `api_status`) | At-a-glance health. |
| **Today’s alert count** | Count of alerts in current day (optional by severity) | `GET /api/alerts?startTime=&endTime=` or dedicated count | Daily incident load; reporting. |
| **Pending review count** | Number of review entries with status PENDING | `GET /api/reviews` or `GET /api/unknown_faces` (total count) | Review backlog; follow-up. |
| **Identities enrolled** | Total identities (optional: by type) | `GET /api/identities` (count or summary) | Enrolment coverage. |
| **Processing rate (FPS)** | Frames per second for selected camera | `GET /api/system/health` or pipeline metrics | Real-time performance. |
| **Alert latency** | Event → first channel send (e.g. &lt;1 s) | AlertEngine metric; optional `GET /api/metrics/alert_latency` or health | NFR validation. |

---

## 5. Data Flow Architecture

### 5.1 Real-Time Recognition Data Flow

```
Video Frame → VideoCapture.read() → DetectionEngine (Person: RT-DETR/OpenVINO; Face: SCRFD; Tracking: Deep OC-SORT)
    ↓
IdentityManager.process_faces() → Extract face embedding (ArcFace) → Search FaceDatabase (FAISS, multi-template)
    ├─ [If similarity ≥ 0.70] → Assign identity, cache result
    └─ [If similarity < 0.70] → Try partial-face path
    ↓
IdentityManager.process_partial_face() [If face partly visible] → Crop visible region → ArcFace → Search FaceDatabase
    ├─ [If similarity ≥ PARTIAL_FACE_THRESHOLD] → Assign identity (or suggest), cache result
    └─ [Else] → Continue to body ReID
    ↓
IdentityManager.process_persons_without_faces() → Extract body embedding (OpenVINO 0277) → Search BodyDatabase (FAISS, all views)
    ├─ [If similarity ≥ 0.60] → Assign identity, cache result
    └─ [If similarity < 0.60] → Try gait (if ENABLE_GAIT)
    ↓
IdentityManager.process_gait() [If face/body weak] → GaitModule.identify(sequence) → Search GaitDatabase
    ├─ [If above GAIT_THRESHOLD] → Assign or suggest identity (fused with modality weights)
    └─ [Else] → Label as "Unknown", flag for review
    ↓
AnalyticsEngine.analyze() → AlertEngine.evaluate_alert() → [If alert] Capture snapshot with overlays → Multi-channel alert delivery
    ↓
ReviewManager.flag_for_review() [If uncertain] → Async review pipeline
    ↓
[On-demand preview/test only] Visualizer.draw_detections() → Annotated Frame (Settings → Test button)
```

### 5.2 Enrollment Data Flow

```
Admin uploads face + body images (+ optional gait clip) → POST /api/identities/enroll (FormData)
    ↓
Decode face image(s) → Detect face (SCRFD-10G) → Extract face embedding(s) (ArcFace, 512-d) → Multi-template per identity
    ↓
[Optional] Partial-face crops from video/extraction → same ArcFace → add to FaceDatabase (reduces FPs when fallback used)
    ↓
[If body images] → Save to file system → Extract body embeddings (OpenVINO 0277, 256-d) 
    → Add to BodyDatabase (FAISS + metadata, per view_type)
    ↓
[If gait enabled] Gait enrollment: from existing video (person walking ~1–2 s) or dedicated capture
    → GaitModule.build_descriptor(sequence) → Add to GaitDatabase (FAISS + metadata)
    ↓
Add to FaceDatabase (FAISS + metadata) → Save databases → Return enrolled identity
```

### 5.3 Review Pipeline Data Flow

```
Uncertain detection → ReviewManager.flag_for_review() → Crop face → Enqueue to buffer (async)
    ↓
ReviewBuffer → ReviewAggregator (group by time window) → ReviewClustering (cluster similar faces)
    ↓
ReviewPersistence → Save to JSON + snapshots/ → Frontend fetches review queue
    ↓
Admin action → POST /api/review/action → Process (ADD_NEW/ADD_EXISTING/REJECT) → Update databases
```

### 5.4 Alert Data Flow

```
Recognition event → AlertEngine.evaluate_alert() → Check rules + cooldown → Generate alert
    ↓
Capture snapshot with overlays (bounding boxes, labels, zone boundaries) → Save to snapshots/
    ↓
Multi-channel delivery: WebSocket (dashboard) + Telegram (with image) + SMS (optional)
    ↓
Alert stored in history with snapshot_url → Frontend displays alert with thumbnail → Admin acknowledges → POST /api/alerts/{id}/acknowledge
```

**(Requires changes):** Alert payload must include `timestamp`, `camera_id`, `zone`, `snapshot`; support configurable mobile numbers; smartphone-friendly format. **(TO BE ADDED):** When Zone Engine exists, zone-violation events feed into AlertEngine (§12.1, §12.2.1).

### 5.5 Zone Detection & Violation Flow (TO BE ADDED)

```
Person bbox centroids → ZoneEngine.point_in_polygon() → entering/exiting events
    ↓
Per zone: evaluate access_rules(identity, time) → if violation → AlertEngine (zone_violation)
    ↓
Cooldown per (zone, track); Visualizer draws zone boundaries on frame for on-demand preview/test and alert snapshots (§12.2.1).
```

---

## 6. API Architecture

### 6.1 API Endpoint Structure

#### 6.1.1 Identity Management Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/identities` | GET | List all identities | None | `{success: bool, data: Identity[]}` |
| `/api/identities/{id}` | GET | Get identity by ID | None | `{success: bool, data: Identity}` |
| `/api/identities/enroll` | POST | Enroll new identity | FormData (name, type, image, body_image_*) | `{success: bool, data: Identity}` |
| `/api/identities/{id}/update` | PUT | Update identity attributes | JSON (name?, gender?, age?) | `{success: bool, data: Identity}` |
| `/api/identities/{id}/rename` | PUT | Rename identity | JSON (name) | `{success: bool, data: Identity}` |
| `/api/identities/{id}` | DELETE | Delete identity | None | `{success: bool}` |
| `/api/identities/{name}/images` | GET | Get identity images | None | `{success: bool, data: {face_images, body_images}}` |
| `/api/identities/{name}/faces` | POST | Add face image | FormData (image) | `{success: bool}` |
| `/api/identities/{name}/faces/{faiss_index}` | DELETE | Remove face image | None | `{success: bool}` |
| `/api/identities/{name}/body_images` | PUT | Update body images (multi-view) | FormData (body_image_*, remove_views) | `{success: bool, data: {body_images}}` |

#### 6.1.2 Review System Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/unknown_faces` | GET | Get review queue | None | `{success: bool, data: ReviewEntry[]}` |
| `/api/reviews` | GET | Get paginated review queue | Query params (page, pageSize, status?, review_type?) | `{success: bool, data: PaginatedResponse<ReviewEntry>}` |
| `/api/reviews/groups` | GET | Get review groups | None | `{success: bool, data: ReviewGroup[]}` |
| `/api/reviews/unknown/clusters` | GET | Get unknown clusters | None | `{success: bool, data: Cluster[]}` |
| `/api/reviews/clusters` | GET | Get review clusters (async pipeline) | Query params (status?) | `{success: bool, data: Cluster[]}` |
| `/api/reviews/action` | POST | Process review action | JSON (face_id, action, selected_person?, new_person_name?) | `{success: bool}` |
| `/api/reviews/clusters/{cluster_id}/status` | POST | Update cluster status | FormData (status: APPROVED/REJECTED/MERGED) | `{success: bool}` |
| `/api/reviews/clusters/{cluster_id}/assign` | POST | Assign identity to cluster | JSON (identity_name, person_type?) | `{success: bool}` |
| `/api/reviews/feedback` | GET | Get feedback log (audit trail) | Query params (page, pageSize) | `{success: bool, data: PaginatedResponse<Feedback>}` |

#### 6.1.3 Alert Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/alerts` | GET | Get alerts (paginated) | Query params (page, pageSize) | `{success: bool, data: PaginatedResponse<Alert>}` |
| `/api/alerts/recent` | GET | Get recent alerts | Query params (limit) | `{success: bool, data: Alert[]}` |
| `/api/alerts/history` | GET | Get alert history | Query params (limit) | `{success: bool, data: Alert[]}` |
| `/api/alerts/{alert_id}/acknowledge` | POST | Acknowledge alert | None | `{success: bool}` |
| `/api/alerts/test/telegram` | POST | Test Telegram alert | JSON (chatId?) | `{success: bool}` |
| `/ws/alerts` | WebSocket | Real-time alert stream | None | WebSocket messages |

#### 6.1.4 System Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/system/health` | GET | Get system health | None | `{success: bool, data: SystemHealth}` |
| `/api/cameras/{camera_id}/health` | GET | Get camera health | None | `{success: bool, data: CameraHealth}` |
| `/api/cameras/{camera_id}/snapshot` | GET | **(TO BE ADDED)** Capture single frame for zone drawing | None | JPEG image |
| `/api/cameras/{camera_id}/preview` | GET | **(TO BE ADDED)** On-demand camera preview with overlays (Settings → Test button) | Query params (duration?) | MJPEG stream or single frame with overlays |
| `/api/config` | GET | Get system config | None | `{success: bool, data: SystemConfig}` |
| `/api/config` | PUT | Update system config. **(Requires changes):** Include `alert_mobile_numbers`, `alert_device_ids` (§12.1). | JSON (SystemConfig) | `{success: bool, data: SystemConfig}` |
| `/api/config/zones` | GET | Get zone configuration | None | `{success: bool, data: {camera_zones, zone_policies}}` |
| `/api/config/zones/camera` | POST | Assign camera to zone | JSON (camera_id, zone_name) | `{success: bool, data: ZoneConfig}` |
| `/api/config/zones/{camera_id}/policy` | GET | Get camera recognition policy | None | `{success: bool, data: PolicyConfig}` |
| `/api/config/zones` | PUT | **(TO BE ADDED)** Update zone polygons + access rules | JSON (see §12.2.1) | `{success: bool, data: ZoneConfig}` |
| `/api/metrics/body_quality` | GET | Get body quality validation metrics | None | `{success: bool, data: QualityMetrics}` |
| `/api/extracted-faces` | GET | **(TO BE ADDED)** List extracted faces / clusters | Query (cluster_id?, camera_id?, page) | `{success: bool, data: PaginatedResponse}` |
| `/api/extracted-faces/{id}/assign-identity` | POST | **(TO BE ADDED)** Assign to existing identity | JSON (identity_id) | `{success: bool}` |
| `/api/extracted-faces/{id}/create-identity` | POST | **(TO BE ADDED)** Create new identity from face | JSON (name, type) | `{success: bool, data: Identity}` |
| `/api/extracted-faces/{id}` | DELETE | **(TO BE ADDED)** Remove extracted face | None | `{success: bool}` |

#### 6.1.5 Streaming Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/stream/live` | GET | Get live stream (MJPEG) for on-demand preview/test only | Query params (camera_id) | MJPEG stream (on-demand only, not for continuous Dashboard display) |
| `/api/stream/cameras` | GET | Get camera list | None | `{success: bool, data: Camera[]}` |
| `/api/stream/status/{camera_id}` | GET | Get camera status | None | `{success: bool, data: CameraStatus}` |

#### 6.1.6 Logs Endpoints

| Endpoint | Method | Purpose | Request Body | Response |
|----------|--------|---------|--------------|----------|
| `/api/logs` | GET | Get event logs (paginated) | Query params (page, pageSize, startTime?, endTime?, eventType?, personName?) | `{success: bool, data: PaginatedResponse<LogEvent>}` |
| `/api/logs/{event_id}/snapshot` | GET | Get snapshot for log event | None | Image blob |

### 6.2 API Request/Response Format

#### 6.2.1 Standard Response Format
```json
{
  "success": true,
  "data": {...},
  "message": "Optional message"
}
```

#### 6.2.2 Error Response Format
```json
{
  "detail": "Error message"
}
```

#### 6.2.3 Paginated Response Format
```json
{
  "success": true,
  "data": {
    "items": [...],
    "total": 100,
    "page": 1,
    "pageSize": 20
  }
}
```

### 6.3 WebSocket Protocol

#### 6.3.1 Connection
- **Endpoint**: `ws://localhost:8000/ws/alerts`
- **Protocol**: WebSocket (upgraded from HTTP)

#### 6.3.2 Message Format

**(Requires changes):** Ensure every alert payload includes **timestamp**, **camera_id**, **zone**, **snapshot** (or snapshot_url); format readable on smartphone (§12.1).

```json
{
  "type": "alert",
  "data": {
    "alert_id": "uuid",
    "severity": "high",
    "alert_type": "unknown_in_restroom",
    "message": "Alert message",
    "camera_id": "Camera-1",
    "zone": "girls_restroom",
    "timestamp": "2024-01-01T12:00:00",
    "snapshot_url": "/api/snapshots/alert_123.jpg"
  }
}
```

#### 6.3.3 Client Messages
- **Acknowledge Alert**: `{"type": "acknowledge", "alert_id": "uuid"}`

---

## 7. Database Architecture

### 7.1 Face Database Structure

#### 7.1.1 FAISS Index
- **Type**: IndexFlatIP (Inner Product for cosine similarity)
- **Dimension**: 512 (ArcFace embeddings)
- **Storage**: `data/faces_db/index.faiss`
- **Operations**: Add, Search, Remove

#### 7.1.2 Metadata Structure
**File**: `data/faces_db/metadata.json`

```json
[
  {
    "id": 0,
    "name": "John Doe",
    "type": "student",
    "faiss_index": 0,
    "gender": "male",
    "age": 15,
    "whatsapp_number": "+911234567890",
    "body_image_url": "/api/body_images/body_John_Doe_front_20240105.jpg",
    "body_image_path": "data/body_images/body_John_Doe_front_20240105.jpg",
    "det_score": "0.95",
    "yaw": "5.2",
    "blur": "12.3",
    "face_size": "120px",
    "created_at": "2024-01-05T12:00:00",
    "source_image": "enrollment_001.jpg",
    "variation_index": 0
  }
]
```

**Fields**:
- `id`: Unique identifier
- `name`: Person name
- `type`: student/staff/parent/worker
- `faiss_index`: Index in FAISS (for consistency)
- `gender`: male/female/other/unknown
- `age`: Age in years
- `whatsapp_number`: WhatsApp number (students)
- `body_image_url`: URL to body image (legacy, first view)
- `body_image_path`: File path to body image
- `det_score`: Face detection confidence
- `yaw`: Face yaw angle
- `blur`: Blur score
- `face_size`: Face size in pixels
- `created_at`: Enrollment timestamp
- `source_image`: Source image filename
- `variation_index`: Variation index (for multiple face images)

### 7.2 Body Database Structure

#### 7.2.1 FAISS Index
- **Type**: IndexFlatIP (Inner Product for cosine similarity)
- **Dimension**: 256 (OpenVINO ReID embeddings)
- **Storage**: `data/body_reid_db/body_index.faiss`
- **Operations**: Add, Search, Remove

#### 7.2.2 Metadata Structure
**File**: `data/body_reid_db/body_metadata.json`

```json
[
  {
    "id": 0,
    "person_id": "John Doe",
    "role": "Student",
    "embedding_type": "body",
    "faiss_index": 0,
    "view_type": "front",
    "metadata": {
      "face_db_id": "0",
      "body_image_path": "data/body_images/body_John_Doe_front_20240105.jpg",
      "body_image_url": "/api/body_images/body_John_Doe_front_20240105.jpg",
      "camera_id": "enrollment",
      "timestamp": "20240105_120000"
    },
    "created_at": "2024-01-05T12:00:00"
  }
]
```

**Fields**:
- `id`: Unique identifier
- `person_id`: Person name (links to face database)
- `role`: Student/Staff/Parent/Worker
- `embedding_type`: "body"
- `faiss_index`: Index in FAISS
- `view_type`: front/back/left/right
- `metadata.face_db_id`: Link to face database ID
- `metadata.body_image_path`: File path to body image
- `metadata.body_image_url`: URL to body image
- `created_at`: Enrollment timestamp

### 7.3 Review Queue Structure

#### 7.3.1 Review Queue File
**File**: `logs/review_queue.json`

```json
[
  {
    "face_id": "uuid",
    "review_type": "UNKNOWN",
    "status": "PENDING",
    "model_top_prediction": null,
    "model_top_score": 0.25,
    "snapshot_path": "snapshots/FACE_uuid.jpg",
    "snapshot_url": "/api/snapshots/FACE_uuid.jpg",
    "face_crop_url": "/api/snapshots/FACE_uuid.jpg",
    "embedding": [0.1, 0.2, ...],
    "camera_id": "Camera-1",
    "track_id": 5,
    "timestamp": "2024-01-05T12:00:00",
    "metadata": {...}
  }
]
```

### 7.4 Alert Storage Structure

#### 7.4.1 Alert History
**Storage**: In-memory (AlertEngine) + optional persistence

```json
{
  "alert_id": "uuid",
  "severity": "high",
  "alert_type": "unknown_in_restroom",
  "message": "🚨 UNKNOWN PERSON: Detected in girls_restroom",
  "camera_id": "Camera-1",
  "zone": "girls_restroom",
  "identity_name": null,
  "recognition_score": 0.25,
  "snapshot_path": "snapshots/alert_uuid.jpg",
  "timestamp": "2024-01-05T12:00:00",
  "acknowledged": false,
  "channels_sent": ["websocket", "telegram"]
}
```

### 7.5 Data Consistency

#### 7.5.1 Consistency Checks
- FAISS index size must match metadata length
- Body database entries must link to face database entries (via `face_db_id`)
- Review entries must reference valid snapshots
- Alert entries must reference valid snapshots

#### 7.5.2 Consistency Maintenance
- `FaceDatabase.validate_consistency()`: Checks FAISS vs metadata
- `FaceDatabase._rebuild_index()`: Rebuilds index if inconsistent
- `BodyDatabase.validate_consistency()`: Checks body database consistency

---

## 8. Deployment Architecture

### 8.1 System Requirements

#### 8.1.1 Hardware Requirements
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 4 cores (Intel/AMD x64) | 8+ cores |
| **RAM** | 8GB | 16GB+ |
| **Storage** | 50GB free | 100GB+ SSD |
| **Network** | 100 Mbps | 1 Gbps |
| **GPU** | Not required | Not required |

#### 8.1.2 Software Requirements
| Component | Version | Purpose |
|-----------|---------|---------|
| **OS** | Windows 10/11 or Linux (Ubuntu 20.04+) | Operating system |
| **Python** | 3.9 or 3.10 | Backend runtime |
| **Node.js** | 18+ | Frontend build tool |
| **FFmpeg** | Latest | RTSP stream handling |

### 8.2 Deployment Structure

```
School Server
├── Backend (Python)
│   ├── Runtime Pipeline (main.py)
│   │   └─ Runs continuously, processes video
│   ├── API Server (api_server.py)
│   │   └─ Runs on port 8000
│   └─ Data Storage
│       ├── data/faces_db/
│       ├── data/body_reid_db/
│       ├── data/body_images/
│       ├── snapshots/
│       └── logs/
├── Frontend (React)
│   ├── Built static files (dist/)
│   └─ Served via API server or separate web server
└── Models
    ├── ~/.insightface/models/buffalo_l/ (face models)
    ├── models/person-detection-0202.* (person detection)
    └── intel/person-reidentification-retail-0287/ (body ReID)
```

### 8.3 Deployment Steps

#### 8.3.1 Backend Deployment
1. Install Python 3.9/3.10
2. Create virtual environment: `python -m venv .venv`
3. Activate virtual environment
4. Install dependencies: `pip install -r requirements.txt`
5. Download AI models (see docs/MODELS.md)
6. Configure `config.py` (camera sources, thresholds, etc.)
7. Initialize databases (auto-created on first run)
8. Start API server: `python start_api_server.py`
9. Start runtime pipeline: `python main.py`

#### 8.3.2 Frontend Deployment
1. Install Node.js 18+
2. Navigate to `frontend/` directory
3. Install dependencies: `npm install`
4. Build production bundle: `npm run build`
5. Serve static files (via API server or nginx)

### 8.4 Runtime Architecture

#### 8.4.1 Process Structure
- **Main Process**: Runtime pipeline (main.py) - single-threaded main loop
- **API Server Process**: FastAPI/Uvicorn (api_server.py) - multi-threaded
- **Background Threads**:
  - Async image writer (ReviewManager)
  - Review pipeline worker (aggregation, clustering)
  - Camera health monitor (async evaluation)
  - Async task queue (snapshots, alerts)

#### 8.4.2 Threading Model
- **Main Loop**: Single-threaded (frame processing)
- **API Server**: Multi-threaded (request handling)
- **Background Workers**: Daemon threads (non-blocking I/O)

---

## 9. Security Architecture

### 9.1 Data Security

#### 9.1.1 Image Storage — **(Implemented)**
- **Location**: `data/body_images/`, `snapshots/`
- **Permissions**: File system permissions (read/write for application)
- **Access Control**: Served via API endpoints (no direct file access)

#### 9.1.2 Database Security — **(Implemented)** · **(Requires changes)**
- **FAISS Indices**: Binary files, stored locally. **(Requires changes):** Encrypt at rest using `cryptography` Fernet (§12.1, §12.2.7).
- **Metadata JSON**: Plain text (contains personal data). **(Requires changes):** Encrypt before write; decrypt on load.
- **Access**: Application-level access control. **No public or third-party data sharing** (PRD).

#### 9.1.3 Embedding Security — **(Implemented)**
- **Storage**: FAISS indices (binary format); encrypt at rest **(TO BE ADDED)**.
- **Privacy**: Embeddings are mathematical representations, not images
- **Access**: Only via application API

### 9.2 Network Security

#### 9.2.1 API Security
- **HTTP**: Development (localhost)
- **HTTPS**: Production (requires SSL certificate)
- **CORS**: Configured for frontend origin only
- **Authentication**: Basic (not implemented in current version)

#### 9.2.2 RTSP Security
- **Transport**: TCP (more secure than UDP)
- **Authentication**: RTSP URL credentials (username/password)
- **Encryption**: Not encrypted (RTSP over TCP)

### 9.3 Application Security

#### 9.3.1 Input Validation
- **File Uploads**: Validated for image format, size limits
- **API Requests**: Validated via Pydantic models
- **Configuration**: Validated before application

#### 9.3.2 Error Handling
- **Exceptions**: Caught and logged, not exposed to users
- **Error Messages**: Generic messages to users, detailed logs internally

### 9.4 Privacy Considerations

#### 9.4.1 Data Minimization
- **Face Images**: Not stored (only embeddings)
- **Body Images**: Stored for reference (can be deleted)
- **Snapshots**: Stored for alerts/reviews (can be purged)

#### 9.4.2 Data Retention
- **Review Entries**: Retained until reviewed
- **Alert History**: Configurable retention
- **Snapshots**: Can be purged periodically

---

## 10. Performance Architecture

### 10.1 Performance Optimizations

#### 10.1.1 Interval-Based Processing
- **Person Detection**: Every N frames (configurable, default: 1)
- **Face Detection**: Every N frames (configurable, default: 3)
- **Body ReID**: Every N frames (configurable, default: 1)
- **Recognition**: Cached per track_id to avoid repeated inference

#### 10.1.2 Caching Strategies
- **Identity Caching**: Per track_id (maintains identity across frames)
- **FAISS Search Cache**: 100ms TTL (prevents duplicate searches)
- **Person-Anchored Cache**: Links person tracks to identities

#### 10.1.3 Async I/O
- **Snapshot Saving**: Async queue (non-blocking)
- **Alert Delivery**: Async (non-blocking)
- **Review Entry Creation**: Async pipeline (non-blocking)
- **Image Writing**: Background thread (non-blocking)

#### 10.1.4 Model Optimization
- **OpenVINO**: CPU-optimized models
- **InsightFace**: ONNX Runtime (CPU)
- **Shared Instances**: FaceAnalysis instance shared between detection and recognition

### 10.2 Performance Metrics

#### 10.2.1 Latency Targets
| Operation | Target | Measurement |
|-----------|--------|-------------|
| Frame Processing | ≤100ms | Capture to display |
| Face Recognition | ≤50ms | Embedding extraction + search |
| Body ReID | ≤50ms | Embedding extraction + search |
| API Response | ≤500ms | Request to response |
| WebSocket Alert | ≤10ms | Event to delivery |
| **Alert generation** | **≤1 s** (Requires changes) | Event → first channel send (§12.1) |
| **Demo reliability** | **≥2 h, no crash** (Requires changes) | Stress-test; §12.1 |

#### 10.2.2 Throughput Targets
| Metric | Target | Measurement |
|--------|--------|-------------|
| FPS | ≥15 FPS | Frames processed per second |
| Concurrent Streams | ≥4 | Simultaneous camera streams |
| API Requests | ≥100 req/s | Requests per second |

### 10.3 Resource Management

#### 10.3.1 Memory Management
- **FAISS Index**: Loaded in memory (efficient for ≤10K identities)
- **Frame Buffers**: Limited size (prevents memory growth)
- **Review Queue**: Bounded size (prevents unbounded growth)

#### 10.3.2 CPU Management
- **FPS Throttling**: Configurable target FPS (prevents CPU overload)
- **Interval Processing**: Reduces CPU usage (skip frames)
- **Thread Pool**: Limited background threads

---

## 11. Integration Points

### 11.1 External Integrations

#### 11.1.1 Telegram Bot API
- **Purpose**: Alert notifications with images
- **Technology**: python-telegram-bot library
- **Configuration**: Bot token, chat ID in config.py
- **Features**: Image resizing, cooldown management, error handling

#### 11.1.2 SMS alert delivery (Twilio or Jasmin)

**Purpose:** SMS alerts for critical events to configured mobile numbers (PRD §7.3, FR-4.2).

**Option A — Twilio (commercial, optional)**  
- **Technology:** Twilio REST API  
- **Limitations:** Trial = verified numbers only; paid account required to send to any number; sender must be a Twilio number.  
- **Configuration:** `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`; `ALERT_MOBILE_NUMBERS` from config.  
- **Status:** Optional; use paid account for production.

**Option B — Jasmin SMS Gateway (recommended open-source)**  
- **Technology:** Jasmin REST API (Apache 2.0). Endpoints: `POST /secure/send` (single SMS), `POST /secure/sendbatch` (bulk); Basic Auth.  
- **Integration:** AlertEngine HTTP client sends to Jasmin base URL (e.g. `http://jasmin-host:8080/secure/send`) with `to`, `content`, optional `from`; one request per recipient or batch. Jasmin connects to SMSC (SMPP/HTTP) provided by school/carrier.  
- **Configuration:** `SMS_GATEWAY_TYPE` (twilio | jasmin), `JASMIN_BASE_URL`, `JASMIN_USER`, `JASMIN_PASSWORD` (or env); `ALERT_MOBILE_NUMBERS` from config.  
- **Data flow:** Alert event → AlertEngine → if SMS channel enabled, for each number in `ALERT_MOBILE_NUMBERS`: build short text (timestamp, camera_id, zone, &lt;160 chars); POST to Jasmin (or Twilio); log success/failure.  
- **Status:** TO BE ADDED or implemented alongside Twilio; same payload rules (timestamp, camera ID, zone, snapshot link) apply.

#### 11.1.3 RTSP Cameras
- **Purpose**: Video feed input
- **Technology**: OpenCV with FFmpeg backend
- **Protocol**: RTSP over TCP
- **Features**: Auto-reconnect, timeout handling, frame buffering

### 11.2 Internal Integrations

#### 11.2.1 Frontend-Backend Integration
- **Protocol**: HTTP REST API + WebSocket
- **Base URL**: `http://localhost:8000/api`
- **Authentication**: None (development), Basic/Token (production)
- **CORS**: Enabled for frontend origin

#### 11.2.2 Runtime Pipeline-API Server Integration
- **Communication**: Shared databases (FAISS, JSON files)
- **Alert Delivery**: AlertEngine → WebSocket manager
- **Review System**: ReviewManager → Review pipeline worker

### 11.3 Data Integration Points

#### 11.3.1 Database Integration
- **Face Database**: Shared between runtime pipeline and API server
- **Body Database**: Shared between runtime pipeline and API server
- **Review Queue**: Shared between runtime pipeline and API server
- **Alert History**: In-memory (AlertEngine) + optional persistence

#### 11.3.2 File System Integration
- **Body Images**: Served via API static file mount
- **Snapshots**: Served via API static file mount
- **Logs**: Read/write via API endpoints

---

## 12. PRD Alignment: Requires Changes & TO BE ADDED

### 12.1 Requires Changes (Why, How, What)

| Area | Why | How to change | Where |
|------|-----|----------------|-------|
| **Track unidentified across frames** | PRD: explicit “track unidentified persons across frames” (same track ID, “Unknown” label). | Ensure ByteTrack retains `track_id` for unknowns; never drop purely due to “unknown” vs “identified”. IdentityManager: persist `track_id → "Unknown"` in cache; only drop on leave-view / expiry. | `core/bytetrack_tracker.py`, `core/identity_manager.py` |
| **Alert payload** | PRD: every alert must include **timestamp, camera ID, zone name, image snapshot**; **smartphone-readable**. | AlertEngine: always set `timestamp`, `camera_id`, `zone`, `snapshot_url` (or base64) in payload. WebSocket + Telegram/SMS: same schema. Telegram/SMS: short text + image; avoid large blocks of text. | `core/alert_engine.py`, Telegram/SMS senders, WebSocket message schema |
| **Configurable mobile numbers** | PRD: send alerts to **configured mobile numbers/devices**. | Add `ALERT_MOBILE_NUMBERS` (list) and optional `ALERT_DEVICE_IDS` in config. Use for Twilio or Jasmin (SMS) and/or FCM/Telegram (device-specific). Expose in Settings API and UI. | `config.py`, `/api/config`, Settings page, `services/telegram_notifier.py`, Twilio/Jasmin integration |
| **1080p + RTSP (testing)** | PRD: **support ≥1080p**; **RTSP for testing/dev**. | After `cv2.VideoCapture(rtsp_url)`, set `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)` and `CAP_PROP_FRAME_HEIGHT, 1080` when source supports it. Document RTSP as first-class for dev/test (e.g. `cameras.json` + env override). | `core/capture.py`, `cameras.json` / config, deployment docs |
| **Zone boundaries in overlays (on-demand preview and alert snapshots only)** | PRD: overlay **zone boundaries** on feed when zones defined; render only for on-demand preview/test and alert snapshots, not for continuous Dashboard display. | Visualizer: load zone polygons from config (per camera). For each zone, `cv2.polylines` (or equivalent) on current frame. Render overlays only when: (1) on-demand preview/test requested (Settings → Test), or (2) alert snapshot being captured. Use existing `camera_zones` / zone config. | `core/visualizer.py`, zone config structure, alert snapshot capture |
| **Dashboard minimal UI (alert-centric, no live stream grid)** | PRD: **minimal, functional**; **avoid complex dashboards**; **clarity**; **no continuous live stream**. | Remove continuous live stream grid from Dashboard. Show: recent alerts (with snapshot thumbnails), camera health (status), system status. Camera preview available on-demand in Settings (Test button). Alert snapshots captured and displayed when alerts raised. | `frontend/` Dashboard page and layout |
| **Biometric encryption at rest** | PRD: **biometric templates stored locally and encrypted**. | Encrypt FAISS index blobs and metadata at rest. Use `cryptography` (Apache 2.0) Fernet: key from env/secret store; encrypt before write, decrypt on load. Application-level only; no third-party sharing. | `core/database.py`, `core/body_database.py`, new `utils/crypto_io.py` |
| **Alert generation ≤1 s** | PRD: **alert within 1 s of event**. | Measure event → AlertEngine → first channel send. Keep alert path async but fast; avoid long sync work (e.g. heavy IO) before queueing. Add latency check in tests. | `core/alert_engine.py`, pipeline integration |
| **Demo: ≥2 h, no crashes** | PRD: **run ≥2 h**, **no crashes during demo**. | Stress-test pipeline + API; fix leaks (handles, memory). Add health checks and graceful degradation (e.g. skip frame vs crash). Log and monitor restarts. | Pipeline, API server, deployment |

### 12.2 TO BE ADDED — How to Build, Tools, Logic

**Open-source only** (Apache 2.0, BSD, MIT). No GPL or copyleft. All tools below are permissive-license.

---

#### 12.2.1 Digital fencing & camera zone detection (TO BE ADDED)

**What**  
Polygon-based zones per camera; access rules per zone; detect person-in-zone; trigger events/alerts on violation. **From the admin’s perspective this is a purely visual action** (drawing zones over the camera image); the system derives and stores polygon coordinates internally.

**Tools**
- **Shapely** (BSD-3): `Polygon`, `Point`, `.contains()` for point-in-polygon. Store zone definitions as list of `[(x,y), ...]` per camera (pixel coords or normalized).
- **Config**: Extend `config.py` / zone JSON with `zone_polygons: { camera_id: [ { zone_id, name, polygon: [[x,y],...], access_rules: {...} } ] }`.

**How to build**
1. **Zone config layer**  
   - Add `core/zone_config.py`: load polygons and rules, expose `get_zones(camera_id)`, `get_rules(zone_id)`.
2. **Zone engine**  
   - New `core/zone_engine.py`. Input: camera_id, list of `(person_bbox_center_xy)` from DetectionEngine. For each zone polygon (Shapely), test `polygon.contains(Point(x,y))`. Emit `(person_id, zone_id, entering|exiting)` events. Use simple “was inside / now inside” state per track to avoid duplicate events.
3. **Access rules**  
   - Rules: e.g. `allowed_roles`, `allowed_identity_ids`, `time_windows`. On `entering` event, evaluate identity + time; if violation → call AlertEngine with `zone_violation` rule type.
4. **Visualizer**  
   - Draw zone boundaries (see §12.1): `cv2.polylines` from `zone_polygons` per camera. Render overlays only for: (1) on-demand preview/test (Settings → Test button), (2) alert snapshot capture. No continuous Dashboard video stream.
5. **UI / API**  
   - **UI (Settings → Zones):** For each camera, show a still frame (or live frame snapshot) and allow the admin to **draw zones directly on top of the image** – either by clicking to place vertices or by freehand “pencil” drawing. The UI samples the drawn path into a series of points and normalizes them to pixel coordinates; these become the polygon used by Shapely/ZoneEngine. Admins only see business-friendly fields (zone name, type, access rules), never raw coordinates.
   - **API:** `GET/PUT /api/config/zones` extended with polygons and rules; UI sends/receives polygon point arrays. Optional `POST /api/config/zones/camera` to assign polygon set to camera.

**Logic**
- Person centroid in polygon → inside. Transition not_inside → inside → “entering”; inside → not_inside → “exiting”. Cooldown per (zone, track) to avoid flapping. Violation = entering + (identity not allowed or outside time window).

---

#### 12.2.2 Face extraction and management (TO BE ADDED)

**What**  
Pull faces from live feeds, store similar faces, let users add/view/remove (incl. attach to identity).

**Tools**
- **Existing**: InsightFace SCRFD (detection), ArcFace (embedding), FAISS (search). scikit-learn for clustering (e.g. `AgglomerativeClustering` or `DBSCAN` on embeddings).
- **Storage**: New `data/extracted_faces/` (crops + JSON metadata). Optional separate FAISS index for “unassigned” extracted faces, or reuse review queue storage with `source: live_extraction`.

**How to build**
1. **Extractor**  
   - New `core/face_extractor.py`. In pipeline, after DetectionEngine + IdentityManager: for each “Unknown” or low-confidence face, crop, compute ArcFace embedding, push to async queue. Worker writes crop to `data/extracted_faces/`, appends to `extracted_faces.json` (embedding, `camera_id`, `timestamp`, `track_id`).
2. **Clustering**  
   - Batch job or periodic task: load recent embeddings, cluster (e.g. scikit-learn `AgglomerativeClustering` with `linkage=ward`, threshold by distance). Store `cluster_id` in metadata. Serve “face galleries” per cluster via API.
3. **Management API**  
   - `GET /api/extracted-faces` (clusters, filters). `POST /api/extracted-faces/{id}/assign-identity` (add to existing identity), `POST /api/extracted-faces/{id}/create-identity` (new identity), `DELETE /api/extracted-faces/{id}`. Reuse enrollment flow for “add to identity” (append embedding + metadata to FaceDatabase/BodyDatabase as today).
4. **UI**  
   - New “Face extraction” page or Review tab: list clusters, galleries; assign to identity, create new, or remove.

**Logic**
- Extract only Unknown / low-confidence; cooldown per track to limit duplicates. Clustering: cosine distance on embeddings; merge small clusters if needed. Assign = add embedding to identity, remove from extracted pool; create = new identity + add; remove = delete from `extracted_faces` and files.

---

#### 12.2.2a Partial-face identity (TO BE ADDED)

**What**  
When face is partly visible (e.g. mask, angle, occlusion), use visible face region for matching before invoking body/gait fallback; improves accuracy and reduces false positives when fallback path is triggered.

**Tools**
- **Existing**: InsightFace SCRFD (detection on visible region), ArcFace (embedding from crop). Same FaceDatabase; optional lower threshold or weighted fusion when used with body/gait.

**How to build**
1. **Partial-face path in IdentityManager**  
   - When full-face similarity < threshold but a face region is detected (e.g. eyes + forehead, half face), crop visible region, run ArcFace → search FaceDatabase. If similarity ≥ `PARTIAL_FACE_THRESHOLD` (e.g. 0.55), assign or suggest identity; else continue to body ReID.
2. **Enrollment**  
   - Allow partial-face templates from live extraction or review “Add-to-existing”; store in same FaceDatabase with metadata flag `is_partial` (optional) for fusion weighting.
3. **Config**  
   - `PARTIAL_FACE_ENABLED`, `PARTIAL_FACE_THRESHOLD`, optional `PARTIAL_FACE_WEIGHT` for modality fusion.

**Logic**
- Face (full) > partial face > body > gait. Partial-face used only when full-face match fails; reduces false positives by avoiding body-only match when partial face is available.

---

#### 12.2.3 Gait detection (TO BE ADDED)

**What**  
Identify person by walking style when face (full/partial) and body match are weak or missing; used with partial obscure face identity to improve accuracy and reduce false positives on fallback path.

**Tools (all permissive)**
- **Option A — Pose-based proxy**: **MediaPipe** (Apache 2.0) `mediapipe.solutions.pose` for 2D keypoints. Extract keypoints over sliding window (e.g. 1–2 s); normalize and flatten → vector; optionally project via PCA. Compare to stored “gait” vectors per identity (cosine similarity). No dedicated gait model.
- **Option B — Silhouette-based**: Use existing person bbox crops over time; binary silhouette (background subtraction or segmentation). Encode temporal sequence (e.g. simple RNN or 1D conv) and store embedding. More dev effort.
- **Option C — OpenGait** (if license verified Apache/MIT/BSD): `github.com/ShiqiYu/OpenGait`. Gait silhouettes → model → gait embedding. Integrate as optional module; same similarity-search pattern as face/body.

**How to build (Option A)**
1. **Gait module**  
   - New `core/gait_module.py`. Input: sequence of frames + person bbox per frame (from tracker). Crop person, run MediaPipe Pose → 33 keypoints. Over N frames, build `(T, 33*3)` array; normalize (scale, center), optionally reduce dims (PCA). Output: gait descriptor vector.
2. **Storage**  
   - New `data/gait_db/`: JSON metadata + optional FAISS index for gait vectors. Link to `identity_id`. Enrollment: optional “gait enrollment” step (person walks in view); same for extraction from live.
3. **Recognition**  
   - When face/body no match or low confidence, call `GaitModule.identify(sequence)`. Search gait DB; if above threshold, suggest or assign identity. Fuse with face/body (e.g. weighted vote or override only when face/body absent).
4. **Config**  
   - `ENABLE_GAIT`, `GAIT_WINDOW_FRAMES`, `GAIT_THRESHOLD`, `GAIT_WEIGHT` in config.

**Logic**
- Gait used only as fallback or reinforce. Prioritize face > partial face > body > gait. Enrollment from existing video (person walking in view ~1–2 s) or optional dedicated “walk in view”; same pipeline for enrollment and live. Fuse with partial-face/body via configurable weights (e.g. weighted vote).

---

#### 12.2.8 SOTA models and permissive licensing (Requires changes)

**What**  
Adopt state-of-the-art, permissively licensed models/libraries to improve detection accuracy, ReID accuracy, and tracking stability (fewer ID switches, fewer false positives).

**Changes**
1. **Person detection**  
   - Prefer **RT-DETR** (Apache 2.0, e.g. lyuwenyu/rt-detr): higher AP than person-detection-0202; NMS-free; run via OpenVINO or ONNX Runtime on CPU. Config: `PERSON_DETECTOR=rtdetr` | `openvino`. Fallback: keep person-detection-0202.
2. **Body ReID**  
   - Switch to **person-reidentification-retail-0277** (OpenVINO, Apache 2.0): 96.2% rank@1, 87.7% mAP Market-1501 vs 0287. Update `BODY_REID_MODEL_XML` / model path to 0277. Config: `BODY_REID_MODEL=0277` | `0287`.
3. **Tracking**  
   - Prefer **Deep OC-SORT** (MIT, e.g. GerardMaggiolino/Deep-OC-SORT): adaptive ReID, SOTA MOT17/MOT20; fewer ID switches than ByteTrack. New `core/tracker_deep_ocsort.py` or replace `bytetrack_tracker.py`. Config: `TRACKER=deep_ocsort` | `bytetrack`.
4. **Face**  
   - Keep **InsightFace** SCRFD + ArcFace (Apache 2.0 code); already SOTA open-source for face. No change required except partial-face path (§12.2.2a).

**Logic**
- All components remain CPU-friendly. RT-DETR and Deep OC-SORT integrate with existing pipeline; 0277 is drop-in replacement for 0287 in BodyReID. Permissive licenses (Apache 2.0, MIT) for commercial deployment.

---

#### 12.2.9 Recognition Quality & Template Refresh (PRD §12 — How to Do It)

**What**  
Technical implementation of PRD §12: when training data is poor, improve recognition via template refresh and quality-driven re-enrollment. No neural network retraining; system uses pre-trained models + embedding similarity.

**Implementations (mostly Implemented)**

| Flow | Where | How |
|------|-------|-----|
| **Template refresh (replace poor images)** | `PUT /api/identities/{id}/update`, `POST /api/identities/{name}/faces`, `DELETE /api/identities/{name}/faces/{faiss_index}`, `PUT /api/identities/{name}/body_images` | Admin calls APIs to add/replace/remove face or body images. On add: decode image → detect face/crop body → extract embedding (ArcFace / OpenVINO 0277) → add to FAISS + metadata. On remove: delete from FAISS, update metadata. On replace: remove old, add new. IdentityManager uses updated DB on next recognition. |
| **Add more templates (multi-template)** | Same APIs; enrollment already supports multi-template | `POST /api/identities/{name}/faces` adds face; `PUT /api/identities/{name}/body_images` adds body views. FaceDatabase/BodyDatabase support multiple embeddings per identity. Multi-template improves coverage (angles, lighting). |
| **Quality validation at enrollment** | `POST /api/identities/enroll`, enrollment pipeline | SCRFD returns `det_score`, `yaw`, `blur`, `face_size`. Reject if no face detected or `det_score` below `FACE_DETECTION_CONFIDENCE` (e.g. 0.30). Optional: reject on high blur or extreme yaw. Return clear error (e.g. "Face not detected" or "Image quality too low"). Same checks on `POST /api/identities/{name}/faces`. |
| **Human review Add-to-existing** | `POST /api/review/action` with `action: ADD_EXISTING`, `selected_person` | Review entry has embedding + crop. On action: add embedding to FaceDatabase for `selected_person` (same flow as add face). Remove from review queue. |
| **Quality metrics for re-enrollment targeting** | `GET /api/metrics/body_quality` | Returns per-identity or aggregate metrics (e.g. body image quality, embedding count). Frontend or admin uses to identify identities needing re-enrollment. Extend if needed: add face quality metrics (e.g. avg `det_score`, blur) per identity. |
| **Threshold tuning** | `PUT /api/config` | `SystemConfig` includes `STRICT_MATCH_THRESHOLD` (0.70), `BODY_REID_THRESHOLD` (0.60), `PARTIAL_FACE_THRESHOLD` (0.55). IdentityManager uses these in similarity checks. Tune as template quality improves (e.g. raise threshold to reduce false positives). |
| **Face extraction Add-to-existing** | §12.2.2 | When Face Extractor exists: `POST /api/extracted-faces/{id}/assign-identity` adds extracted face to existing identity; same as Add-to-existing from review. |

**Logic**
- No model retraining. Improvement = better templates + threshold tuning.
- Edit identity APIs trigger embedding regeneration; FAISS and metadata updated atomically where possible.
- Quality validation at enrollment prevents bad data; quality metrics API supports proactive re-enrollment.

---

#### 12.2.4 Image preprocessing (TO BE ADDED)

**What**  
Optional low-light / low-contrast enhancement; configurable frame sampling.

**Tools**
- **OpenCV** (Apache 2.0): `cv2.createCLAHE`, `cv2.cvtColor` (BGR↔LAB). CLAHE on L channel only; merge back to BGR. No extra deps.
- **Frame sampling**: Already have FPS throttling; formalise as “process every Nth frame” (config `FRAME_SAMPLE_INTERVAL`).

**How to build**
1. **Preprocess step**  
   - New `core/preprocess.py` or extend pipeline. If `ENABLE_LOWLIGHT_ENHANCE`: convert frame to LAB, apply `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` on L, merge, convert back. Optional gamma correction or `cv2.detailEnhance` for contrast.
2. **Frame sampling**  
   - In main loop, `if frame_index % FRAME_SAMPLE_INTERVAL != 0: continue` for detection/recognition (still capture and display every frame if needed). Config: `FRAME_SAMPLE_INTERVAL` (default 1).
3. **Config**  
   - `ENABLE_LOWLIGHT_ENHANCE`, `CLAHE_CLIP_LIMIT`, `CLAHE_GRID_SIZE`, `FRAME_SAMPLE_INTERVAL`.

**Logic**
- Preprocess runs before detection. Sampling reduces CPU and latency; may slightly delay recognition on skipped frames (tracking remains on full FPS if separate).

---

#### 12.2.5 Offline operation & log sync (TO BE ADDED)

**What**  
Continue recognition and alerting without internet; sync logs (and optional alerts) when connectivity restored.

**Tools**
- **SQLite** (public domain): Local queue for log entries and optionally outbound alerts. `sqlite3` stdlib.
- **Connectivity check**: Simple `requests.get` to fixed URL with timeout, or configurable “ping” endpoint. Retry with backoff.

**How to build**
1. **Offline queue**  
   - New `core/offline_queue.py`. Tables: `log_queue` (id, timestamp, level, message, metadata JSON, synced bool), `alert_queue` (id, payload JSON, synced bool). Append on log write or alert send when offline.
2. **Connectivity**  
   - `utils/connectivity.py`: `is_online()` → try HTTP GET; cache result for N seconds. Pipeline and AlertEngine check before log/alert; if offline, write to queue instead of remote.
3. **Sync worker**  
   - Background thread or periodic task: when `is_online()`, drain `log_queue` and `alert_queue` (e.g. POST to logging/alert endpoint or cloud), mark `synced=1`, delete or archive. Retry on failure; keep order.
4. **Config**  
   - `OFFLINE_QUEUE_DB_PATH`, `SYNC_ENDPOINT` (or equivalent), `CONNECTIVITY_CHECK_URL`, `SYNC_INTERVAL_SECONDS`.

**Logic**
- All recognition and alerting run as today. Only I/O to “remote” (logging, Telegram, SMS) is deferred when offline. Local dashboard and APIs remain available.

---

#### 12.2.6 1080p and RTSP (testing) — see §12.1

Handled under **Requires changes** (Video capture). No new component.

---

#### 12.2.7 Encryption at rest for biometrics — see §12.1

Handled under **Requires changes** (Biometric encryption). Use `cryptography` Fernet.

---

#### 12.2.10 Jasmin SMS gateway integration (TO BE ADDED)

**What**  
Send SMS alerts via **Jasmin SMS Gateway** (Apache 2.0) as the recommended open-source alternative to Twilio. Supports configurable mobile numbers; same payload rules (timestamp, camera ID, zone, short message; image via link). Jasmin is a self-hosted, enterprise-grade SMS gateway with SMPP support, high performance, and production-ready features.

**Tools & Dependencies**
- **Jasmin SMS Gateway** (Apache 2.0): `github.com/jookies/jasmin` (1,154 stars). Python/Twisted-based SMS gateway with REST API, SMPP client/server, store-and-forward, Unicode support, and advanced routing.
- **HTTP client**: `requests` (existing) for synchronous calls or `httpx` for async.
- **Docker** (optional): Jasmin official Docker image for easy deployment.
- **RabbitMQ**: Message broker for store-and-forward (included in Docker setup).
- **Redis**: In-memory storage for DLR tracking and billing (included in Docker setup).

**Architecture Overview**
```
AlertEngine (Python) → HTTP POST /secure/send (Basic Auth)
    ↓
Jasmin SMS Gateway (Python/Twisted, port 1401)
    ↓
SMPP connection (port 2775) → Mobile Carrier SMSC
    ↓
SMS delivered to ALERT_MOBILE_NUMBERS
```

**How to build**

**1. Jasmin Deployment (Docker)**

Create `docker-compose.jasmin.yml`:
```yaml
version: '3.8'

services:
  jasmin:
    image: jookies/jasmin:latest
    container_name: jasmin-sms-gateway
    ports:
      - "1401:1401"  # REST API (HTTP)
      - "2775:2775"  # SMPP server
      - "8990:8990"  # Management console (telnet)
    volumes:
      - ./jasmin-config:/etc/jasmin/resource
      - ./jasmin-logs:/var/log/jasmin
      - jasmin-store:/etc/jasmin/store
    environment:
      - REDIS_CLIENT_HOST=redis
      - AMQP_BROKER_HOST=rabbitmq
      - RESTAPI_MODE=1  # Enable REST API
      - RESTAPI_PORT=1401
      - RESTAPI_LOG_LEVEL=INFO
    depends_on:
      - redis
      - rabbitmq
    restart: unless-stopped
    networks:
      - jasmin-network

  redis:
    image: redis:7-alpine
    container_name: jasmin-redis
    volumes:
      - redis-data:/data
    restart: unless-stopped
    networks:
      - jasmin-network

  rabbitmq:
    image: rabbitmq:3.12-management-alpine
    container_name: jasmin-rabbitmq
    environment:
      - RABBITMQ_DEFAULT_USER=guest
      - RABBITMQ_DEFAULT_PASS=guest
    ports:
      - "15672:15672"  # Management UI (optional)
    volumes:
      - rabbitmq-data:/var/lib/rabbitmq
    restart: unless-stopped
    networks:
      - jasmin-network

volumes:
  jasmin-store:
  redis-data:
  rabbitmq-data:

networks:
  jasmin-network:
    driver: bridge
```

Deploy:
```bash
docker-compose -f docker-compose.jasmin.yml up -d
```

**2. Jasmin Configuration**

Connect to Jasmin management console:
```bash
telnet localhost 8990
# Default credentials: jcliadmin / jclipwd
```

Configure SMPP connection to carrier:
```bash
# Add SMPP connector (replace with your carrier's SMPP details)
smppccm -a
> cid: carrier1
> host: smpp.carrier.com
> port: 2775
> username: your_smpp_username
> password: your_smpp_password
> submit_throughput: 10  # SMS per second
ok

# Start connector
smppccm -1 carrier1
ok

# Add default route
morouter -a
> type: DefaultRoute
> connector: smppc(carrier1)
ok

# Add HTTP user for REST API
httpccm -a
> username: sms_api_user
> password: secure_password_here
> uid: user1
ok
```

Save configuration:
```bash
persist
```

**3. SMS Sender Module**

Create `services/jasmin_sms.py`:
```python
"""
Jasmin SMS Gateway integration for alert delivery.
Sends SMS via Jasmin REST API with Basic Auth.
"""
import requests
from requests.auth import HTTPBasicAuth
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class JasminSMSService:
    """Jasmin SMS Gateway client"""
    
    def __init__(self, base_url: str, username: str, password: str, 
                 from_number: Optional[str] = None, timeout: int = 10):
        """
        Initialize Jasmin SMS service.
        
        Args:
            base_url: Jasmin REST API base URL (e.g., http://localhost:1401)
            username: HTTP API username (configured in Jasmin)
            password: HTTP API password
            from_number: Default sender ID/number (optional)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.auth = HTTPBasicAuth(username, password)
        self.from_number = from_number
        self.timeout = timeout
        self.send_url = f"{self.base_url}/secure/send"
    
    def send_sms(self, to: str, message: str, from_number: Optional[str] = None,
                 dlr_url: Optional[str] = None, dlr_level: int = 1) -> Dict:
        """
        Send single SMS via Jasmin REST API.
        
        Args:
            to: Recipient phone number (E.164 format, e.g., +911234567890)
            message: SMS content (≤160 chars for single SMS, auto-concatenates if longer)
            from_number: Sender ID/number (overrides default)
            dlr_url: Delivery receipt callback URL (optional)
            dlr_level: DLR level (1=final only, 2=all, 3=none)
        
        Returns:
            Dict with 'success' (bool) and 'message_id' or 'error'
        
        Raises:
            requests.RequestException: On network/HTTP errors
        """
        payload = {
            'to': to,
            'content': message,
            'dlr-level': dlr_level,
        }
        
        # Add sender ID if provided
        sender = from_number or self.from_number
        if sender:
            payload['from'] = sender
        
        # Add DLR callback if provided
        if dlr_url:
            payload['dlr-url'] = dlr_url
        
        try:
            response = requests.post(
                self.send_url,
                data=payload,  # Jasmin expects form data, not JSON
                auth=self.auth,
                timeout=self.timeout
            )
            
            # Jasmin returns 200 with "Success" or error message
            response.raise_for_status()
            
            response_text = response.text.strip()
            
            if 'Success' in response_text:
                # Extract message ID from response (format: "Success \"message_id\"")
                message_id = response_text.split('"')[1] if '"' in response_text else None
                logger.info(f"SMS sent to {to}, message_id: {message_id}")
                return {'success': True, 'message_id': message_id}
            else:
                logger.error(f"SMS failed to {to}: {response_text}")
                return {'success': False, 'error': response_text}
        
        except requests.RequestException as e:
            logger.error(f"SMS request failed to {to}: {e}")
            raise
    
    def send_bulk_sms(self, recipients: List[str], message: str,
                      from_number: Optional[str] = None) -> Dict[str, Dict]:
        """
        Send SMS to multiple recipients.
        
        Args:
            recipients: List of phone numbers
            message: SMS content
            from_number: Sender ID/number (optional)
        
        Returns:
            Dict mapping phone number to result {'success': bool, ...}
        """
        results = {}
        
        for number in recipients:
            try:
                result = self.send_sms(number, message, from_number)
                results[number] = result
            except Exception as e:
                results[number] = {'success': False, 'error': str(e)}
        
        return results
    
    def health_check(self) -> bool:
        """
        Check if Jasmin API is reachable.
        
        Returns:
            True if API responds, False otherwise
        """
        try:
            # Jasmin has no dedicated health endpoint, so we test auth
            response = requests.get(
                f"{self.base_url}/secure/send",  # Will return 405 Method Not Allowed
                auth=self.auth,
                timeout=5
            )
            # Any response (even error) means API is up
            return True
        except requests.RequestException:
            return False
```

**4. AlertEngine Integration**

Update `core/alert_engine.py`:
```python
from services.jasmin_sms import JasminSMSService
from services.twilio_sms import TwilioSMSService  # existing
import config

class AlertEngine:
    def __init__(self):
        # ... existing init ...
        
        # Initialize SMS service based on config
        self.sms_service = None
        if config.SMS_GATEWAY_TYPE == 'jasmin':
            self.sms_service = JasminSMSService(
                base_url=config.JASMIN_BASE_URL,
                username=config.JASMIN_USER,
                password=config.JASMIN_PASSWORD,
                from_number=config.SMS_FROM_NUMBER  # optional
            )
        elif config.SMS_GATEWAY_TYPE == 'twilio':
            self.sms_service = TwilioSMSService(
                account_sid=config.TWILIO_ACCOUNT_SID,
                auth_token=config.TWILIO_AUTH_TOKEN
            )
    
    def send_alert(self, alert_data: Dict):
        """Send alert via all enabled channels"""
        # ... existing WebSocket, Telegram logic ...
        
        # SMS channel
        if self.sms_service and 'sms' in config.ALERT_CHANNELS:
            self._send_sms_alert(alert_data)
    
    def _send_sms_alert(self, alert_data: Dict):
        """Send SMS alert to configured mobile numbers"""
        # Build smartphone-friendly message (≤160 chars for single SMS)
        message = self._build_sms_message(alert_data)
        
        # Send to all configured numbers
        for number in config.ALERT_MOBILE_NUMBERS:
            try:
                result = self.sms_service.send_sms(
                    to=number,
                    message=message
                )
                
                if result['success']:
                    logger.info(f"SMS alert sent to {number}: {result.get('message_id')}")
                else:
                    logger.error(f"SMS alert failed to {number}: {result.get('error')}")
            
            except Exception as e:
                logger.error(f"SMS alert exception for {number}: {e}")
    
    def _build_sms_message(self, alert_data: Dict) -> str:
        """
        Build SMS message from alert data.
        Keep ≤160 chars for single SMS to avoid concatenation charges.
        """
        # Format: 🚨 TYPE\n📍 ZONE\n🕒 TIME\n📷 CAM
        message = f"🚨 {alert_data['alert_type']}\n"
        message += f"📍 {alert_data['zone']}\n"
        message += f"🕒 {alert_data['timestamp'][:16]}\n"  # Truncate timestamp
        message += f"📷 {alert_data['camera_id']}"
        
        # Optional: Add snapshot link if short enough
        if len(message) < 120 and alert_data.get('snapshot_url'):
            message += f"\n🔗 {alert_data['snapshot_url']}"
        
        return message
```

**5. Configuration**

Update `config.py`:
```python
# SMS Gateway Configuration
SMS_GATEWAY_TYPE = 'jasmin'  # Options: 'jasmin', 'twilio', None (disable SMS)

# Jasmin SMS Gateway (when SMS_GATEWAY_TYPE='jasmin')
JASMIN_BASE_URL = os.getenv('JASMIN_BASE_URL', 'http://localhost:1401')
JASMIN_USER = os.getenv('JASMIN_USER', 'sms_api_user')
JASMIN_PASSWORD = os.getenv('JASMIN_PASSWORD', 'secure_password_here')
SMS_FROM_NUMBER = os.getenv('SMS_FROM_NUMBER', None)  # Optional sender ID

# Twilio (when SMS_GATEWAY_TYPE='twilio')
TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID', '')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '')

# Alert recipients
ALERT_MOBILE_NUMBERS = [
    '+911234567890',  # School admin
    '+919876543210',  # Security head
]

# Alert channels
ALERT_CHANNELS = ['websocket', 'telegram', 'sms']  # Enable SMS
```

**6. API Test Endpoint**

Add to `api_server.py`:
```python
@app.post("/api/alerts/test/sms")
async def test_sms_alert(phone_number: Optional[str] = None):
    """Test SMS alert delivery"""
    if not alert_engine.sms_service:
        return {"success": False, "error": "SMS service not configured"}
    
    # Use provided number or first configured number
    test_number = phone_number or config.ALERT_MOBILE_NUMBERS[0]
    
    test_message = f"🧪 Test SMS from School CCTV System\n🕒 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    
    try:
        result = alert_engine.sms_service.send_sms(
            to=test_number,
            message=test_message
        )
        return {"success": result['success'], "result": result}
    except Exception as e:
        return {"success": False, "error": str(e)}
```

**7. Deployment Checklist**

- [ ] Deploy Jasmin via Docker (docker-compose.jasmin.yml)
- [ ] Configure SMPP connector with carrier credentials
- [ ] Create HTTP API user in Jasmin console
- [ ] Update config.py with Jasmin credentials
- [ ] Test Jasmin health: `curl http://localhost:1401/secure/send` (should return 405)
- [ ] Test SMS send: `POST /api/alerts/test/sms`
- [ ] Monitor Jasmin logs: `docker logs jasmin-sms-gateway`
- [ ] Set up DLR callback endpoint (optional, for delivery tracking)

**Logic & Best Practices**
- **SMSC requirement**: Jasmin does not provide SMS delivery; school must have SMPP credentials from a mobile carrier or SMS aggregator (e.g., Twilio, Nexmo, local carrier).
- **Message length**: Keep ≤160 chars for single SMS to avoid concatenation charges. Unicode (e.g., emojis) reduces limit to ~70 chars.
- **Cooldown**: Use same cooldown as other alert channels (30s per rule/zone) to prevent SMS spam.
- **Error handling**: Log all SMS failures; do not block other alert channels if SMS fails.
- **Cost tracking**: Jasmin supports billing; enable if needed for cost monitoring.
- **DLR (Delivery Reports)**: Optional; configure `dlr_url` to receive delivery status callbacks.
- **Security**: Use HTTPS for Jasmin API in production; store credentials in environment variables or secret manager.
- **Scalability**: Jasmin handles high traffic; configure `submit_throughput` in SMPP connector based on carrier limits.

**Alternative: Android SMS Gateway** (for small deployments without SMSC)
- If SMPP/carrier connection unavailable, use **Android SMS Gateway** (Apache 2.0): `github.com/android-sms-gateway/server`.
- Requires Android phone with SIM card; no SMSC needed.
- Suitable for <1000 SMS/day; see §12.2.10a for integration guide.

---

### 12.3 New Dependencies (TO BE ADDED / Requires changes)

| Package / Component | License | Purpose |
|--------------------|---------|---------|
| **Shapely** | BSD-3 | Polygon zones, point-in-polygon |
| **cryptography** | Apache 2.0 | Encrypt FAISS/metadata at rest |
| **mediapipe** | Apache 2.0 | Pose keypoints extraction for GaitGraph input |
| **torch-geometric** | MIT | Graph operations for GaitGraph GCN |
| **GaitGraph** (github.com/tteepe/GaitGraph) | MIT | Pose-based gait recognition via GCN |
| **RT-DETR** (e.g. lyuwenyu/rt-detr or Ultralytics RT-DETR) | Apache 2.0 | Person detection (SOTA); optional primary detector |
| **Deep OC-SORT** (e.g. GerardMaggiolino/Deep-OC-SORT) | MIT | Multi-object tracking (SOTA); fewer ID switches |
| **Jasmin SMS Gateway** (github.com/jookies/jasmin) | Apache 2.0 | Self-hosted SMS gateway with SMPP support; Twilio alternative |
| **react-konva** (npm) | MIT | React bindings for Konva.js; interactive canvas for zone drawing UI |
| **konva** (npm) | MIT | HTML5 canvas library for polygon drawing, editing, transformations |
| **use-image** (npm) | MIT | React hook for loading images in Konva canvas |
| **react-image-annotate** (npm, alternative) | MIT | Full-featured annotation tool with polygon, bbox, point support; zoom, pan |

### 12.4 New / Modified Config (Appendix)

- **Zones**: `zone_polygons`, `zone_access_rules` (see §12.2.1).
- **Alerts**: `ALERT_MOBILE_NUMBERS`, `ALERT_DEVICE_IDS`; **SMS gateway**: `SMS_GATEWAY_TYPE` (twilio | jasmin | None), `JASMIN_BASE_URL`, `JASMIN_USER`, `JASMIN_PASSWORD`, `SMS_FROM_NUMBER` (optional sender ID) (§12.2.10).
- **Preprocessing**: `ENABLE_LOWLIGHT_ENHANCE`, `CLAHE_*`, `FRAME_SAMPLE_INTERVAL`.
- **Partial-face**: `PARTIAL_FACE_ENABLED`, `PARTIAL_FACE_THRESHOLD`, `PARTIAL_FACE_WEIGHT` (§12.2.2a).
- **Gait**: `ENABLE_GAIT`, `GAIT_MODEL_PATH`, `GAIT_WINDOW_FRAMES`, `GAIT_THRESHOLD`, `GAIT_WEIGHT`, `GAIT_DESCRIPTOR_DIM` (§12.2.3).
- **SOTA models**: `PERSON_DETECTOR` (rtdetr | openvino), `BODY_REID_MODEL` (0277 | 0287), `TRACKER` (deep_ocsort | bytetrack) (§12.2.8).
- **Offline**: `OFFLINE_QUEUE_DB_PATH`, `SYNC_*`, `CONNECTIVITY_CHECK_*`.

---

## Appendix A: Configuration Reference

### A.1 Key Configuration Files

#### A.1.1 config.py
Main configuration file containing:
- Paths (databases, models, logs, snapshots)
- Feature flags (ENABLE_PERSON_DETECTION, ENABLE_BODY_REID)
- Thresholds (recognition, detection, alerts)
- Zone policies (ZONE_POLICIES, CAMERA_ZONES); **(TO BE ADDED)** zone polygons, access rules (§12.2.1)
- Alert rules (ALERT_RULES, ALERT_CHANNELS); **(Requires changes)** ALERT_MOBILE_NUMBERS, ALERT_DEVICE_IDS (§12.1); **(TO BE ADDED)** SMS gateway: SMS_GATEWAY_TYPE, JASMIN_BASE_URL, JASMIN_USER, JASMIN_PASSWORD (§12.2.10)
- **(TO BE ADDED)** Preprocessing: ENABLE_LOWLIGHT_ENHANCE, CLAHE_CLIP_LIMIT, CLAHE_GRID_SIZE, FRAME_SAMPLE_INTERVAL (§12.2.4)
- **(TO BE ADDED)** Partial-face: PARTIAL_FACE_ENABLED, PARTIAL_FACE_THRESHOLD, PARTIAL_FACE_WEIGHT (§12.2.2a)
- **(TO BE ADDED)** Gait: ENABLE_GAIT, GAIT_WINDOW_FRAMES, GAIT_THRESHOLD, GAIT_WEIGHT (§12.2.3)
- **(Requires changes)** SOTA models: PERSON_DETECTOR, BODY_REID_MODEL, TRACKER (§12.2.8)
- **(TO BE ADDED)** Offline: OFFLINE_QUEUE_DB_PATH, SYNC_ENDPOINT, CONNECTIVITY_CHECK_URL, SYNC_INTERVAL_SECONDS (§12.2.5)

#### A.1.2 cameras.json
Camera registry file:
```json
{
  "cameras": [
    {
      "camera_id": "Camera-1",
      "name": "Main Entrance",
      "rtsp_url": "rtsp://user:pass@192.168.1.100:554/stream",
      "enabled": true,
      "target_fps": 15
    }
  ]
}
```

### A.2 Environment Variables
- `TELEGRAM_BOT_TOKEN`: Telegram bot token
- `TELEGRAM_CHAT_ID`: Telegram chat ID
- `SMS_GATEWAY_TYPE`: SMS gateway type (`twilio` | `jasmin` | omit to disable SMS)
- **Twilio (when SMS_GATEWAY_TYPE=twilio):**
  - `TWILIO_ACCOUNT_SID`: Twilio account SID
  - `TWILIO_AUTH_TOKEN`: Twilio auth token
- **Jasmin (when SMS_GATEWAY_TYPE=jasmin):**
  - `JASMIN_BASE_URL`: Jasmin REST API base URL (e.g. `http://localhost:1401`)
  - `JASMIN_USER`: HTTP API username (configured in Jasmin console)
  - `JASMIN_PASSWORD`: HTTP API password
  - `SMS_FROM_NUMBER`: Optional sender ID/number for outbound SMS
- `VITE_API_BASE_URL`: Frontend API base URL (default: `/api`)
- **(Requires changes / TO BE ADDED)** Encryption key for biometrics (e.g. `BIOMETRIC_ENCRYPTION_KEY` or secret store); optional sync/connectivity URLs for offline (§12.1, §12.2.5).

---

**End of Technical Architecture Document**

*Generated by Architect: `Rules\.bmad-core\agents\architect.md`*

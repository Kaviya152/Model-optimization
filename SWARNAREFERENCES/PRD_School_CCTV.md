# Product Requirements Document (PRD)
## School CCTV Analytics System

**Version:** 1.0  
**Date:** 2026
**Status:** Draft  
**Product Name:** School Video Analytics (Enterprise)  
**Intended Audience:** Business & Product  
**Purpose:** Enterprise-ready, real-time video analytics for school safety using existing CCTV. Supports production deployment and demo-grade use (controlled, on-site) to validate feasibility, latency, and user confidence.

---

## Table of Contents

1. [Vision](#1-vision)
2. [Product Overview](#2-product-overview)
3. [Target Users](#3-target-users)
4. [Goals & Non-Goals](#4-goals--non-goals)
5. [User Stories & Use Cases](#5-user-stories--use-cases)
6. [Scope](#6-scope)
7. [Dashboard & UI](#7-dashboard--ui)
8. [Features & Requirements](#8-features--requirements)
9. [Non-Functional Requirements](#9-non-functional-requirements)
10. [UX / Design Notes](#10-ux--design-notes)
11. [Execution & Success](#11-execution--success)
12. [Note: Recognition Quality & Continuous Improvement](#12-note-recognition-quality--continuous-improvement)
13. [Assumptions, Constraints & Dependencies](#13-assumptions-constraints--dependencies)
14. [Conclusion](#14-conclusion)
15. [Optional Model Choices: Implementation Guidance](#15-optional-model-choices-implementation-guidance)

---

## 1. Vision

A real-time video analytics system that enhances school security through person recognition, automated alerting, and identity management. The product is **enterprise-ready**: scalable, auditable, configurable, and role-aware. It supports both production use and demo-grade, on-site demonstrations.

The system aims to:
- Identify students, staff, parents, and visitors in real time from live video.
- Detect and alert on security threats (unknown persons, unauthorised access, restricted-zone violations).
- Support identity enrolment and management via a clear, minimal admin interface.
- Support zone-aware recognition and digital fencing (polygon-based zones) where implemented.
- Use human-in-the-loop review for uncertain identifications.

---

## 2. Product Overview

An end-to-end video analytics product that processes live CCTV feeds to identify people, detect security events, and generate real-time alerts. It combines face and body-based identification so that persons can be recognised even when the face is not clearly visible. All processing and storage are local; no public or third-party data sharing. The product is designed for single-site deployment (e.g. one school), with optional offline operation and log sync when connectivity returns.

**Business capabilities**
- **Identity management:** Enrol, view, edit, delete identities; store face (including partial-face templates), optional multi-view body images, and optional gait descriptors; generate and store biometric templates locally.
- **Recognition & tracking:** Real-time person detection, tracking across frames (including unidentified persons), tiered recognition: face (primary) → partial face (when partly visible) → body → gait fallback per zone; multi-template face and gait support.
- **Review system:** Flag uncertain detections, cluster similar faces, support Add-new / Add-to-existing / Reject and bulk actions.
- **Alerting:** Rule-based evaluation, multi-channel delivery (dashboard, messaging, SMS), alerts to configured mobile numbers/devices; every alert includes timestamp, camera ID, zone name, and image snapshot.
- **Video ingestion:** Accept feeds from existing CCTV (e.g. 1–2 for demo, more for production), optional file/webcam/screen inputs; auto-reconnect on disconnect.

---

## 3. Target Users

| Role | Capability | Authorised Job |
|------|------------|----------------|
| **School Administrator** | Manages system, safety, auditability | Enrol identities, review queue, configure zones and alerts, monitor health |
| **Security Staff** | Monitors and responds to incidents | View and acknowledge alerts (with snapshots), review history, check camera health status |
| **IT Administrator** | Maintenance and configuration | Configure cameras and system, troubleshoot, view logs |
| **Product Demonstrator (Internal)** | Runs demos, onboards users | Set up and run demo, onboard users, explain behaviour |
| **School Principal** | Oversight | View dashboard, review alerts, access reports |
| **Parents** | Notification recipients | Receive alerts when configured; no dashboard access |

---

## 4. Goals & Non-Goals

**Goals**
- Demonstrate real-time identification and tracking using existing CCTV feeds.
- Demonstrate restricted-area monitoring via digital fencing.
- Demonstrate low-latency alerting to a mobile device.
- Prove the system can function locally without continuous internet connectivity.

**Non-Goals**
- Full-scale deployment across all cameras (for demo).
- Long-term data storage and analytics.
- Parent-facing applications or dashboards.
- Integration with external government systems.

---

## 5. User Stories & Use Cases

**User Stories**
- As a school administrator, I want to see how quickly the system identifies a known person entering the campus.
- As a security officer, I want to receive instant alerts when someone enters a restricted area.
- As a demonstrator, I want to enrol people quickly and show recognition in real time.

**Use Cases**
- Recognising a pre-enrolled person on camera.
- Detecting an unauthorised person in a restricted zone.
- Sending real-time alerts with visual evidence.
- Tracking entry and exit events.

---

## 6. Scope

**Implemented**
- Video ingestion from CCTV streams, file, webcam, screen; auto-reconnect.
- Face recognition from pre-enrolled images; local storage of biometric templates.
- Optional multi-view body images per identity; body-based matching when face is not used.
- Person detection and tracking; zone-aware recognition policies per camera.
- Review queue: flag uncertain detections, cluster similar faces, Add-new / Add-to-existing / Reject, bulk actions.
- Rule-based alerts (e.g. unknown in restroom, wrong gender, after-hours); multi-channel delivery; alert management (view, filter, acknowledge).
- Dashboard: recent alerts (with snapshots), camera health status, system status; identities, review, alerts, logs, settings. No continuous live stream grid.
- Configuration of thresholds, zones, and alert channels; camera health monitoring; event logs.

**Requires changes (per Kishore's PRD)**
- Alerts must always include timestamp, camera ID, zone name, image snapshot; be readable on a standard smartphone.
- Support configurable mobile numbers/devices for alert delivery.
- Track unidentified persons explicitly across frames (same track, labelled “Unknown”).
- Dashboard UI minimal and functional; avoid complex dashboards; focus on clarity.
- Visual overlays to include zone boundaries when zones are defined (in preview/test mode and alert snapshots only; no continuous live stream grid on Dashboard).
- Biometric templates stored locally and encrypted; no public or third-party data sharing.
- Deployable on a single desktop-class machine; alert generation within 1 second of event; run ≥2 hours without crashes for demo.

**TO BE ADDED**
- Digital fencing: polygon-based zones per camera; access rules per zone; trigger events on violations.
- Camera zone detection: detect feed and define boundaries from configured zones.
- Face extraction and management: pull faces from live feeds, store similar faces, let users add, view, remove.
- Gait detection: identify person by walking style; used when face/body match is weak or missing; enrollment from existing video (person walking in view) or optional dedicated gait capture.
- Partial obscure face identity: when face is partly visible (e.g. mask, angle), use visible face region for matching before falling back to body/gait; reduces false positives and improves accuracy when fallback path is triggered.
- Offline operation: continue recognition and alerting without internet; sync logs when connectivity restored.
- 1080p minimum input support; optional low-light / low-contrast enhancement; configurable frame sampling.
- Product Demonstrator–specific workflows (set up demo, onboard users, explain behaviour).

**Optional model choices (implementation guidance in §15)**
- **Standalone OC-SORT tracker:** For fewer ID switches and better occlusion handling. Detector-agnostic; no YOLOX/ReID dependency. Selected via configuration; same pipeline, swap tracker only.
- **RT-DETR person detection:** For better person detection accuracy (e.g. higher AP). Run via ONNX or OpenVINO on CPU; same tracker and Body ReID. Selected via configuration; swap detector only.

---

## 7. Dashboard & UI

The product exposes a **single admin application** with a minimal, enterprise-ready UI. Avoid clutter; focus on clarity and quick access to live video, alerts, and key actions.

### 7.1 Pages

| Page | Purpose |
|------|---------|
| **Dashboard** | Recent alerts, health, camera status (no continuous live feed grid) |
| **Identities** | Enrol, view, search, filter, edit, delete identities |
| **Review** | Pending review queue, clusters, actions (Add-new, Add-to-existing, Reject, bulk) |
| **Alerts** | Alert list, filters, acknowledge, history |
| **Logs** | Event log, filters, search, pagination |
| **Settings** | Recognition thresholds, zones, alert rules, channels, mobile numbers |

### 7.2 Dashboard widgets, components, and detail cards

The Dashboard is **minimal and functional**: no continuous live stream grid, compact panels for alerts and health, and only widgets for which data is **feasible to obtain** from the running pipeline and API, with clear **business value** for school safety and operations. **Camera feeds are shown only on-demand** (test/preview in Settings) and in alert snapshots.

#### 7.2.1 Primary widgets

| Widget | Description | Data source | Business value |
|--------|-------------|-------------|----------------|
| **Camera test/preview** | On-demand camera feed preview (Settings → Cameras → Test button); shows live feed with overlays for verification only. No continuous grid display on Dashboard. | `/api/cameras/{camera_id}/preview` or `/api/stream/live?camera_id=` (on-demand only) | Verify camera connection and recognition during setup/troubleshooting; not for continuous monitoring. |
| **Recent alerts** | List of latest N alerts (type, severity, time, camera, zone); thumbnail or snapshot link; link to full Alerts page. | `GET /api/alerts/recent?limit=5` (or WebSocket) | Quick view of what needs attention; supports fast response. |
| **Camera health** | Status per camera: connected / disconnected, last frame time, optional basic quality (e.g. “OK” / “Degraded”). | `GET /api/system/health`, `GET /api/cameras/{id}/health`, `GET /api/stream/cameras` | Operational readiness; know which feeds are live. |

#### 7.2.2 Detail cards (compact, optional)

| Card | Content | Data source | Business value |
|------|---------|-------------|----------------|
| **System status** | Single line: “Pipeline running” / “Pipeline stopped”; “API OK” / “API error”. | `GET /api/system/health` (e.g. `pipeline_status`, `api_status`) | At-a-glance system health for admins and demonstrators. |
| **Today’s alert count** | Number of alerts raised today (optionally by severity). | `GET /api/alerts` with `startTime`/`endTime` for today, or aggregated count from API | Simple metric for daily incident load; supports reporting. |
| **Pending review count** | Number of items in review queue (pending). | `GET /api/reviews` or `GET /api/unknown_faces` with `status=PENDING` (total count) | Drives follow-up on uncertain detections; reduces backlog. |
| **Identities enrolled** | Total count of enrolled identities (optional: breakdown by type). | `GET /api/identities` (count or lightweight summary endpoint) | Confirms enrolment coverage; useful for demo and operations. |

#### 7.2.3 Processing metrics (optional, operations-focused)

| Metric | Description | Data source | Business value |
|--------|-------------|-------------|----------------|
| **Processing rate (FPS)** | Frames processed per second for selected camera. | Exposed via `GET /api/system/health` or pipeline metrics (e.g. `processing_fps`) | Confirms real-time performance; supports tuning and capacity planning. |
| **Alert latency** | Time from event to first channel send (e.g. &lt;1 s). | Internal metric from AlertEngine; optional `/api/metrics/alert_latency` or health payload | Validates NFR (alert within 1 s); builds operator confidence. |

**Layout principle:** Prefer **single primary stream** and **compact side panels**. Avoid dense grids and redundant charts. Move advanced metrics to Settings or a dedicated “Operations” view if needed.

### 7.3 SMS and alert delivery options

**Twilio (commercial)**  
- **Trial account:** Can send only to **verified numbers** (each recipient must be verified in Twilio console).  
- **Paid account:** Can send to **any number** globally (subject to pricing and compliance).  
- **Sender:** Must use a **Twilio number** (cannot use a personal SIM as sender).  
- **Enterprise use:** For production, a **paid Twilio account** is required to send to configured mobile numbers without verification per recipient; high reliability, global coverage, good API and webhooks.

**Recommended open-source alternative: Jasmin SMS Gateway**  
- **License:** Apache 2.0 (permissive; aligns with project dependency policy).  
- **Role:** Self-hosted SMS gateway; connects to mobile operators via SMPP or HTTP. The **school or operator** provides the SMSC/SMPP connection (e.g. local carrier or SMS aggregator); Jasmin routes outbound SMS.  
- **Benefits:** No vendor lock-in; send to **any number** once Jasmin is connected to an SMSC; REST API (`POST /secure/send`) for integration; store-and-forward, routing, and Unicode support; Python-based, deployable on same premises as the analytics system.  
- **Integration:** AlertEngine sends SMS via HTTP to Jasmin REST API (e.g. `POST /secure/send` with destination and message); configurable base URL and credentials; same alert payload (timestamp, camera ID, zone, short message; image via link or separate channel).  
- **Note:** Jasmin does not replace the need for an SMSC/carrier link; it replaces Twilio as the **application-facing gateway**. For schools without an SMSC, options are: (1) use a paid Twilio (or similar) account, or (2) use an SMPP provider and connect it to Jasmin.

**Product stance:** Support **configurable mobile numbers** for alerts. Prefer **Jasmin (or similar open-source gateway)** where self-hosted and SMSC connectivity exist; document **Twilio** as an optional commercial alternative for production when a paid account is used.

### 7.4 Shared components

- **Data tables:** Identities, review queue, alerts, logs — with search, filter, sort, pagination.
- **Modals:** Enrol identity, edit identity, review action (Add-new / Add-to-existing / Reject), acknowledge alert, confirm delete.
- **Filters and toggles:** By type, date range, severity, camera, status.
- **Forms:** Enrolment (name, type, face image, optional body images, optional attributes), configuration (thresholds, zones, channels, mobile numbers).

---

## 8. Features & Requirements

Each FR is tagged **Implemented**, **Requires changes**, or **TO BE ADDED**. **Business logic** in bullets under each.

---

### FR-1.1 Enrol new identity  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Enrol a person (student, staff, parent, worker) with a face image (required) and optional body images (front, back, left, right). System generates and stores biometric templates locally.

**Acceptance criteria**
- Face image contains a detectable face; quality validated.
- Identity stored with metadata; optional body images stored per view.
- New identity appears in list; enrolment errors handled clearly.

**Business logic**
- User submits form: name, type, required face image, optional body images, optional gender/age; WhatsApp required for students. System validates face presence and quality; rejects invalid uploads clearly.
- System generates and stores face template; per body image, body template linked to identity. Identity created and shown in list; user sees success.

---

### FR-1.2 View identities  
**Status:** Implemented  
**Priority:** Must  

**Description**  
List all enrolled identities with search, filter by type, and pagination.

**Acceptance criteria**
- All enrolled identities visible; search and filter work correctly; list paginates.

**Business logic**
- Default: all identities (name, type, enrolment date, face/body counts). Search by name; filter by type; paginated results with total and page controls.

---

### FR-1.3 Edit identity  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Update identity attributes and manage face and body images (add, replace, remove).

**Acceptance criteria**
- Attribute and image changes persist; data remains consistent after edit.

**Business logic**
- User opens Edit; updates name, gender, age. Can add/remove face images (system validates, updates templates) or add/replace/remove body images per view. On save, all changes persisted; list and recognition updated.

---

### FR-1.4 Delete identity  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Remove an identity and all associated templates and metadata.

**Acceptance criteria**
- Identity fully removed; no traces in lists, recognition, or storage.

**Business logic**
- User selects Delete; system confirms. On confirm, all templates and metadata for that identity removed; identity gone from lists and recognition.

---

### FR-2.1 Real-time face recognition  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Identify enrolled persons from live video using face matching against stored templates.

**Acceptance criteria**
- Recognition works in real time; match above threshold shows name and confidence; multiple faces supported.

**Business logic**
- Live video analysed frame by frame; faces detected and matched against enrolled identities.
- When match score meets configured threshold, person is labelled with name and confidence on the feed.
- Result cached per tracked person for a short period to avoid redundant lookups.
- When face is partly visible (partial occlusion), system attempts match on visible face region; if above partial-face threshold, identity assigned with confidence; otherwise proceeds to body (FR-2.2) or gait (FR-2.5).
- No match or below-threshold: person can still be matched via partial face (when applicable), body (FR-2.2), gait (FR-2.5), or labelled “Unknown.”

---

### FR-2.2 Body-based recognition (fallback)  
**Status:** Implemented  
**Priority:** Must  

**Description**  
When face is not visible or face match fails, identify person using full-body images and stored body templates.

**Acceptance criteria**
- Works when face fully obscured or missing, or when partial-face match below threshold; uses all configured body views; match above threshold shows identity.

**Business logic**
- If no face detected, or full-face and partial-face match both below threshold, system uses body crop and matches against stored body templates (all views).
- Best match above body threshold → person labelled with name and marked as identified via body.
- Otherwise → person remains “Unknown” and may be tracked (FR-2.3) and/or flagged for review (FR-3.1).

---

### FR-2.3 Person detection and tracking  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Detect persons in video, assign a stable ID per person across frames, and **track unidentified persons across frames**.

**Acceptance criteria**
- Persons detected and tracked with stable IDs; occlusions and re-entry handled; **unidentified persons tracked consistently**.

**Business logic**
- Each detected person gets a persistent track ID across frames.
- Identified persons show name (and source: face or body); **unidentified persons keep same track ID and “Unknown” label for as long as they are in view**.
- Track dropped after person leaves view for configured duration.

**Changes (Demo alignment)**  
- Explicitly support **tracking unidentified persons across frames** (same ID, “Unknown” label throughout).

---

### FR-2.4 Zone-aware recognition  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Apply different recognition strategies per zone (e.g. restroom, entrance, playground).

**Acceptance criteria**
- Zone mapping configurable; strategy applied per camera/zone.

**Business logic**
- Cameras mapped to zones; each zone has a recognition strategy (e.g. prefer body in restrooms, face-first at entrances).
- System selects strategy by camera/zone and runs face and/or body matching accordingly.

---

### FR-2.5 Gait detection (with partial obscure face identity)  
**Status:** TO BE ADDED  
**Priority:** Should  

**Description**  
Identify a person by walking style when face (full or partial) and body match are uncertain or unavailable. Used together with partial-face identity to improve accuracy and reduce false positives when the fallback recognition path is triggered.

**Acceptance criteria**
- Gait used to improve or suggest identity when face/body match missing or low confidence; behaviour configurable (e.g. face > partial face > body > gait).
- Gait enrollment from existing video feeds (person walking in view for ~1–2 s) or optional dedicated "walk in view" capture; no mandatory specific poses beyond walking.
- Partial-face identity: when face is partly visible (e.g. mask, angle), system matches on visible region before invoking body/gait fallback; multiple face/gait templates per identity supported for fusion.

**Business logic (to be added)**
- System derives gait signature from tracked person over multiple frames (same pipeline for enrollment and live).
- When full-face, partial-face, and body match all missing or below threshold, gait matched against enrolled gait data (if any).
- Match above gait threshold can assign or suggest identity; fused with face/body via configurable weights (e.g. weighted vote).
- Partial-face path: crop visible face region → extract embedding (same ArcFace stack) → match against face DB; lower threshold or weighted fusion when used with body/gait to reduce false positives.

---

### FR-3.1 Flag uncertain detections  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Automatically flag low-confidence or ambiguous matches for human review; store crop and metadata.

**Acceptance criteria**
- Flagging non-blocking; review entries created with correct metadata and crops.

**Business logic**
- When face match below confidence threshold or top-two matches very close, system flags for review.
- Face crop saved; review entry created with timestamp, camera, confidence, optional top candidates.
- Entries enqueued asynchronously so live processing is not blocked.

---

### FR-3.2 Review queue display  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Show pending review entries, optionally clustered by similar faces; support filters and pagination.

**Acceptance criteria**
- All pending reviews visible; clustering accurate; filters and pagination work.

**Business logic**
- Review page lists pending entries; each shows crop, time, camera, confidence.
- Similar faces grouped into clusters; user can expand clusters and act on individual or group.
- Filter by review type, camera, date; paginate through large queues.

---

### FR-3.3 Review actions  
**Status:** Implemented  
**Priority:** Must  

**Description**  
Allow Add-new, Add-to-existing, Reject, and bulk actions on review entries.

**Acceptance criteria**
- Actions update identities and remove entries from queue; bulk actions apply to selected set.

**Business logic**
- **Add-new:** Create new identity from flagged face; user provides name, type; system stores template and removes entry from queue.
- **Add-to-existing:** Attach flagged face to chosen existing identity; template added, entry removed.
- **Reject:** Mark as stranger; do not enrol; entry removed.
- **Bulk:** User selects multiple entries or a cluster; applies same action (e.g. all Add-to-existing for one identity) and all removed from queue.

---

### FR-3.4 Face extraction and management  
**Status:** TO BE ADDED (partial today via review queue + enrolment)  
**Priority:** Must  

**Description**  
Pull faces from live feeds, store similar faces, and let users add, view, and remove them.

**Acceptance criteria**
- Faces extracted from feeds; similar faces grouped; users can add to identities, view, remove.

**Business logic (to be added)**
- System continuously extracts candidate faces from video (e.g. unknown or low-confidence).
- Candidates grouped by similarity; user sees “face galleries” per group.
- User can create new identity from a face, add face to existing identity, or discard; can view and remove stored faces.
- Clear workflow: extract → cluster → add / view / remove, with audit trail.

---

### FR-4.1 Rule-based alerts  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Evaluate recognition events against configurable rules (e.g. unknown in restroom, wrong gender, after-hours, **zone violations**) and trigger alerts; use cooldowns to limit duplicates.

**Acceptance criteria**
- Alerts fire per rules; cooldowns prevent spam; **zone-violation rules** supported when zones exist.

**Business logic**
- Each recognition event checked against alert rules (unknown in zone, wrong gender in zone, after-hours, etc.).
- **When digital fencing (FR-5.5) exists:** rules for restricted-zone violations (e.g. unauthorised entry) evaluated and can trigger alerts.
- Rule match → create alert; cooldown per rule/zone/camera prevents repeated alerts for same situation.

**Changes**  
- Add **restricted-zone violation** rules when polygon zones and access rules are available.

---

### FR-4.2 Multi-channel alert delivery  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Deliver alerts via dashboard, messaging, and SMS; **support configurable mobile numbers/devices**; **each alert includes timestamp, camera ID, zone name, and image snapshot**; **readable on a standard smartphone**.

**Acceptance criteria**
- Alerts reach all enabled channels; payload complete; **mobile numbers configurable**; **format suitable for smartphone**.

**Business logic**
- Alert sent to dashboard (live panel and Alerts page), messaging (e.g. configured group), and optionally SMS.
- **Recipients configurable per channel, including mobile numbers for SMS and/or messaging.**
- **Every alert includes timestamp, camera ID, zone name, and snapshot image.**  
- **Message layout and content tuned for smartphone display (readable, concise, actionable).**
- Channel failures (e.g. SMS unavailable) do not block other channels; failures logged.

**Changes**  
- **Configurable mobile numbers/devices;** **mandatory payload (timestamp, camera ID, zone name, snapshot);** **smartphone-friendly formatting.**

---

### FR-4.3 Alert management  
**Status:** Implemented  
**Priority:** Must  

**Description**  
View, filter, acknowledge alerts; maintain alert history.

**Acceptance criteria**
- Alerts displayed correctly; filters work; acknowledgment persists.

**Business logic**
- Alerts page shows list with type, severity, time, camera, zone, snapshot thumbnail, status (pending/acknowledged).
- User can filter by type, severity, status, camera, date range.
- User acknowledges alert → status updated and persisted; optional notes supported if configured.
- History retained per retention policy; searchable and exportable as per enterprise needs.

---

### FR-5.1 Video capture  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Ingest video from CCTV streams, file, webcam, or screen; **support RTSP for testing and development**; **support at least 1080p** where available; auto-reconnect on stream loss.

**Acceptance criteria**
- All supported sources work; **RTSP and 1080p** supported; reconnection on disconnect.

**Business logic**
- User configures one or more video sources (CCTV streams, RTSP URLs, file, webcam, screen).
- System connects and ingests frames; **minimum 1080p resolution** when source provides it.
- **RTSP explicitly supported for testing and development** (e.g. NVR/camera simulators).
- On connection loss, system retries and reconnects automatically; status visible on dashboard.

**Changes (Demo alignment)**  
- **Explicit 1080p support;** **explicit RTSP for testing/dev.**

---

### FR-5.2 Image preprocessing  
**Status:** TO BE ADDED  
**Priority:** Should  

**Description**  
Optional low-light or low-contrast enhancement; **configurable frame sampling** (e.g. process every Nth frame).

**Acceptance criteria**
- Enhancement optional and configurable; frame sampling reduces load while keeping recognition effective.

**Business logic (to be added)**
- Preprocessing step before recognition: optional enhancement for dark or low-contrast frames.
- Configurable frame sampling (e.g. process 1-in-N frames) to balance accuracy and load.
- Settings exposed in configuration; default behaviour preserves current performance.

---

### FR-5.3 Real-time pipeline and overlays  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Process video in real time: detect → track → recognise → evaluate alerts → overlay **bounding boxes, identity labels, and zone boundaries** on the feed.

**Acceptance criteria**
- Pipeline runs in real time; overlays accurate; **zone boundaries** shown when zones defined.

**Business logic**
- Continuous loop: acquire frame → detect persons → track → recognise (face/body) → evaluate alert rules → draw overlays → display.
- Overlays: bounding box per person, identity label (or “Unknown”), confidence where configured.
- **When zones exist:** **draw zone boundaries** on the feed so operators see restricted areas.

**Changes (Demo alignment)**  
- **Add zone boundaries to overlays** when zone configuration is present.

---

### FR-5.4 Camera zone detection  
**Status:** TO BE ADDED  
**Priority:** Must  

**Description**  
Detect camera feed and define boundaries based on configured zones.

**Acceptance criteria**
- Feed analysed; zone boundaries derived from configuration and reflected in overlay and rules.

**Business logic (to be added)**
- User defines zones per camera in Settings using a **visual zone editor** over the camera image or live frame. Admin **draws the zone directly on the frame** (e.g. by clicking to place points or freehand “pencil” drawing); the system samples the path into a polygon and stores the underlying coordinates internally.
- System applies zone config to live feed, derives boundaries, and uses them for overlay (FR-5.3) and restricted-zone monitoring (FR-5.5).
- Boundary definitions are stored and editable via the same visual editor; changes apply without full system restart where possible. **Admins never type numeric coordinates; they work with business-friendly zone names and types.**

---

### FR-5.5 Restricted-zone monitoring (digital fencing)  
**Status:** TO BE ADDED  
**Priority:** Must  

**Description**  
Define polygon-based zones per camera, associate access rules per zone, and trigger events (and alerts) on violations.

**Acceptance criteria**
- Zones and rules configurable; violations detected and trigger events/alerts.

**Business logic (to be added)**
- User creates one or more zones per camera using the **visual zone editor**: draw directly over the camera frame by clicking to place vertices or by freehand drawing (like a pencil). The system converts the stroke/points into a polygon; users only see **zone name** and **zone type** (e.g. restroom, restricted area), not raw coordinates.
- Per zone, user configures access rules (who may enter, when; e.g. “only staff,” “no entry after hours”).
- System detects when a person enters a zone and checks rules against identity and time.
- Violation → event raised and optional alert (FR-4.1) sent; cooldowns applied.

---

### FR-5.6 Offline operation  
**Status:** TO BE ADDED  
**Priority:** Must  

**Description**  
Continue recognition and alerting without internet; **sync logs when connectivity is restored**.

**Acceptance criteria**
- Full operation offline; no data loss; logs and events synced once connected.

**Business logic (to be added)**
- System detects connectivity loss; continues ingest, recognition, alerting, and logging locally.
- Alerts delivered to local dashboard; optional queue for messaging/SMS when unavailable.
- When connectivity restored, queued logs and events synced (e.g. to central logging or cloud); queue drained reliably.

---

### FR-6.1 Dashboard view  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Provide a **minimal, alert-centric** dashboard: recent alerts, camera health, system status. **No continuous live stream grid**. Camera feeds shown only on-demand (test/preview) and in alert snapshots.

**Acceptance criteria**
- Alert-centric widgets; **UI minimal and clear**; **no continuous video grid**.

**Business logic**
- Dashboard is default landing; shows **recent alerts** (with snapshot thumbnails), **camera health** (connected/disconnected status), **system status**, and optional metrics (see §7).
- **No continuous live stream widget or camera grid**; feeds are **not displayed continuously**.
- **Camera preview available on-demand**: In Settings → Cameras, user can click "Test" button to view live feed with overlays for verification/troubleshooting only.
- **Alert snapshots**: When alerts are raised, system captures frame and displays as thumbnail/image in alert list; user can click to view full snapshot.
- User navigates to Identities, Review, Alerts, Logs, Settings as needed.
- **Layout and content kept minimal; avoid clutter; enterprise-ready presentation.**

**Changes (Demo alignment)**  
- **Remove continuous live stream grid from Dashboard; show camera feeds only on-demand (test/preview) and as alert snapshots.**
- **Alert-centric UI: focus on recent alerts with thumbnails, camera health status, and system metrics.**

---

### FR-6.2 System configuration  
**Status:** Implemented · **Requires changes**  
**Priority:** Must  

**Description**  
Configure recognition thresholds, zones, alert rules, channels, and **configurable mobile numbers** for alerts. Changes persist and are validated.

**Acceptance criteria**
- All configured items persist; validation prevents invalid values; **mobile numbers** configurable.

**Business logic**
- Settings page: recognition thresholds, stranger threshold, zone mapping, alert rules, channels (dashboard, messaging, SMS).
- **User can add, edit, remove mobile numbers (and/or device identifiers) for alert delivery.**
- Save → validation runs; invalid config rejected with clear message; valid config persisted and used by pipeline.

**Changes (Demo alignment)**  
- **Support configurable mobile numbers** for alert recipients.

---

### FR-7.1 Camera health monitoring  
**Status:** Implemented  
**Priority:** Should  

**Description**  
Monitor feed and camera status; surface health on dashboard; optional internal alerts for failures.

**Acceptance criteria**
- Status accurate; minimal impact on live processing; visible on dashboard.

**Business logic**
- System monitors each feed (e.g. connected/disconnected, basic quality).
- Health reflected in dashboard widget and Camera health component; significant issues can trigger internal alerts for operators.

---

### FR-7.2 Logs and events  
**Status:** Implemented  
**Priority:** Should  

**Description**  
Record recognition and system events; provide searchable, filterable logs with configurable retention.

**Acceptance criteria**
- Logged correctly; search, filter, paginate; retention configurable.

**Business logic**
- Events include person detected, identity assigned, alert raised, system errors/warnings, etc.
- Logs page: search by time, type, person, camera; filter and paginate; retention policy configurable.
- Export and audit-friendly format supported for enterprise use.

---

## 9. Non-Functional Requirements

| ID | Requirement | Target |
|----|-------------|--------|
| NFR-1.1 | Real-time processing | Low latency; processing rate suitable for 1–2 (demo) or more (production) cameras; no continuous video display required |
| NFR-1.2 | Alert generation | Alert raised **within 1 second** of qualifying event |
| NFR-1.3 | Recognition accuracy | High accuracy for enrolled identities under normal conditions |
| NFR-2.1 | Scalability | Demo: 1–2 feeds, ≤10 identities; production: multiple cameras, thousands of identities |
| NFR-3.1 | Reliability (demo) | **Run continuously ≥2 hours**; **no crashes during live demo** |
| NFR-3.2 | Uptime (production) | High availability; auto-recovery from camera disconnect |
| NFR-3.3 | Data persistence | All identity and configuration data persists across restarts |
| NFR-4.1 | Security | **Biometric templates stored locally and encrypted** |
| NFR-4.2 | Privacy | **No public or third-party data sharing** |
| NFR-4.3 | Access control | Role-based access; only authorised users perform sensitive actions |
| NFR-5.1 | Portability | **Deployable on a single desktop-class machine** |
| NFR-5.2 | Usability | **Alerts readable on a standard smartphone**; UI responsive and clear |

---

## 10. UX / Design Notes

- Admin UI **minimal and functional**. **Avoid complex dashboards; focus on clarity.**
- Visual overlays: **bounding boxes**, **identity labels**, **zone boundaries** (when zones exist) — rendered only for on-demand preview/test and alert snapshots, not for continuous Dashboard display.
- **Alerts readable on a standard smartphone.**
- Enterprise-ready: clear navigation, consistent tables/forms, role-appropriate actions, audit-friendly logs.

---

## 11. Execution & Success

**Release criteria**
- Successful recognition of enrolled individuals in live feed.
- Successful detection of restricted-zone intrusion (when implemented).
- Mobile alert received within defined latency.
- System functions without internet for demo duration (when offline supported).
- No system crashes during live demo.

**Success metrics**
- Average recognition latency.
- Alert delivery time.
- False alert rate during demo.
- Demo completion without manual restarts.
- Qualitative feedback from school administrators.

---

## 12. Note: Recognition Quality & Continuous Improvement

**When training data (enrollment images) is poor**  
The system uses pre-trained models with embedding-based similarity search—no neural network retraining. To improve recognition when enrollment images are low quality:
- **Edit identity (FR-1.3):** Replace poor face/body images with better ones; system regenerates templates.
- **Add more templates:** Add additional face/body images per identity for better coverage (angles, lighting).
- **Human review (FR-3):** Use Add-to-existing to attach good-quality crops from live feeds to existing identities.
- **Quality validation at enrollment:** System validates face presence, blur, size; rejects or warns on poor uploads.

**Features that improve quality over time**

| Feature | Status | How it helps |
|---------|--------|--------------|
| Edit identity (add/replace/remove templates) | Implemented | Refresh templates with better images; add multi-view coverage. |
| Human review → Add-to-existing | Implemented | Capture good faces from live feeds and attach to identities. |
| Face extraction and management | TO BE ADDED | Pull faces from feeds, cluster similar; add to identity or create new. |
| Quality metrics API | Implemented | Monitor body/face quality; identify identities needing re-enrollment. |
| Configurable thresholds | Implemented | Tune match thresholds as template quality improves. |
| Low-light preprocessing | TO BE ADDED | Enhance poor lighting; improve detection on difficult feeds. |
| Gait fallback | TO BE ADDED | Improve identification when face/body match weak. |

---

## 13. Assumptions, Constraints & Dependencies

**Assumptions**
- CCTV cameras provide accessible video streams (e.g. standard protocols).
- Demo environment is controlled; limited enrolled identities for demo.
- Operators have basic training on enrolment, review, and alerts.

**Constraints**
- Demo-grade hardware for demo use; desktop-class or better for production.
- Limited on-site setup time for demos.
- Privacy and consent requirements for biometric data.

**Dependencies**
- Use **permissive open-source licenses only** (e.g. Apache 2.0, BSD, MIT). **No GPL or copyleft dependencies.**
- For SMS alert delivery: **Jasmin SMS Gateway** (Apache 2.0) is the recommended open-source alternative to Twilio when self-hosted; Twilio (paid account) remains an optional commercial option. See §7.3.
- Stable power supply; optional local compute for offline/demo.

---

## 15. Optional Model Choices: Implementation Guidance

This section gives **configuration-to-completion** guidance so a junior developer can implement the two optional model choices without changing the rest of the pipeline. The TAD (§12) contains the technical detail; here the flow is product- and requirement-centric.

### 15.1 Why These Options Exist

| Option | Business / technical reason | What stays the same |
|--------|----------------------------|----------------------|
| **Standalone OC-SORT** | Fewer ID switches; better behaviour under occlusion (e.g. people crossing, partial cover). Observation-centric SORT; no dependency on YOLOX or ReID. | Person detector (OpenVINO or RT-DETR), Body ReID, Face, AlertEngine, API, Dashboard. |
| **RT-DETR person detector** | Better person detection accuracy (e.g. higher AP on benchmarks). NMS-free; runs on CPU via ONNX or OpenVINO. | Tracker (ByteTrack or OC-SORT), Body ReID, Face, AlertEngine, API, Dashboard. |

Both are **configuration-driven**: one config key selects tracker, another selects person detector. Default behaviour remains ByteTrack + OpenVINO person detection.

---

### 15.2 Option A: Standalone OC-SORT (Tracker)

**Goal:** Use OC-SORT instead of ByteTrack for tracking only. Fewer ID switches and better occlusion handling.

**Configuration (where and what)**

1. **File:** `config.py` (or equivalent config module).
2. **Add or ensure these keys exist:**
   - `TRACKER`: string. Allowed values: `"bytetrack"` | `"ocsort"`. Default: `"bytetrack"`.
   - Optional OC-SORT tuning (if exposed): e.g. `OCSORT_MIN_HITS`, `OCSORT_MAX_AGE`, `OCSORT_IOU_THRESHOLD` (see TAD §12.2.8A for exact names and defaults).
3. **Environment (optional):** e.g. `TRACKER=ocsort` to override config file.

**Implementation steps (order of work)**

1. **Install dependency**
   - Run: `pip install ocsort`
   - Confirm: Python ≥3.6; no PyTorch/YOLOX required. License: MIT.

2. **Add adapter in codebase**
   - **Where:** e.g. `core/tracker_ocsort.py` or alongside existing `core/bytetrack_tracker.py`.
   - **What:** A thin wrapper that:
     - **Input:** Accepts the same interface as the current tracker: list of detections (each with bbox, score, and optionally class_id), plus `frame_id`. Bbox format must match what the pipeline uses (typically `[x1, y1, x2, y2]` or equivalent).
     - **Conversion in:** Convert list of dicts (or your detection structure) to the numpy format expected by `OCSort.update()` (see TAD §12.2.8A: often `(N, 5)` or `(N, 6)` array: bbox coordinates + score [+ class_id]).
     - **Call:** `tracker.update(dets)` (and pass frame_id if the library supports it).
     - **Conversion out:** Convert returned tracks (e.g. `online_targets`) back to the same list-of-dicts format the pipeline expects: each item with `bbox`, `score`, `track_id`, and any other keys the rest of the pipeline uses.
   - **Contract:** The pipeline must still receive: `[{'bbox': [...], 'score': float, 'track_id': int, ...}, ...]`. IdentityManager and downstream must not change.

3. **Wire configuration into pipeline**
   - **Where:** Where the tracker is instantiated (e.g. in `core/detection.py` or the module that runs the detection→tracking step).
   - **Logic:** If `TRACKER == "ocsort"`, instantiate the OC-SORT adapter (and create the internal `OCSort` object with args from config); else instantiate ByteTrack. Rest of pipeline calls the same `update(detections, frame_id)` (or equivalent) on the chosen tracker.

4. **Ensure “Unknown” tracks persist**
   - PRD requires tracking unidentified persons across frames (same track_id, label “Unknown”). This is a pipeline/IdentityManager responsibility: persist `track_id` for unknowns; only drop when the person leaves view or after expiry. The OC-SORT adapter must only return stable `track_id`s; it does not assign identity. Verify that after integration, unknowns still get a stable track_id and are not dropped solely because they are unidentified.

5. **Testing**
   - Run pipeline with `TRACKER=bytetrack` (baseline); then with `TRACKER=ocsort`.
   - Check: (a) No crash; (b) track_id present on every detection; (c) same person keeps same track_id across frames when possible; (d) alerts and dashboard still work.
   - Optional: capture a short clip with occlusions (e.g. two people crossing); compare ID switches ByteTrack vs OC-SORT.

**Deliverables**

- Config keys documented in config module and in TAD Appendix A.
- Adapter module implemented and unit-tested (input/output format).
- Pipeline uses config to choose tracker; both ByteTrack and OC-SORT work.
- Short test report or checklist confirming behaviour above.

---

### 15.3 Option B: RT-DETR Person Detector

**Goal:** Use RT-DETR for person detection only. Better accuracy; same tracker and Body ReID.

**Configuration (where and what)**

1. **File:** `config.py` (or equivalent).
2. **Add or ensure:**
   - `PERSON_DETECTOR`: string. Allowed values: `"openvino"` | `"rtdetr"`. Default: `"openvino"`.
   - RT-DETR–specific (when `PERSON_DETECTOR=rtdetr`): e.g. `RTDETR_MODEL_PATH` (path to ONNX or OpenVINO IR), `RTDETR_CONFIDENCE_THRESHOLD`, `RTDETR_DEVICE` (e.g. `"CPU"`). See TAD §12.2.8B for exact names.

3. **Environment (optional):** e.g. `PERSON_DETECTOR=rtdetr`, `RTDETR_MODEL_PATH=/path/to/rtdetr_r50.onnx`.

**Implementation steps (order of work)**

1. **Obtain RT-DETR model**
   - **Option ONNX:** Export RT-DETR (e.g. R50) to ONNX (PyTorch → ONNX) or download a pre-exported person-detection ONNX if available. Place under `models/` or path given by `RTDETR_MODEL_PATH`.
   - **Option OpenVINO:** Convert ONNX to OpenVINO IR (e.g. `mo --input_model rtdetr.onnx ...`) and set `RTDETR_MODEL_PATH` to the IR (.xml/.bin). Reduces dependency to OpenVINO only if desired.

2. **Add detector module**
   - **Where:** e.g. `core/person_detector_rtdetr.py` (or `core/detection.py` with a dedicated RT-DETR branch).
   - **What:** Load model (ONNX Runtime or OpenVINO); input = image/frame; output = list of person boxes + scores (and optionally class_id). Output format must match what the rest of the pipeline expects (same as current OpenVINO person detector): e.g. list of dicts with `bbox`, `score`, and optionally `class_id`. Bbox format: e.g. `[x1, y1, x2, y2]` in pixel coordinates.

3. **Wire configuration into pipeline**
   - **Where:** DetectionEngine or equivalent (e.g. `core/detection.py`).
   - **Logic:** If `PERSON_DETECTOR == "rtdetr"`, use the RT-DETR detector to get person boxes; else use existing OpenVINO person detector. Downstream (tracker, Body ReID, face) unchanged: they still receive the same detection structure.

4. **Preprocessing**
   - RT-DETR expects a specific input size/normalisation. In the new module, resize/normalise the frame (or crop) as required by the model; then convert model output coordinates back to original frame coordinates if needed. Document input size and scale in TAD.

5. **Testing**
   - Run with `PERSON_DETECTOR=openvino` (baseline); then `PERSON_DETECTOR=rtdetr`.
   - Check: (a) No crash; (b) person boxes and scores returned; (c) tracker and IdentityManager receive correct format; (d) alerts and dashboard unchanged.
   - Optional: compare accuracy (e.g. missed detections, false positives) on a few test clips.

**Deliverables**

- Config keys and paths documented in config module and TAD Appendix A.
- RT-DETR detector module (ONNX or OpenVINO); output format matches existing detector.
- Pipeline selects detector from config; both OpenVINO and RT-DETR work.
- Short test report or checklist.

---

### 15.4 Combining Both Options

- Set `TRACKER=ocsort` and `PERSON_DETECTOR=rtdetr` to use both. No other change: detector → tracker → recognition → alerts flow stays the same.
- Test both combinations (ByteTrack + OpenVINO, ByteTrack + RT-DETR, OC-SORT + OpenVINO, OC-SORT + RT-DETR) to ensure no regressions.

---

### 15.5 Reference to TAD

- **Full technical detail:** TAD §12.2.8A (Standalone OC-SORT), §12.2.8B (RT-DETR via ONNX/OpenVINO): file names, function signatures, detection format, config keys, and dependency list.
- **Config reference:** TAD Appendix A (config.py and environment variables).

---

## 14. Conclusion

The School CCTV Analytics System v4.0 is an **enterprise-ready**, real-time video analytics product for school security. It covers identity management, face and body recognition, zone-aware logic, human-in-the-loop review, and multi-channel alerting. The **dashboard and UI** are minimal and clear, with defined **widgets and components** for monitoring, configuration, and operations. The PRD distinguishes **implemented** behaviour, **required changes** (per PRD School Demo), and **TO BE ADDED** capabilities (digital fencing, camera zone detection, face extraction and management, **gait detection with partial obscure face identity**, offline operation, 1080p, preprocessing). **Optional model choices** (see §15) allow configuration-driven use of **Standalone OC-SORT** (fewer ID switches, better occlusion) and **RT-DETR** (better person detection accuracy) without changing the rest of the pipeline; implementation guidance from configuration to completion is in §15 and TAD §12. The product is designed for single-site deployment, **desktop-class** machines, **encrypted** local storage, **no third-party data sharing**, and **smartphone-friendly** alerts.

---

*Generated by the PM Agent: `Rules\.bmad-core\agents\pm.md`*

# PRD / TAD Gap, Update, and Alternative Solution Map

**Purpose:** For every **RED** item, show what must be updated and the verified alternative solution. **GREEN** items need no PRD/TAD change.  
**Sources:** `PRD_School_CCTV.md` v1.0, `TAD_School_CCTV.md` v4.0 draft, `ML_Agent_Analysis_School_CCTV.md`  
**Last updated:** 2026-05-20  

---

## Legend

| Colour | Meaning |
|--------|---------|
| <span style="color:#c0392b">**RED**</span> | Gap, conflict, Requires changes, TO BE ADDED, or missing - apply the required update and alternative below. |
| <span style="color:#27ae60">**GREEN**</span> | PRD and TAD already correct - no PRD/TAD update; implement or measure only if not built yet. |

---

## CPU-first model suitability check (DOC CHECK complete)

**Main rule:** deployment is CPU-only / desktop-class, so the default model must be the lowest-cost fast model that satisfies the task. Heavier models stay RED unless they are behind config flags and pass measured gates on the target machine. Runtime FPS/RAM is still **UNKNOWN** until code, clips, and logs are available.

| Component | CPU label | Reason | Decision |
|-----------|-----------|--------|----------|
| Person detector: OpenVINO 0202 | GREEN | Lowest-cost CPU baseline; already aligned with OpenVINO CPU deployment. | Keep as B0 default. |
| Person detector: RT-DETR | RED unless gated | Heavier detector; not the best low/fast CPU default. | Use only if 0202 miss rate fails and FPS/RAM pass. |
| Tracker: ByteTrack | GREEN | Fast lightweight tracker and safest CPU baseline. | Keep as B0 default. |
| Tracker: standalone OC-SORT | GREEN as gated swap | Still CPU-suitable, but should not replace ByteTrack without ID-switch evidence. | Use if occlusion/ID-switch gate fails. |
| Tracker: Deep OC-SORT | RED | Heavier and conflicts with PRD standalone OC-SORT guidance. | Do not use as default unless PM explicitly overrides. |
| Face: SCRFD + ArcFace | GREEN if license approved | Existing pretrained embedding path; no retraining; acceptable CPU path at demo scale. | Keep current face model stack. |
| Face alternatives: InspireFace / EdgeFace | GREEN fallback only | Potential lighter/legal fallback, but needs clip validation before migration. | Evaluate only if InsightFace is blocked. |
| Body ReID: 0277 | GREEN | Better target than 0287 while still OpenVINO CPU-friendly. | Make 0277 the body default. |
| Body ReID: 0287 | RED as target | Legacy fallback; not the best model choice now that 0277 is available. | Keep rollback only. |
| 0277 INT8 | GREEN after metrics | Fast/low RAM option, but accuracy drop must be measured. | Enable only if FP32 misses FPS/RAM target. |
| Gait: MediaPipe Pose + PCA | GREEN gated MVP | Lightest gait option; suitable before dedicated gait networks. | Use first if gait is in scope. |
| GaitGraph / OpenGait | RED for default | Heavy for 8 GB CPU demo path. | Consider only after MVP fails and 16 GB hardware has headroom. |
| FAISS IndexFlatIP | GREEN | Exact, simple, fast enough for demo/early production gallery sizes. | Keep until profiling proves search latency. |
| IVF/PQ FAISS | RED for now | Approximate index adds complexity and recall risk before scale proof. | Defer until profiling requires it. |
| LLM / RAG / rules as primary ID | RED | Wrong model class for biometric video identity. | Do not use for primary ID. |
| Neural fine-tuning / retraining | RED for v1 | Violates no-retraining path and lacks labeled data/GPU budget. | Use gallery quality + calibration instead. |
## Table A - RED items: issue, required update, and alternative solution

| # | <span style="color:#c0392b">RED - Issue (PRD/TAD today)</span> | <span style="color:#c0392b">Required update</span> | <span style="color:#2980b9">Alternative / verified solution</span> | Rollback / gate |
|---|--------------------------------|--------------------------------|-------------------------------------|-----------------|
| 1 | Unknown persons lose stable `track_id`; labelled inconsistently (PRD **Requires changes** FR-2.3). | **Code:** IdentityManager + pipeline â€” never drop Unknown solely because unidentified; persist `track_id` until leave-view timeout. **TAD:** Confirm behaviour in Â§5.1 flow note. | **M2:** Same tracker output contract; optional **standalone OC-SORT** later (row 10) if ID switches high. | Feature flag; revert tracking logic only. |
| 2 | Alerts missing full payload / mobile config (FR-4.2 **Requires changes**). | **Code:** AlertEngine + WebSocket/SMS â€” always send `timestamp`, `camera_id`, `zone`, `snapshot_url`; configurable `ALERT_MOBILE_NUMBERS`. **PRD:** Already specifies â€” no text change. | **Jasmin** (self-hosted, Apache 2.0) primary SMS; **Twilio** optional paid; channel failures non-blocking; SMS â‰¤160 chars. | Disable SMS channel in config. |
| 3 | Biometric templates not encrypted (NFR-4.1 gap). | **Code:** Encrypt `data/faces_db/`, `data/body_reid_db/`, metadata JSON at rest; keys on-prem. **TAD Â§9:** Document algorithm + key rotation. | AES (or org standard) + RBAC on admin APIs; no cloud biometric export. | N/A â€” security requirement. |
| 4 | No digital fencing / zones (FR-5.4, FR-5.5 **TO BE ADDED**). | **PRD:** Keep TO BE ADDED until shipped. **TAD:** Implement Â§12.2.1 ZoneEngine + `PUT /api/config/zones`. **Code:** Shapely polygons, visual editor, access rules. | **ZoneEngine:** bbox centroid â†’ `point_in_polygon`; violation â†’ AlertEngine; overlays on preview/snapshots only; cooldown per (zone, track). | Disable zone rules in config. |
| 5 | Dashboard vs minimal alert-centric UI mismatch (FR-6.1 **Requires changes**). | **Code/UI:** Remove continuous live grid; show alerts + health + on-demand camera Test. **TAD Â§4.3.3:** Align widget table with PRD Â§7 (remove â€œlive stream primaryâ€ wording). | Dashboard = recent alerts (thumbnails), camera health, system status; feeds only in Settings Test + alert snapshots. | Revert UI layout flag if needed. |
| 6 | Partial-face path not implemented (FR-2.5 / TAD Â§12.2.2a **TO BE ADDED**). | **TAD:** Add Â§12.2.2a implementation status when done. **Code:** `PARTIAL_FACE_ENABLED`, `PARTIAL_FACE_THRESHOLD`, `PARTIAL_FACE_WEIGHT` in `config.py`. | **Alternative to body-only on masks:** visible-region **SCRFD â†’ ArcFace â†’ same FAISS**; tier: face â†’ **partial** â†’ body â†’ gait. Enable **after** baseline clip metrics (CAL phase). | `PARTIAL_FACE_ENABLED=false`. |
| 7 | Gait not implemented (FR-2.5 **Should**, TAD Â§12.2.3 **TO BE ADDED**). | **PRD:** Confirm demo Must vs post-demo (PM). **Code:** `core/gait_module.py`, `data/gait_db/`, config flags. | **Alternative 1 (MVP):** **MediaPipe Pose** + PCA descriptor + cosine/FAISS. **Alternative 2 (only if MVP fails + 16 GB):** **GaitGraph** / OpenGait (license check). Default **`ENABLE_GAIT=false`**. | `ENABLE_GAIT=false`; delete gait index. |
| 8 | Face extraction & galleries missing (FR-3.4 **TO BE ADDED**). | **Code:** `core/face_extractor.py`, `data/extracted_faces/`, APIs per TAD Â§12.2.4. **TAD:** Mark FR-3.4 implemented when live. | Unknown/low-conf crops â†’ async queue â†’ **AgglomerativeClustering** on embeddings â†’ `/api/extracted-faces/*`; cooldown per `track_id`. | Disable extractor in config. |
| 9 | Offline + log sync missing (FR-5.6 **TO BE ADDED**). | **Code:** connectivity detector, outbound queue, sync on reconnect. **PRD:** No change until feature ships. | Local dashboard alerts always on; SMS/Telegram queued; drain queue when online. | Run online-only mode. |
| 10 | Preprocessing / frame sampling not formalised (FR-5.2 **TO BE ADDED**). | **Code:** `FRAME_SAMPLE_INTERVAL`, optional low-light preprocess before detect. **TAD:** Document defaults in Appendix A. | **Alternative to heavier models:** process every Nth frame + FPS throttle **before** enabling RT-DETR. Measure FPS on target hardware. | `FRAME_SAMPLE_INTERVAL=1`. |
| 11 | **Doc conflict:** PRD Â§15 `TRACKER=ocsort` (standalone) vs TAD `TRACKER=deep_ocsort` (Deep OC-SORT). | **Update TAD Â§1.3, Â§12.2.8, Appendix A** to match chosen enum **OR** **update PRD Â§15** if Deep OC-SORT is canonical. **PM:** pick one tracker for v4.0. | **Recommended alternative (PRD-aligned):** **`pip install ocsort`** adapter â€” `core/tracker_ocsort.py`, config `TRACKER=bytetrack|ocsort`. **Optional second alternative:** Deep OC-SORT only if PM rejects standalone and accepts extra CPU/RAM. | `TRACKER=bytetrack` env rollback. |
| 12 | TAD Â§12.2.8A/B missing (PRD Â§15 has OC-SORT + RT-DETR steps). | **Update TAD:** Add **Â§12.2.8A** (OC-SORT adapter I/O, config keys) and **Â§12.2.8B** (RT-DETR paths, preprocess size) **OR** single line: â€œSee PRD Â§15 for implementation.â€ | Copy PRD Â§15.2â€“15.3 into TAD appendices so engineers have one technical source. | N/A â€” documentation. |
| 13 | Body ReID still on **0287** (legacy) while TAD targets **0277**. | **Code:** Set `BODY_REID_MODEL=0277`, `BODY_REID_MODEL_XML` to 0277 IR path. **TAD:** Confirm default in Appendix A. | **Alternative model:** OpenVINO **person-reidentification-retail-0277** (256-d, drop-in). **Optional:** 0277 **INT8** if RAM tight after metrics. | Revert XML path to **0287**. |
| 14 | RT-DETR or OC-SORT enabled without metrics (process risk). | **Process:** Add Phase 0 metric sheet; no PRD change required. **Code:** config-gated swaps only. | **Alternative detector:** **RT-DETR-R50** via ONNX/OpenVINO (`PERSON_DETECTOR=rtdetr`) **only if** miss rate fails gate **and** FPS â‰¥15. **Alternative tracker:** standalone **OC-SORT** **only if** ID switch rate fails gate. | `PERSON_DETECTOR=openvino`, `TRACKER=bytetrack`. |
| 15 | Missing codebase, clips, logs, checklists (ML Â§7). | **Project:** Deliver `core/`, `config.py`, `main.py`; MV-1â€“MV-6 eval pack; PRD Â§15 test results file. | **M0** repo inventory; **5â€“10 test clips** + track labels; health API FPS/alert latency; sign-off checklist. | N/A â€” unblock implementation. |
| 16 | InsightFace / buffalo_l license not approved. | **Org:** Legal sign-off. **TAD Appendix:** Record approved model pack name + license. **If rejected:** PRD addendum for face vendor. | **Keep** InsightFace if approved. **Alternatives only if license fails:** InspireFace or EdgeFace (re-evaluate quality on school clips). | Revert to prior approved face pack. |
| 17 | No numeric ID / false-alert SLAs in PRD (qualitative only). | **Optional PRD update:** Add NFR numbers (e.g. max false ID rate on eval set) if business requires. **Otherwise:** external Phase 0 metric sheet only. | Stakeholder sheet: track accuracy, false ID, false Unknown, ID switch rate, alert p95 â€” used for CAL/HPO, not invented here. | Use qualitative sign-off only. |
| 18 | No eval clips / labels â€” cannot tune thresholds responsibly (Stage 2 Red). | **Data:** MV-1 enroll gallery, MV-2 clips, MV-3 track labels, MV-4 identity holdout, MV-5 frozen FAISS version. | **Alternative to training:** threshold grid on calibration clips; **gallery + FAISS** updates via enroll/review only (PRD Â§12). | Do not run threshold HPO until Amber. |

---

## Table B - Model choices: CPU RED/GREEN labels with reason

| Component | Current / candidate | CPU label | Reason | Recommended alternative / action | Update type |
|-----------|---------------------|-----------|--------|----------------------------------|-------------|
| Person detector | OpenVINO 0202 | GREEN | Best low/fast CPU baseline for demo and desktop-class deployment. | Keep default; measure miss rate before any swap. | No PRD/TAD change; implementation/measurement only. |
| Person detector | RT-DETR | RED unless gated | More accurate candidate but heavier; not CPU-first default. | Add only behind `PERSON_DETECTOR=rtdetr`; use if 0202 fails miss-rate gate and FPS/RAM pass. | Config-gated optional model. |
| Tracker | ByteTrack | GREEN | Lightweight and fast; suitable CPU baseline. | Keep default tracker until ID-switch evidence exists. | No PRD/TAD change; measure ID switches. |
| Tracker | Standalone OC-SORT | GREEN as gated swap | CPU-suitable alternative for occlusion/ID-switch problems. | Prefer `TRACKER=ocsort` if tracker upgrade is needed. | TAD update for adapter contract. |
| Tracker | Deep OC-SORT | RED | Heavier than standalone OC-SORT and conflicts with PRD guidance. | Do not make default; use only if PM explicitly chooses it. | Resolve PRD/TAD conflict. |
| Body ReID | 0287 | RED as target | Legacy model; not the best available CPU ReID target. | Move to OpenVINO person-reidentification-retail-0277; keep 0287 rollback. | Model path/config update. |
| Body ReID | 0277 | GREEN | Stronger OpenVINO CPU ReID option and still low-cost. | Make default body model; optional INT8 after metrics. | Config/model default update. |
| Face | SCRFD + ArcFace | GREEN if license approved | Existing pretrained CPU-capable embedding path; no neural retraining. | Keep; validate license and school-clip quality. | Legal + measurement gate. |
| Face fallback | InspireFace / EdgeFace | GREEN fallback only | Possible lighter/legal alternatives, but not proven better yet. | Evaluate only if InsightFace fails license or metrics. | Conditional model migration. |
| Partial face | SCRFD/ArcFace visible-region path | GREEN gated extension | Reuses current face embedding stack without a new heavy model. | Add after baseline metrics as face -> partial-face -> body -> gait. | New config path. |
| Gait | MediaPipe Pose + PCA | GREEN gated MVP | Lightest CPU gait path. | Use before GaitGraph if gait is required. | New optional module. |
| Gait | GaitGraph / OpenGait | RED for default | Too heavy/risky for 8 GB CPU-first demo path. | Only consider if MVP fails and 16 GB hardware has FPS headroom. | Deferred gated model. |
| Retrieval | FAISS IndexFlatIP | GREEN | Simple exact search; fast at demo/early production gallery scale. | Keep; profile before IVF/PQ. | No change. |
| Retrieval | FAISS IVF/PQ | RED for now | Adds approximation/recall risk before scale bottleneck is proven. | Defer until profiling shows IndexFlatIP latency. | Future optimization only. |
| Primary ID method | LLM/RAG/rules/tree | RED | Wrong model class for biometric video identity. | Use embedding retrieval + thresholds + review. | Do not implement as primary ID. |
| Training | Neural fine-tune/retrain | RED for v1 | No labeled dataset/GPU budget and PRD says no NN retraining. | Use gallery refresh, multi-template enrollment, and threshold calibration. | Process guardrail. |

**CPU suitability verdict:** B0 should be **OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP**. Optional CPU-safe upgrades are **standalone OC-SORT**, **0277 INT8**, **partial-face reuse of ArcFace**, and **MediaPipe/PCA gait MVP** only after measured gates.
## Table C - GREEN items: no PRD/TAD update needed

| # | <span style="color:#27ae60">GREEN - PRD/TAD already correct</span> | What to do (implementation only) |
|---|--------------------------------------|----------------------------------|
| G1 | CPU-only, on-prem, single-site, no NN retraining (PRD Â§12) | Enforce in build; no fine-tune pipeline v1 |
| G2 | Face: SCRFD + ArcFace 512-d + FAISS multi-template | **KEEP_CURRENT** â€” no model swap |
| G3 | Default person detector **0202**; optional RT-DETR in PRD Â§15 + TAD | Ship 0202; enable RT-DETR only per Table A row 14 |
| G4 | Review queue + template refresh (FR-3, PRD Â§12) | Keep async review; Add-to-existing for gallery growth |
| G5 | NFR: alert â‰¤1 s, demo â‰¥2 h, 1â€“2 cams, â‰¤10 demo IDs | Measure via health API + soak test |
| G6 | FPS target â‰¥15 (TAD Â§10.2) | Expose metric; tune sampling/INT8 if below |
| G7 | Rule-based alerts + cooldowns (FR-4.1) | Add zone rules when Table A row 4 done |
| G8 | Jasmin preferred SMS; Twilio optional (PRD Â§7.3) | Configure gateway per deploy |
| G9 | Permissive licenses only â€” no GPL (PRD Â§13) | Dependency audit in CI |
| G10 | Phased roadmap M0â†’M1â†’M2â†’M3â†’M4â†’M5 (aligns PRD Â§15 + ML plan) | Execute with gates; optional copy into TAD release section |

---

## RED/GREEN quick lookup: CPU model-only, one line per item

| # | CPU label | Pure model item | Reason / action |
|---|-----------|-----------------|-----------------|
| M1 | GREEN | OpenVINO 0202 detector | Best low/fast CPU baseline; keep unless miss-rate gate fails. |
| M2 | RED unless gated | RT-DETR detector | Heavier; use only if 0202 misses visible persons and FPS/RAM pass. |
| M3 | GREEN | ByteTrack tracker | Fastest safe CPU baseline; keep until ID-switch evidence exists. |
| M4 | GREEN gated | Standalone OC-SORT | CPU-suitable swap for occlusion/ID switches; prefer over Deep OC-SORT. |
| M5 | RED | Deep OC-SORT default | Heavier and PRD/TAD conflict risk; not CPU-first default. |
| M6 | GREEN | InsightFace SCRFD + ArcFace | Keep if license approved; existing embedding path, no retrain. |
| M7 | GREEN fallback | InspireFace / EdgeFace | Evaluate only if InsightFace license or metrics fail. |
| M8 | RED as target | OpenVINO ReID 0287 | Legacy; keep only as rollback. |
| M9 | GREEN | OpenVINO ReID 0277 | Best current body ReID target for CPU path. |
| M10 | GREEN after metrics | 0277 INT8 | Use if FP32 misses FPS/RAM and accuracy drop is acceptable. |
| M11 | GREEN gated | Partial-face ArcFace path | Reuses current face stack; add after baseline metrics. |
| M12 | GREEN gated | MediaPipe Pose + PCA gait | Lightest gait MVP; keep disabled until scoped and measured. |
| M13 | RED default | GaitGraph / OpenGait | Too heavy for 8 GB CPU-first path unless MVP fails and 16 GB has headroom. |
| M14 | GREEN | FAISS IndexFlatIP | Keep for demo/early production; exact and simple. |
| M15 | RED for now | FAISS IVF/PQ | Defer until profiling proves IndexFlatIP latency. |
| M16 | RED | LLM/RAG/rules as primary ID | Wrong model class; use biometric embeddings and thresholds. |
| M17 | RED for v1 | Neural fine-tuning/retraining | No dataset/GPU and PRD says no NN retraining. |
| M18 | GREEN required | Threshold calibration | Not retraining; run only after frozen gallery + labeled clips. |
## How to read this document

1. **RED (Table A)** - The issue column explains what is wrong or missing. **Required update** explains what must change in code, TAD, PRD, or process. **Alternative** gives the verified replacement or addition from ML evaluation.  
2. **GREEN (Table C)** - PRD/TAD text is already right; only build or test.  
3. **Table B** - Use this when checking whether a model choice is wrong; it shows the current option, CPU label, reason, and recommended action.

---

*Update this file when PRD/TAD versions change or PM resolves tracker / gait demo scope.*



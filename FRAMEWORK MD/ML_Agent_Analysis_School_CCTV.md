# ML Engineering Agent — School CCTV Analysis Record

**Product:** School Video Analytics (Enterprise)  
**Sources:** `PRD_School_CCTV.md`, `TAD_School_CCTV.md`  
**Analysis mode:** DOCS only (no codebase, no runtime logs in workspace at time of analysis)  
**Workflow version:** Master Prompt (Steps 1→5 + OUTPUT format)  
**Last updated:** 2026-05-20  
**Status:** Steps 1–3 and Step 5 CHECK complete · Step 4 ACT blocked until code/logs

---

## How to use this document

| Action | Where |
|--------|--------|
| Follow the agent workflow step-by-step | §2 Step prompts & procedures |
| See what was concluded per step | §3 Step completion log |
| Verify each step before proceeding | §4 Verification checklists |
| Apply corrections / updates | §5 Correction & update log |
| Final deliverable summary | §6 OUTPUT (canonical) |
| Track blockers | §7 Missing artifacts & gates |

**Rules (always):**
1. Docs only = analyze only (no code/training).
2. Current best = HPO/fine-tune/quantize — don’t swap without Step 2 verdict.
3. Better model found = migrate before tuning old one.
4. Unclear PRD = 3–5 questions then stop.
5. Default = CPU / limited RAM unless PRD says GPU.

**Fact labels:** `VERIFIED` | `LIKELY` | `UNKNOWN`

---

## 1. Document map (PRD/TAD → steps)

| PRD/TAD area | Primary step | Key refs |
|--------------|--------------|----------|
| Vision, FRs, NFRs, scope | Step 1 | PRD §1–9, §11 |
| Optional models §15 | Step 2 | PRD §15; TAD §12.2.8 |
| Requires changes / TO BE ADDED | Step 1, 3 (A2) | PRD tags; TAD §12 |
| Pipeline §5, models §3 | Step 1, 2 | TAD §3, §5 |
| Performance §10 | Step 1, 2, 5 | TAD §10.2 |
| Conflicts (tracker, gait) | Step 1, 2, 3 | PRD §15 vs TAD §12.2.8, §12.2.3 |

---

## 2. Step prompts & procedures

### STEP 1 — UNDERSTAND

**Prompt (copy for re-runs):**
> Extract: problem, task type, inputs→outputs, success metrics, latency/RAM limits, current model + pipeline, PRD vs TAD conflicts, what's missing. No fixes yet.

**Procedure:**
1. Read PRD + TAD end-to-end (or delta since last read).
2. Fill §3.1 template below; label every claim.
3. Do **not** propose fixes.
4. Mark completion in §4.1.

**§3.1 — Step 1 findings (fill on update)**

| Field | Conclusion | Label |
|-------|------------|-------|
| **Problem** | On-prem real-time school CCTV: detect, track (incl. Unknown), identify (face→partial→body→gait), zone alerts &lt;1s, local encrypted biometrics | VERIFIED |
| **Task type** | Streaming detection + tracking + embedding retrieval (FAISS); no NN retraining | VERIFIED |
| **Inputs→outputs** | RTSP/1080p frames, enrollment images → track labels, alerts, review crops, API/dashboard | VERIFIED |
| **Success metrics** | Alert ≤1s; demo ≥2h no crash; ≥15 FPS (TAD); high ID accuracy (qualitative) | VERIFIED targets; UNKNOWN measured |
| **Latency/RAM** | CPU-only; 8GB min / 16GB rec; 1–2 demo cameras | VERIFIED |
| **Current pipeline** | 0202 + ByteTrack + SCRFD/ArcFace + 0287/0277 + FAISS + rules | VERIFIED docs; UNKNOWN repo |
| **PRD vs TAD conflicts** | Tracker: `ocsort` vs `deep_ocsort`; gait: GaitGraph vs MediaPipe proxy; missing §12.2.8A/B | VERIFIED |
| **Missing** | Zones, gait, partial-face, encryption, offline, code, logs, clips | VERIFIED |

---

### STEP 2 — FIND BEST MODEL

**Prompt:**
> Search same-task best models, lighter options. Compare current vs top 3 on effectiveness + efficiency. Verdict: KEEP_CURRENT | SWITCH_MODEL | USE_SIMPLER | NEED_MORE_INFO. No tuning until verdict.

**Procedure:**
1. Per stage: detection, tracking, face, body ReID, gait, retrieval.
2. Consider lighter paths (INT8, frame skip, rules-only where valid).
3. Compare **Current | Alt 1 | Alt 2** on fit + speed/cost + migration.
4. One master verdict + stage sub-verdicts.
5. Mark §4.2; no threshold tuning.

**§3.2 — Step 2 verdict log**

| Stage | Verdict | Notes |
|-------|---------|-------|
| Face + FAISS | KEEP_CURRENT | InsightFace + FAISS |
| Body ReID | SWITCH_MODEL | → 0277 (drop-in) |
| Person detect | SWITCH_MODEL (gated) | RT-DETR if misses proven; else 0202/INT8 |
| Tracking | SWITCH_MODEL (gated) | Standalone OC-SORT (PRD); not Deep OC-SORT v1 |
| Gait | NEED_MORE_INFO | MediaPipe proxy before GaitGraph |
| Primary ID via rules/RAG/trees | USE_SIMPLER rejected | Wrong task for primary ID |

**Master verdict:** `SWITCH_MODEL` (phased)

---

### STEP 3 — ROUTE

**Prompt routing table:**

| Condition | Route |
|-----------|--------|
| Existing model + logs | **A1 Fix** (failure → root cause → fix, data first) |
| Existing model + docs only | **A2 Audit** |
| No model | **B Design** |
| SWITCH_MODEL (Step 2) | **Migrate** |
| USE_SIMPLER (Step 2) | **Simplify** |

**This project:** `A2` → `Migrate` (partial Simplify for zones/alerts/gait MVP)

**A2 audit answers (docs-only):**

| Question | Answer |
|----------|--------|
| Problem solved? | **Partially** — core ID yes; zones, Unknown track, encryption, gait no |
| Capabilities? | See §6 + PRD Implemented / Requires / TO BE ADDED |
| Pipeline fit? | **Yes** design; tracker enum conflict **no** |
| Efficient enough? | Baseline **LIKELY**; full SOTA **RISKY** on 8GB — UNKNOWN |
| Risks? | §6 Risks & Missing |
| Missing artifacts? | §7 |

**Migrate phases (do not reorder without reason):**

| Phase | Action | Gate | Rollback |
|-------|--------|------|----------|
| M0 | CODE inventory | Repo available | — |
| M1 | 0287 → 0277 | M0 confirms 0287 | Revert model path |
| M2 | Unknown `track_id` persistence | Logic review | Feature flag |
| M3 | ByteTrack → standalone OC-SORT | ID switches on clips | `TRACKER=bytetrack` |
| M4 | RT-DETR (optional) | High miss rate + FPS OK | `PERSON_DETECTOR=openvino` |
| M5 | Partial-face → gait proxy → GaitGraph | FR-2.5 scope | `ENABLE_GAIT=false` |

**Stop before Step 4** unless user provides code/logs.

---

### STEP 4 — ACT (not executed — gate)

**Prompt:** Implementation, patches, training — only after route + CHECK.

**Allowed when:**
- [ ] User provides codebase path
- [ ] OR user provides logs + failure description
- [ ] Step 5 CHECK passed for current plan

**Sub-routes:**
- **A1:** symptom → logs → root cause → fix plan
- **Migrate:** M0→M5 per §3.3 gates
- **Simplify:** Shapely zones, alert schema, MediaPipe gait MVP

---

### STEP 5 — CHECK

**Prompt:**
> Step 2 done? Simpler options? No fake metrics? Missing listed? Risks + rollback?

**§4.5 — CHECK results (2026-05-20)**

| Check | Pass? |
|-------|-------|
| Step 2 complete | Yes |
| Simpler options considered | Yes |
| No fake metrics | Yes |
| Missing info listed | Yes |
| Risks + rollback | Yes |

**Overall:** PASS for planning; ACT not validated until runtime.

---

## 3. Step completion log

| Step | Date | Mode | Completed by | Notes |
|------|------|------|--------------|-------|
| 1 UNDERSTAND | 2026-05-20 | DOCS | Agent session | Full PRD/TAD read |
| 2 FIND BEST MODEL | 2026-05-20 | DOCS | Agent session | SWITCH_MODEL phased |
| 3 ROUTE | 2026-05-20 | DOCS | Agent session | A2 + Migrate |
| 4 ACT | — | — | — | **Blocked** |
| 5 CHECK | 2026-05-20 | DOCS | Agent session | PASS |

---

## 4. Verification checklists

### 4.1 Step 1 verification

- [x] Problem stated in one sentence
- [x] Task type ≠ training pipeline
- [x] I/O diagram or bullet chain
- [x] NFRs copied from PRD/TAD (not invented)
- [x] CPU/RAM limits explicit
- [x] PRD vs TAD conflicts listed
- [x] No fixes in Step 1 output
- [ ] Re-verified after PRD/TAD edit: ___ (date)

### 4.2 Step 2 verification

- [x] ≥2 alternatives per critical stage
- [x] Lighter options documented
- [x] Master verdict exactly one of four enums
- [x] No tuning recommendations pre-verdict
- [x] License filter (no GPL) applied
- [ ] Re-verified after PRD/TAD edit: ___ (date)

### 4.3 Step 3 verification

- [x] Route matches decision table (A2 + Migrate)
- [x] A2 questions answered
- [x] Migrate phases have gates + rollback
- [x] Step 4 not started without code/logs
- [ ] Tracker doc conflict resolved: ___ (date)

### 4.4 Step 4 verification (when run)

- [ ] M0 repo matches TAD paths
- [ ] M1 0277 smoke test on enroll + live
- [ ] M2 Unknown stable track_id on test clip
- [ ] M3 OC-SORT A/B vs ByteTrack documented
- [ ] No threshold sweep before Phase 0 metrics
- [ ] PRD §15 test checklist attached

### 4.5 Step 5 verification

- [x] All five CHECK bullets addressed
- [ ] Re-run CHECK after any plan change

---

## 5. Correction & update log

Use this table when PRD/TAD changes or analysis corrections are made.

| Date | Step | Change | Reason | Verified by |
|------|------|--------|--------|-------------|
| 2026-05-20 | ALL | Initial analysis from PRD v1.0 + TAD v4.0 draft | User START prompt | Agent |
| | | | | |
| | | | | |

**Open doc decisions (must resolve before Migrate M3):**

1. **Tracker canonical enum:** `ocsort` (PRD §15) — recommended; `deep_ocsort` = optional M3b only.
2. **Gait v1:** MediaPipe proxy first unless demo mandates GaitGraph.
3. **Add TAD §12.2.8A/B** or point engineers to PRD §15 only.

**PRD clarification questions (if still unclear — Rule 4):**

1. Is **standalone OC-SORT** (`pip install ocsort`) mandatory, or is Deep OC-SORT acceptable for v4.0?
2. Is **gait** required for the **demo** or only post-demo (Should vs Must)?
3. Commercial deployment: is **InsightFace buffalo_l** approved for license terms?
4. Demo hardware: **CPU model + RAM** (8 vs 16 GB)?
5. Success criterion for detector swap: **miss rate** target or qualitative only?

---

## 6. OUTPUT (canonical — update when steps change)

### 6.1 Summary

The School CCTV Analytics System is a **CPU-only, on-prem** pipeline: detect persons → track with stable IDs → identify via **ArcFace (512-d) and body ReID (256-d)** in **FAISS**, then zone/alert rules and async review—**no retraining**. Docs show a working **face/body core** but gaps on **Unknown tracking**, **alert payload**, **encryption**, **digital fencing**, **partial-face**, and **gait**. Recommended path: **phased SWITCH_MODEL** (0277, OC-SORT, conditional RT-DETR); **keep** InsightFace + FAISS; **no tuning** without Phase 0 metrics.

### 6.2 Verdict

**SWITCH_MODEL** (phased)

### 6.3 Model Check

| Stage | Current | Alt 1 | Alt 2 | Fit | Speed/Cost |
|-------|---------|-------|-------|-----|------------|
| Person detection | OpenVINO 0202 | RT-DETR-R50 | 0202 INT8 | Alt1 +recall LIKELY | Current fastest LIKELY |
| Tracking | ByteTrack | Standalone OC-SORT | Deep OC-SORT | Alt1 PRD-aligned | Current fastest |
| Face ID | SCRFD + ArcFace | InspireFace | EdgeFace | Current best fit | Low migration cost |
| Body ReID | 0287 legacy | 0277 | 0277 INT8 | Alt1 best fit VERIFIED | Alt1 low cost |
| Gait | None | MediaPipe+PCA | GaitGraph | Alt1 MVP | Alt1 light / Alt2 heavy |
| Retrieval | FAISS | k-NN demo only | — | Current best | Low |

### 6.4 Route

**A2** → **Migrate** (partial **Simplify** for zones/rules/gait MVP)

### 6.5 Plan

1. Resolve tracker enum + missing TAD §12.2.8A/B.
2. Phase 0: hardware, clips, commercial license, gait demo Y/N.
3. M0: CODE inventory vs TAD.
4. M1: 0277 ReID.
5. M2: Unknown track_id persistence.
6. M3: OC-SORT vs ByteTrack A/B.
7. M4: RT-DETR if gated.
8. Parallel: alerts, encryption, zones (non-model).
9. M5: partial-face → gait if in scope.
10. RUNTIME metrics → then tuning (Step 4).

### 6.6 Risks & Missing

**Risks:** tracker doc conflict; RT-DETR/GaitGraph on 8GB; ID switches; false Unknown; no encryption; InsightFace license UNKNOWN.

**Rollback:** `openvino`, `bytetrack`, 0287 path, `ENABLE_GAIT=false`.

**Missing:** source code, logs, clips, hardware spec, §12.2.8A/B, measured FPS/latency.

---

## 7. Missing artifacts & gates

| Artifact | Blocks | Owner | Status |
|----------|--------|-------|--------|
| `core/`, `config.py`, `main.py` | M0, Step 4 | Dev | MISSING |
| Runtime logs / FPS / alert latency | A1, tuning | Ops | MISSING |
| Test clips (occlusion, low light) | M3, M4 | User | MISSING |
| Tracker decision record | M3 | PM/Arch | OPEN |
| TAD §12.2.8A/B | Adapter implementation | Arch | MISSING |
| Phase 0 metric sheet | M4, tuning | QA | MISSING |
| PRD §15 test checklist results | Sign-off | QA | MISSING |

**Gate to Step 4:** Any row above marked MISSING for your chosen phase → stay in DOCS/plan or gather artifact.

---

## 8. Re-run START prompt (for updates)

```
Analyze my PRD/TAD below. Run Steps 1→2→3. Stop before Step 4 unless I provide code/logs.
Use OUTPUT format. Update ML_Agent_Analysis_School_CCTV.md §3–§6 and §5 correction log.
```

**After PRD/TAD edit:** Re-run Steps 1–3 → update §5 → re-run §4 checklists → update §6.

**After code/logs provided:** Step 4 ACT → fill §4.4 → re-run Step 5 CHECK.

---

## 9. Common workflow — New Model Development + PRD/TAD Gap Map (copy-paste prompt)

Use this block for **any** new ML use case with PRD/TAD (or raw problem statement). Run **all stages in order**; do not skip to architecture before Stages 1–2.

### 9.1 Scenario trigger & routing

```
Scenario trigger: New product idea, new ML use case, undefined model architecture, raw problem statement, no existing trained model, or request to design a model pipeline from zero.

Routing rule: Run Stages 1→2→3→4→5 in order, then produce PRD_TAD_Gap_Solution_Map.md (or update it).
- Do not choose architecture before objective, target, data availability, and constraints are clarified.
- Do not assume labels, dataset size, hardware, latency limits, or business metric definitions.
- Prefer baseline-first roadmap unless evidence justifies complexity.
- Never force ML when rules, search, or simpler automation solve the problem better.
- Do not invent targets, metrics, or datasets not stated in PRD/TAD.
- Stop implementation (code/training) unless I provide codebase or runtime logs.
```

### 9.2 Master prompt (full run — paste once)

```
You are an ML engineering agent. Inputs: [attach PRD, TAD, and/or raw problem statement].

Execute the Common New Model Development Chain below. Label facts VERIFIED | LIKELY | UNKNOWN.

Deliverables (update or create files in workspace):
1. ML_Agent_Analysis_<Project>.md — §3 step logs + §6 OUTPUT + §5 corrections
2. PRD_TAD_Gap_Solution_Map.md — RED/GREEN gap table with Required Update + Alternative Solution

---

STAGE 1 — Problem Statement Intake & Requirement Framing
Role: Product-ML Requirements Architect
Extract: user goal, decision target, prediction outputs, I/O, workflow, success metrics (only from docs), constraints, deployment context.
Classify task type (classification, retrieval, CV, hybrid workflow, etc.).
Clarify target: label source, horizon, granularity, online/offline, latency, failure cost.
Feasibility gates: labels exist?, historical data?, measurable?, validatable?, ML needed?
Output: Problem Definition, Task Category, Target and Inputs, Success Metrics, Constraints, Unknowns, Feasibility Risks, Required Follow-Up Questions (blockers only).
Rules: Never invent target variable or numeric metric if PRD does not define it.

---

STAGE 2 — Data Strategy & Feasibility Audit
Role: Data Strategy & Feasibility Auditor
Map: data sources, schema, label strategy, train/val/test OR gallery/calibration/test split, leakage controls, privacy limits, gaps.
If PRD says no NN training: audit gallery + eval clips + telemetry, not supervised training corpus.
Quality risks: missing values, imbalance, drift, annotation noise, cold-start, proxy-label gaming.
Output: Data Requirement Map, Candidate Schema, Label Strategy, Split Strategy, Quality Risks, Leakage Controls, Data Readiness Score (0–16).
If insufficient data: minimum viable collection path before modeling.

---

STAGE 3 — Architecture & Modeling Strategy
Role: Model Architecture & Baseline Strategy Designer
Select simplest defensible baseline first; advanced options only with causal fit to problem, modality, scale, constraints.
Output: Baseline Model, Candidate Architecture (gated upgrades), Justification, Required Features, Loss and Metrics, Expected Failure Modes, Model Selection Criteria.
Rules: No larger model without data scale + objective justification; respect CPU/GPU and latency from PRD/TAD.

---

STAGE 4 — Training, Optimization & Implementation Blueprint
Role: Training & Implementation Blueprint Engineer
If no NN retrain: plan = gallery indexing, threshold calibration, component A/B, experiment manifests — not fake training loops.
Define: preprocessing, feature pipeline, validation cadence, HPO (small search space), tracking, reproducibility, milestones, resource budget.
Output: Implementation Roadmap, Training Configuration, HPO Strategy, Experiment Tracking Plan, Resource Budget, Engineering Milestones.
Rules: No brute-force HPO; every optimization states benefit and risk.

---

STAGE 5 — Validation, Deployment & Production Readiness
Role: Validation & Production Readiness (fold into Stage 4 milestone table if short)
Tiers: contract tests → clip eval → soak test → demo script → security.
Rollback flags and sign-off gates.

---

GAP MAP (mandatory final step — common for all projects)
Create or update PRD_TAD_Gap_Solution_Map.md with three tables:

Table A — RED rows only:
| # | RED — Issue (PRD/TAD gap/conflict/TO BE ADDED) | Required update (code/TAD/PRD/process) | Alternative / verified solution | Rollback / gate |

Table B — Model choices:
| Component | Current/default | Problem if wrong | Verified alternative | Update type |

Table C — GREEN rows:
| # | GREEN — PRD/TAD already aligned | Implementation/measurement only |

Colour rules:
- RED = gap or conflict → must show Required update AND Alternative solution (never solution-only).
- GREEN = PRD and TAD agree → no PRD/TAD text change; note if code still pending.

Do not mark GREEN if PRD and TAD conflict on the same item (mark RED until harmonised).

---

FINAL SUMMARY for user:
Objective, task type, baseline, gated candidates, top risks, data readiness tier, blocker questions (max 6), path to implementation.
```

### 9.3 Short prompts (run one stage only)

**Stage 1 only:**
```
Run Scenario Stage 1 only (Problem Intake & Requirement Framing) on attached PRD/TAD.
Output all Stage 1 sections. No architecture. Ask blocker questions only.
```

**Stage 2 only:**
```
Run Scenario Stage 2 only (Data Strategy & Feasibility Audit) using Stage 1 context.
Output Data Readiness Score. Separate CONFIRMED vs ASSUMPTION vs OPEN.
```

**Stage 3 only:**
```
Run Scenario Stage 3 only (Architecture & Baseline Strategy) using Stages 1–2.
Baseline-first. Output Model Selection Criteria with gates.
```

**Stage 4 only:**
```
Run Scenario Stage 4 only (Training, Optimization & Implementation Blueprint) using Stages 1–3.
Map “training” honestly if PRD forbids NN retrain.
```

**Gap map only:**
```
Build PRD_TAD_Gap_Solution_Map.md from PRD, TAD, and prior ML analysis.
Every RED row: Required update + Alternative solution + rollback.
Every GREEN row: no PRD/TAD update needed.
Include Table A (RED), Table B (models), Table C (GREEN).
```

### 9.4 Outputs checklist (common)

| File | When updated |
|------|----------------|
| `ML_Agent_Analysis_<Project>.md` | After Stages 1–5 |
| `PRD_TAD_Gap_Solution_Map.md` | After Gap Map step (§9.2) |
| §5 correction log | After any PRD/TAD revision |

### 9.5 Re-run rules

| Event | Action |
|-------|--------|
| PRD/TAD edited | Re-run Stages 1–3 + Gap Map; update §5 |
| Code/logs provided | Stage 4 ACT in §2; fill §4.4 |
| PM resolves blocker (tracker, gait, license) | Update Gap Map row + §5 |

---

*End of ML Agent Analysis Record*

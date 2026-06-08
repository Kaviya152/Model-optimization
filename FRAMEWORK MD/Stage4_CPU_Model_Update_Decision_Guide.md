# Stage 4 CPU Model Update Decision Guide

**Project:** School CCTV Analytics System  
**Purpose:** Define how Stage 4 checks whether the current model stack is CPU-feasible, lightweight, fast, and ready for validation, optimization, or model update decisions.

---

## 1. How This Prompt Works

This prompt is used during Stage 4: Training, Optimization, Evaluation, and Model Update Decision.

The main goal is to decide whether the current model stack should be kept, optimized, A/B tested, quantized, or replaced. The decision must be based on CPU feasibility first.

The default rule is:

> Use the lowest-cost CPU-friendly model that satisfies the requirement. Do not move to heavier models unless the current model fails measured validation gates.

The prompt does not directly approve training or model replacement. It first checks evidence such as CPU hardware, FPS, RAM usage, latency, labeled clips, and validation results. If that evidence is missing, the result must be marked as `UNKNOWN` or `NEED_DATA_BEFORE_DECISION`.

---

## 2. Scope

This workflow applies only to pure model decisions:

- Person detection
- Tracking
- Face detection and face embeddings
- Body ReID
- Partial-face recognition path
- Gait recognition
- FAISS retrieval/indexing
- Threshold calibration
- Quantization / INT8
- Training, validation, testing, and optimization decisions

This workflow does not cover dashboard, UI, SMS, alerts, encryption, zones, or offline sync unless they directly affect model FPS, RAM, latency, or evaluation.

---

## 3. CPU-First Baseline

The expected CPU-first baseline for this project is:

```text
OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP
```

This baseline is treated as the default implementation target because it is lightweight, CPU-oriented, and avoids unnecessary neural network retraining.

---

## 4. Label Rules

| Label | Meaning |
|---|---|
| GREEN | CPU-feasible default model or required lightweight optimization. |
| GREEN-GATED | CPU-feasible only after measured validation or test gate passes. |
| RED | Too heavy, wrong model class, conflicted, lacks data, not CPU-first, or blocked for v1. |

---

## 5. Decision Flow

1. Check whether the model stack is CPU-feasible.
2. Mark every model or method as `GREEN`, `GREEN-GATED`, or `RED`.
3. List only the models that need a user decision.
4. Define validation and test requirements for each RED or GREEN-GATED item.
5. Define lightweight optimization and HPO steps.
6. Decide whether training is allowed or blocked.
7. Ask the user whether to validate, test, optimize, quantize, A/B test, or avoid each flagged model.
8. Give one final recommendation.

---

## 6. Required Output Format

The result must use these sections:

1. `CPU_FEASIBILITY_VERDICT`
2. `MODEL_RED_GREEN_TABLE`
3. `MODEL_UPDATE_CANDIDATES`
4. `VALIDATION_TEST_PLAN`
5. `OPTIMIZATION_HPO_PLAN`
6. `TRAINING_DECISION_GATE`
7. `USER_DECISION_QUEUE`
8. `FINAL_RECOMMENDATION`

---

## 7. Example Result

### 7.1 CPU_FEASIBILITY_VERDICT

Overall: **UNKNOWN runtime / PASS document-level CPU plan**

Reason: The documents define a correct CPU-first baseline, but runtime feasibility is not proven because code/config, FPS logs, RAM logs, latency logs, labeled clips, and test reports are not available.

Current implementation checked: **unknown**

Missing evidence:

- Actual CPU model and RAM
- Current model config from code
- Runtime FPS
- Peak RAM usage
- Per-frame latency
- 2-hour soak result
- Labeled test clips
- Validation/test report

---

### 7.2 MODEL_RED_GREEN_TABLE

| Component | Current model | CPU label | Reason | Keep / Replace / Gate | Recommended action |
|---|---|---|---|---|---|
| Person detector | OpenVINO 0202 | GREEN | Lightweight CPU baseline | Keep | Default detector |
| Person detector | RT-DETR | RED unless gated | Heavier than 0202 | Gate | A/B test only if 0202 misses visible people |
| Tracker | ByteTrack | GREEN | Fast CPU tracker | Keep | Default tracker |
| Tracker | Standalone OC-SORT | GREEN-GATED | CPU-suitable but not default | Gate | Test only if ByteTrack ID switches fail |
| Tracker | Deep OC-SORT | RED | Heavier and PRD/TAD conflict | Replace/avoid | Prefer standalone OC-SORT |
| Face | SCRFD + ArcFace | GREEN if license approved | Existing embedding path, no retrain | Keep | Validate license and clip quality |
| Body ReID | 0287 | RED as target | Legacy fallback | Replace | Move to 0277 |
| Body ReID | 0277 | GREEN | Better OpenVINO CPU model | Keep | Default body ReID |
| Partial face | SCRFD/ArcFace visible path | GREEN-GATED | Reuses current face stack | Gate | Add after baseline metrics |
| Gait | MediaPipe Pose + PCA | GREEN-GATED | Lightest gait MVP | Gate | Use before GaitGraph |
| Gait | GaitGraph/OpenGait | RED default | Too heavy for CPU-first path | Avoid | Only after MVP fails + 16GB headroom |
| Retrieval | FAISS IndexFlatIP | GREEN | Simple exact search | Keep | Default retrieval |
| Retrieval | FAISS IVF/PQ | RED for now | Adds recall/complexity risk | Defer | Use only if profiling proves latency |
| Calibration | Threshold grid | GREEN required | Optimization, not retraining | Keep | Run after labeled clips |
| Quantization | 0277 INT8 / OpenVINO INT8 | GREEN-GATED | Faster/lower RAM, possible accuracy drop | Gate | Test after FP32 baseline |
| Training | Neural fine-tune/retrain | RED for v1 | PRD says no NN retraining; no dataset | Avoid | Use gallery + thresholds first |

---

### 7.3 MODEL_UPDATE_CANDIDATES

| Candidate ID | Component | Current model | Issue | Proposed action | Why user approval is needed |
|---|---|---|---|---|---|
| M1 | Person detector | RT-DETR | Heavy CPU candidate | A/B test against 0202 only if 0202 fails | Could reduce FPS/RAM headroom |
| M2 | Tracker | Standalone OC-SORT | Optional gated tracker | A/B test only if ByteTrack ID switches fail | Changes tracking behavior |
| M3 | Tracker | Deep OC-SORT | Heavy/conflicted tracker | Avoid or explicitly reject | PRD/TAD conflict and CPU risk |
| M4 | Body ReID | 0287 -> 0277 | Current/legacy mismatch | Move target to 0277 | Model path/config change |
| M5 | Quantization | 0277 INT8 | Accuracy may drop | Test only after FP32 baseline | Requires regression approval |
| M6 | Partial face | ArcFace visible-region path | New gated path | Validate after baseline | Adds modality logic |
| M7 | Gait | MediaPipe Pose + PCA | Optional MVP | Validate only if gait required | Adds new model path |
| M8 | Gait | GaitGraph/OpenGait | Heavy option | Avoid unless MVP fails | CPU/RAM risk |
| M9 | Retrieval | FAISS IVF/PQ | Premature optimization | Defer | Recall risk |
| M10 | Training | Fine-tune/retrain | Blocked for v1 | Do not train | Needs data, hardware, PRD approval |

---

### 7.4 VALIDATION_TEST_PLAN

| Test | Input needed | Metric | Pass gate | Blocks release? |
|---|---|---|---|---|
| CPU FPS | 1-2 demo camera clips | FPS | >=15 FPS per TAD | Yes |
| RAM | Same clips | Peak RAM | Fits 8GB/16GB target without OOM | Yes |
| Soak | 2-hour run | Crash count | No crash for 2 hours | Yes |
| Per-frame latency | Runtime logs | ms/frame | Stakeholder gate needed | Yes |
| Missed detection | Labeled visible persons | Miss rate | Gate before RT-DETR | Yes |
| False ID | Labeled identity tracks | Wrong-name count/rate | Stakeholder gate needed | Yes |
| False Unknown | Known enrolled people | Unknown count/rate | Stakeholder gate needed | Yes |
| ID switch | Occlusion/crossing clips | Switch count | Gate before OC-SORT | Yes |
| Retrieval latency | Gallery size test | FAISS lookup time | Profiling gate needed | No for demo |
| INT8 regression | FP32 vs INT8 clips | Accuracy/FPS delta | No unacceptable accuracy drop | Yes if INT8 used |

---

### 7.5 OPTIMIZATION_HPO_PLAN

| Parameter | Values | Purpose | Risk | Stop condition |
|---|---|---|---|---|
| `STRICT_MATCH_THRESHOLD` | 0.65, 0.70, 0.75 | Face match calibration | False ID / false Unknown tradeoff | No gain or false ID rises |
| `BODY_REID_THRESHOLD` | 0.55, 0.60, 0.65 | Body match calibration | Body false match | No gain on calibration |
| `REVIEW_MIN_SCORE_GAP` | 0.06, 0.08, 0.10 | Ambiguity routing | Too many/few review items | Review quality stabilizes |
| `IDENTITY_LOCK_FRAMES` | 30, 60, 90 | Reduce identity flicker | Stale identity lock | ID stability stops improving |
| `FRAME_SAMPLE_INTERVAL` | 1, 2, 3 | CPU/FPS control | Missed fast events | FPS passes or accuracy drops |

Maximum search: **27 core combinations**, followed by one-at-a-time sensitivity checks. Do not use brute-force tuning.

---

### 7.6 TRAINING_DECISION_GATE

| Component | Training needed? | Allowed? | Reason | Required before training |
|---|---|---|---|---|
| Person detector | No | Blocked for v1 | Use 0202/RT-DETR A/B first | Labeled boxes, PRD approval, hardware |
| Tracker | No | N/A | Tracker A/B, not training | Labeled ID-switch clips |
| Face | No | Blocked for v1 | Use gallery quality + thresholds | Legal approval, labeled face data if ever training |
| Body ReID | No | Blocked for v1 | Use 0277 + thresholds | ReID labels if ever training |
| Partial face | No | N/A | Reuse ArcFace path | Partial-face clips |
| Gait | No for MVP | Blocked for deep training | Use MediaPipe/PCA first | Gait labels, hardware, approval |
| Retrieval | No | N/A | FAISS index update only | Gallery/versioning |
| Calibration | Yes | Allowed | Threshold optimization, not NN training | Frozen gallery + labeled clips |
| Quantization | Yes | Allowed after FP32 | INT8 validation, not retraining | FP32 baseline and regression clips |
| Full retrain | Yes only if failure proven | Blocked now | No data/hardware/approval | Train/val/test, GPU budget, PRD change |

---

### 7.7 USER_DECISION_QUEUE

| Candidate ID | Question for user | Recommended answer |
|---|---|---|
| M1 | RT-DETR is RED unless gated. Do you want to A/B test it only if OpenVINO 0202 misses visible people? | `NEED_DATA_FIRST` |
| M2 | Standalone OC-SORT is GREEN-GATED. Do you want to test it only if ByteTrack has ID switches? | `TEST_CURRENT` first |
| M3 | Deep OC-SORT is RED for CPU-first default. Do you want to reject it as default? | `DO_NOT_UPDATE` |
| M4 | Body ReID 0287 is RED as target. Do you want to update target model to 0277? | `OPTIMIZE_CURRENT` / update config |
| M5 | 0277 INT8 is GREEN-GATED. Do you want to test INT8 only after FP32 baseline? | `VALIDATE_ONLY` after baseline |
| M6 | Partial-face path is GREEN-GATED. Do you want to validate after baseline metrics? | `NEED_DATA_FIRST` |
| M7 | MediaPipe Pose + PCA gait is GREEN-GATED. Do you want it only if gait is required? | `NEED_DATA_FIRST` |
| M8 | GaitGraph/OpenGait is RED default. Do you want to defer it? | `DO_NOT_UPDATE` |
| M9 | FAISS IVF/PQ is RED for now. Do you want to defer until profiling shows latency? | `DO_NOT_UPDATE` |
| M10 | Neural retraining is RED for v1. Do you want to block retraining until baseline fails and train/val/test data exists? | `DO_NOT_UPDATE` |

---

### 7.8 FINAL_RECOMMENDATION

**NEED_DATA_BEFORE_DECISION**

Use this CPU-first baseline for the School CCTV Analytics System:

```text
OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP
```

Do not train neural networks now. First collect hardware details, current config, labeled clips, FPS/RAM logs, latency logs, and a 2-hour soak result. Then decide whether to keep, optimize, A/B test, quantize, or update each flagged model.

---

## 8. Final Decision Values

The final recommendation must be one of:

- `KEEP_CPU_BASELINE`
- `OPTIMIZE_CURRENT`
- `SWITCH_TO_LIGHTER_MODEL`
- `A_B_TEST_GATED_MODEL`
- `NEED_DATA_BEFORE_DECISION`
- `TRAINING_REQUIRED_BUT_BLOCKED`

---

## 9. Practical Use

Use this guide when a model choice needs to be reviewed before implementation. The output should clearly show:

- which models are safe to keep,
- which models need validation,
- which models should be avoided,
- which tests are required,
- which optimizations are allowed,
- and whether the user must approve a model update before work continues.

---

## 10. Final Highlight Summary Table

Use this table as the final compact view of the selected model path and the required validation, optimization, HPO, and training action.

<table>
  <thead>
    <tr>
      <th>Component</th>
      <th>Currently chosen model / method</th>
      <th>Training action</th>
      <th>Testing action</th>
      <th>HPO / optimization action</th>
      <th>Decision gate</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color:#d9ead3;">
      <td>Person detector</td>
      <td>OpenVINO 0202</td>
      <td>No training</td>
      <td>Test FPS, missed detections, latency</td>
      <td>Tune detection threshold only if needed</td>
      <td>Keep unless visible-person miss rate fails</td>
    </tr>
    <tr style="background-color:#fff2cc;">
      <td>Person detector alternative</td>
      <td>RT-DETR</td>
      <td>No training for v1</td>
      <td>A/B test against 0202 only after failure</td>
      <td>Optimize only if FPS/RAM pass</td>
      <td>Use only if 0202 fails detection gate</td>
    </tr>
    <tr style="background-color:#d9ead3;">
      <td>Tracker</td>
      <td>ByteTrack</td>
      <td>No training</td>
      <td>Test ID switches on crossing/occlusion clips</td>
      <td>Tune track age/lock settings if exposed</td>
      <td>Keep unless ID-switch gate fails</td>
    </tr>
    <tr style="background-color:#fff2cc;">
      <td>Tracker alternative</td>
      <td>Standalone OC-SORT</td>
      <td>No training</td>
      <td>A/B test against ByteTrack</td>
      <td>Tune OC-SORT config lightly</td>
      <td>Use only if ByteTrack ID switches fail</td>
    </tr>
    <tr style="background-color:#f4cccc;">
      <td>Tracker rejected default</td>
      <td>Deep OC-SORT</td>
      <td>No training</td>
      <td>Do not test as default unless requested</td>
      <td>None</td>
      <td>Avoid due to CPU risk and PRD/TAD conflict</td>
    </tr>
    <tr style="background-color:#d9ead3;">
      <td>Face recognition</td>
      <td>SCRFD + ArcFace</td>
      <td>No neural training</td>
      <td>Test false ID, false Unknown, face quality</td>
      <td>Calibrate face threshold and score gap</td>
      <td>Keep if license and clip quality pass</td>
    </tr>
    <tr style="background-color:#d9ead3;">
      <td>Body ReID</td>
      <td>OpenVINO 0277</td>
      <td>No neural training</td>
      <td>Test body fallback accuracy and FPS</td>
      <td>Calibrate body threshold</td>
      <td>Default body model</td>
    </tr>
    <tr style="background-color:#f4cccc;">
      <td>Body ReID rollback</td>
      <td>OpenVINO 0287</td>
      <td>No training</td>
      <td>Use only if 0277 breaks</td>
      <td>None</td>
      <td>Rollback only</td>
    </tr>
    <tr style="background-color:#fff2cc;">
      <td>Partial face</td>
      <td>SCRFD/ArcFace visible-region path</td>
      <td>No neural training</td>
      <td>Validate on partial/occluded face clips</td>
      <td>Tune partial-face threshold after baseline</td>
      <td>Enable only after baseline metrics</td>
    </tr>
    <tr style="background-color:#fff2cc;">
      <td>Gait MVP</td>
      <td>MediaPipe Pose + PCA</td>
      <td>No deep training</td>
      <td>Test gait windows and false matches</td>
      <td>Tune gait threshold/window size</td>
      <td>Use only if gait is required</td>
    </tr>
    <tr style="background-color:#f4cccc;">
      <td>Gait advanced</td>
      <td>GaitGraph / OpenGait</td>
      <td>Blocked for v1</td>
      <td>Test only after MVP failure</td>
      <td>None until CPU headroom proven</td>
      <td>Avoid unless 16GB hardware and MVP fails</td>
    </tr>
    <tr style="background-color:#d9ead3;">
      <td>Retrieval</td>
      <td>FAISS IndexFlatIP</td>
      <td>No training</td>
      <td>Test lookup latency with target gallery size</td>
      <td>Clean gallery, normalize embeddings</td>
      <td>Keep until profiling fails</td>
    </tr>
    <tr style="background-color:#f4cccc;">
      <td>Retrieval alternative</td>
      <td>FAISS IVF/PQ</td>
      <td>No training</td>
      <td>Test only if IndexFlatIP latency fails</td>
      <td>Tune IVF/PQ only after profiling</td>
      <td>Defer for demo/early production</td>
    </tr>
    <tr style="background-color:#d9ead3;">
      <td>Calibration</td>
      <td>Threshold grid</td>
      <td>Allowed; not neural training</td>
      <td>Use calibration/test split</td>
      <td>Max 27 core combos, then sensitivity</td>
      <td>Run only after frozen gallery and labels</td>
    </tr>
    <tr style="background-color:#fff2cc;">
      <td>Quantization</td>
      <td>0277 INT8 / OpenVINO INT8</td>
      <td>Quantization validation only</td>
      <td>Compare FP32 vs INT8 accuracy/FPS</td>
      <td>Use if FPS/RAM fail</td>
      <td>Enable only if accuracy drop is acceptable</td>
    </tr>
    <tr style="background-color:#f4cccc;">
      <td>Full retraining</td>
      <td>Fine-tune / retrain models</td>
      <td>Blocked now</td>
      <td>Not applicable</td>
      <td>Not applicable</td>
      <td>Allowed only after baseline failure, data, hardware, and PRD approval</td>
    </tr>
  </tbody>
</table>

**Highlight key:** green background = chosen or allowed default, yellow background = gated validation only, red background = avoid or blocked.

**Chosen default path:** `OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP`

**Allowed Stage 4 work now:** validation plan, test plan, threshold calibration plan, gallery refresh plan, and bounded HPO plan.

**Blocked Stage 4 work now:** neural fine-tuning, full retraining, heavy model migration, and ungated RT-DETR / GaitGraph / Deep OC-SORT adoption.

# Stage 4 â€” Training, Optimization, Evaluation & Implementation Blueprint

**Project:** School CCTV Analytics v4.0  
**Role:** AI Training, Optimization, Evaluation & Deployment Architect  
**Mode:** Evidence-based Â· PRD/TAD + ML analysis Â· **No codebase / no runtime logs in workspace**  
**Sources:** `PRD_School_CCTV.md`, `TAD_School_CCTV.md`, `ML_Agent_Analysis_School_CCTV.md`  
**Last updated:** 2026-05-20  

**Label key:** `VERIFIED` = explicit in PRD/TAD Â· `ASSUMPTION` = engineering best practice Â· `ESTIMATE` = order-of-magnitude Â· `SPECULATIVE` = direction only, not measured on product data  

---

## 1. Executive Decision Summary

| Decision | Verdict | Evidence |
|----------|---------|----------|
| **Existing pretrained models sufficient?** | **YES for v1** | PRD FR-2.1/2.2 Implemented; TAD frozen OpenVINO + InsightFace + FAISS (`VERIFIED`) |
| **Fine-tuning required?** | **NO for v1** | PRD Â§12: no neural network retraining; improvement via templates + thresholds (`VERIFIED`) |
| **Retrieval augmentation sufficient?** | **YES (primary ID mechanism)** | ArcFace/0277 embeddings + FAISS nearest-neighbor (`VERIFIED`) |
| **Lightweight adaptation enough?** | **YES** | Threshold tuning, multi-template enroll, review Add-to-existing; optional INT8 / component swap (`VERIFIED` path) |
| **Full retraining necessary?** | **NO** unless new PRD + labeled dataset + GPU budget | `INSUFFICIENT EVIDENCE` that retrain beats gallery refresh on school domain |
| **Prompting / LLM RAG for primary ID?** | **NO** | Wrong task; open-set biometric match from video (`VERIFIED` product type) |
| **LoRA / adapters on face/ReID?** | **Not recommended v1** | No labels at scale; compute vs gain unfavorable vs 0277 swap + gallery (`ASSUMPTION`) |

**Primary path:** Pretrained **B0** stack â†’ **gallery indexing** â†’ **threshold calibration** on labeled clips â†’ **gated** OC-SORT / RT-DETR / partial-face / gait MVP.  
**Blocked without code:** All numeric validation, HPO sign-off, FPS/alert latency proof (`VERIFIED` gap ML Â§7).

---

## 2. Model Comparison Matrix

*Parameter counts: public model cards where cited in TAD; exact deploy variants `ESTIMATE` if not pinned in repo.*

| Model | Type | Parameters (indicative) | Strengths | Weaknesses | â€œHallucinationâ€ risk* | Training need | Fine-tune feasibility | Inference cost (CPU) | Recommended usage |
|-------|------|-------------------------|-----------|------------|------------------------|---------------|----------------------|------------------------|---------------------|
| **OpenVINO person-detection-0202** | Person detector | Small (~few M, `ESTIMATE`) | Fastest on CPU (`LIKELY` TAD); Apache 2.0 | Lower AP vs RT-DETR on benchmarks (`LIKELY`) | Low (geometry, not generative) | **None** â€” pretrained | Possible but **not justified v1** | **Low** | **B0 default** person detect |
| **RT-DETR-R50** (ONNX/OpenVINO) | Person detector | ~tens M (`ESTIMATE`) | Higher AP (`LIKELY` TAD); NMS-free | Heavier RAM/FPS on 8 GB (`RISKY`) | Low | **None** v1 | Fine-tune needs labeled boxes | **Mediumâ€“High** | **Gated M4** if miss rate fails |
| **ByteTrack** | MOT | Association logic + detector | Fast; existing in pipeline | More ID switches under occlusion (`LIKELY` vs OC-SORT) | N/A (track ID â‰  identity claim) | **None** | N/A | **Low** | **B0 default** tracker |
| **Standalone OC-SORT** (`ocsort`) | MOT | Lightweight SORT family | PRD Â§15 aligned; fewer switches (`LIKELY`) | Slower than ByteTrack (`LIKELY`); adapter work | N/A | **None** | N/A | **Lowâ€“Medium** | **M3** if ID switch gate fails |
| **Deep OC-SORT** | MOT + ReID assoc. | Heavier than standalone | TAD SOTA MOT cites | Conflicts PRD Â§15 enum; more CPU (`LIKELY`) | N/A | **None** | N/A | **Medium** | **Reject as default** unless PM overrides PRD |
| **InsightFace SCRFD-10G + ArcFace** | Face det + 512-d embed | Public packs (`ESTIMATE` ~100M class) | SOTA open face; implemented | License commercial `UNKNOWN`; masks/angles hard | **False ID / false Unknown** | **None** v1 | Possible; needs large labeled face set | **Medium** per face | **KEEP** primary face ID |
| **InspireFace** | Face stack alt. | `ESTIMATE` similar class | Alternative vendor | Migration + re-validation | Same as face | **None** unless license blocks InsightFace | Feasible | **Medium** | **Only if** InsightFace rejected |
| **EdgeFace** | Face embed alt. | Smaller (`ESTIMATE`) | Edge efficiency | May trade accuracy | Same | **None** v1 | Feasible | **Lowâ€“Medium** | Backup face vendor |
| **OpenVINO ReID 0287** | Body 256-d | Retail model | Legacy fallback | Worse than 0277 on Market-1501 (`VERIFIED` TAD) | False ID via body | **None** | Not needed if 0277 works | **Low** | **Rollback only** |
| **OpenVINO ReID 0277** | Body 256-d | Retail model | 96.2% rank@1 / 87.7% mAP Market-1501 (`VERIFIED` TAD cite) | Domain shift to schools `UNKNOWN` | False ID via body | **None** v1 | Possible; needs reID labels | **Low** | **M1 target** body fallback |
| **0277 INT8** | Body quantised | Same graph | Faster, less RAM | Small recall drop (`LIKELY`) | Same | **None** | N/A | **Lower** | If FPS/RAM fail after FP32 proof |
| **FAISS IndexFlatIP** | Retrieval | Index size âˆ templates | Exact k-NN; simple | Slow at huge N (`UNKNOWN` prod scale) | Wrong neighbor = false ID | **None** | N/A | **Low** at demo scale | **KEEP** demo + early prod |
| **FAISS IVF/PQ** | ANN retrieval | Tunable | Scale | Approximation recall loss | Same | **None** | N/A | **Low** search | **Defer** until profiling |
| **MediaPipe Pose + PCA gait** | Gait MVP | Lightweight | CPU friendly; Apache 2.0 | Weak vs dedicated gait (`LIKELY`) | False ID on walk | **None**; optional PCA fit on enroll | Small enroll sequences | **Lowâ€“Medium** | **M5 MVP** if gait scoped |
| **GaitGraph / OpenGait** | Gait GCN | Heavier | Better gait (`SPECULATIVE`) | 8 GB RAM/FPS risk (`VERIFIED` analysis) | False ID | **None** v1 | Needs gait labels | **High** | **Only if** MVP fails + 16 GB |
| **Custom trained detector/face** | Custom CV | Train from scratch | Domain fit **possible** | Needs thousands of labels + GPU; violates PRD v1 | Varies | **Full train** | High | **High** train + infer | **Reject v1** |
| **LLM + prompting for ID** | Generative | Billions | Flexible text | Wrong modality; latency; privacy; no biometric contract | **High** (confabulated identity) | Fine-tune LLM | High | **Very high** | **Reject** |
| **RAG over logs for ID** | Retrieval text | N/A | Good for policies/FAQ | Cannot replace metric face/body match | Medium on wrong context | Embeddings only | Low | Medium | **Reject for primary ID**; rules OK |
| **LoRA on ArcFace/ReID** | PEFT | Base frozen | Cheaper than full train | Still needs labeled pairs; ops complexity | False ID if bad fit | Adapter train | Medium | Medium | **Reject v1** â€” `INSUFFICIENT EVIDENCE` of gain |

\* **â€œHallucination riskâ€** for this product = **confident wrong identity**, **false alert**, or **fabricated match** â€” not LLM text hallucination.

### Per-recommendation rationale (selected)

| Selection | Why selected | Why alternatives rejected | Complexity | Deploy risk | Maintenance |
|-----------|--------------|---------------------------|------------|-------------|-------------|
| **KEEP ArcFace + FAISS** | PRD implemented; fit open-set gallery (`VERIFIED`) | Custom face train: no labels (`VERIFIED` Â§12) | Low | License `UNKNOWN` | Model pack updates |
| **0277 over 0287** | TAD benchmark (`VERIFIED`); drop-in | Stay on 0287: legacy accuracy | Low | Low | OpenVINO model path |
| **0202 default detect** | CPU FPS (`LIKELY`) | RT-DETR first: cost before proof | Low | Low | Config flag |
| **ByteTrack B0** | Lowest migration | OC-SORT first: change without baseline metrics | Low | Low | Config flag |
| **No NN training** | PRD Â§12 (`VERIFIED`) | Full train: cost, data, policy | None | None | Template ops only |

---

### 2.1 CPU model correctness quick lookup

Use this table when the question is **"is this model wrong?"** under the main CPU-first rule. **GREEN** means suitable for CPU-first default or gated CPU-safe use. **RED** means too heavy, wrong class, conflicted, or not allowed for v1 unless a measured gate explicitly passes. This is a document check; runtime FPS/RAM remains **UNKNOWN** until code and clips are available.

| # | CPU label | Model / method | Verdict | One-line reason / action |
|---|-----------|----------------|---------|--------------------------|
| S4-M1 | GREEN | OpenVINO person-detection-0202 | Best B0 detector | Lowest-cost CPU detector; measure missed-person rate before RT-DETR. |
| S4-M2 | RED unless gated | RT-DETR-R50 | Heavy alternative | Use only if 0202 misses visible persons and FPS/RAM pass on target hardware. |
| S4-M3 | GREEN | ByteTrack | Best B0 tracker | Fast lightweight tracker; swap only if labeled clips show bad ID switches. |
| S4-M4 | GREEN gated | Standalone OC-SORT | CPU-safe tracker upgrade | Prefer over Deep OC-SORT when an ID-switch/occlusion gate fails. |
| S4-M5 | RED | Deep OC-SORT | Not CPU-first default | Heavier and conflicts with PRD standalone OC-SORT guidance. |
| S4-M6 | GREEN if license approved | InsightFace SCRFD + ArcFace | Keep face stack | Existing pretrained embedding path with FAISS; no neural retraining. |
| S4-M7 | GREEN fallback | InspireFace / EdgeFace | Backup face stack | Evaluate only if InsightFace license or metrics fail. |
| S4-M8 | RED as target | OpenVINO ReID 0287 | Legacy rollback | Do not keep as target body model; retain only for rollback. |
| S4-M9 | GREEN | OpenVINO ReID 0277 | Target body model | CPU-friendly OpenVINO ReID upgrade; optional INT8 after FP32 metrics. |
| S4-M10 | GREEN | FAISS IndexFlatIP | Keep retrieval | Exact and simple for demo/early production gallery size. |
| S4-M11 | RED for now | FAISS IVF/PQ | Defer retrieval optimization | Approximate index only after profiling proves IndexFlatIP latency. |
| S4-M12 | GREEN gated | MediaPipe Pose + PCA gait | Best gait MVP | Lightest gait option; keep disabled until scoped and measured. |
| S4-M13 | RED for default | GaitGraph / OpenGait | Heavy gait option | Consider only if MVP fails and 16 GB-class hardware has FPS headroom. |
| S4-M14 | GREEN gated | Partial-face via SCRFD/ArcFace/FAISS | Valid lightweight extension | Reuses face stack as face -> partial-face -> body -> gait path. |
| S4-M15 | RED | LLM prompting / text RAG for identity | Wrong model class | Biometric video ID must use embeddings, thresholds, and review gates. |
| S4-M16 | RED for v1 | LoRA / fine-tuning / full retraining | Not allowed v1 | No labeled dataset/GPU budget; PRD path is no NN retraining. |
| S4-M17 | GREEN required | Threshold calibration | Required optimization | Not retraining; run after frozen gallery, labeled eval clips, and Phase 0 metric sheet. |

**CPU-first B0 stack:** OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP. Heavier models are not removed, but they are no longer default candidates.
## 3. Training Necessity Assessment

### 3.1 Decision tree (applied to School CCTV)

```
Task: real-time person ID from CCTV vs enrolled gallery
â”‚
â”œâ”€ Prompting alone? â”€â”€â–º NO (not NLP task) [VERIFIED]
â”œâ”€ Few-shot prompting? â”€â”€â–º NO [VERIFIED]
â”œâ”€ RAG (text/docs)? â”€â”€â–º NO for ID; YES for alert rules only [VERIFIED]
â”œâ”€ Retrieval (embedding k-NN)? â”€â”€â–º YES â€” primary [VERIFIED]
â”œâ”€ Adapters/LoRA? â”€â”€â–º NO v1 â€” INSUFFICIENT EVIDENCE [ASSUMPTION]
â”œâ”€ Fine-tune pretrained detector/ReID? â”€â”€â–º NO v1 â€” PRD forbids; no dataset [VERIFIED]
â”œâ”€ Domain adaptation (unsupervised)? â”€â”€â–º NO v1 â€” not in scope [VERIFIED]
â””â”€ Full retraining? â”€â”€â–º NO v1 [VERIFIED]
```

### 3.2 Option-by-option

| Approach | Sufficient? | Evidence | Expected improvement | Risk | Compute | Data needed | Evaluation | Rollback |
|----------|-------------|----------|----------------------|------|---------|-------------|------------|----------|
| **Zero-shot pretrained** | **YES** (core) | PRD implemented face/body | Baseline product ID | Domain shift | CPU infer only | Enroll gallery | Clip track accuracy | Default models |
| **Few-shot (extra enroll templates)** | **YES** (enhance) | PRD Â§12 multi-template | Better angle/light coverage | Gallery bloat | Low | More photos per ID | Same + false ID | Remove templates |
| **Retrieval only (FAISS)** | **YES** | TAD Â§7 | N/A â€” architecture | Wrong threshold | Low | Embeddings | k-NN rank metrics | Rebuild index |
| **Threshold / config tuning** | **YES** (required) | TAD thresholds | FP/FN tradeoff | Overfit calibration | Low | Labeled clips | CAL â†’ test split | Prior config yaml |
| **Component swap (0277, OC-SORT, RT-DETR)** | **Conditional** | ML Â§6.3 | Stage-dependent `LIKELY` | FPS/RAM | Medium infer | Clips + gates | A/B metrics | Env flags |
| **Fine-tune face/ReID** | **Not v1** | PRD Â§12 | `ESTIMATE` +2â€“5% ID if huge labeled set | Overfit, license, ops | GPU weeks | Thousands track labels | Held-out clips | Retrain cost sunk |
| **Full retrain pipeline** | **Not v1** | PRD non-goals implicit | `SPECULATIVE` | High | Very high | Massive private CCTV | Same | New model lineage |

**Measurable improvement required before any train recommendation:** Î” track accuracy or Î” false ID rate on **held-out school clips** &gt; agreed cap â€” **cap INSUFFICIENT EVIDENCE** (not in PRD).

---

## 4. Recommended Architecture

**B0 (ship first):**

```
RTSP â†’ [sample N] â†’ OpenVINO 0202 â†’ ByteTrack â†’ SCRFD/ArcFace â†’ FAISS_face
  â†’ (fail) OpenVINO 0277 â†’ FAISS_body â†’ Unknown + cache(track_id)
  â†’ ZoneEngine (when built) â†’ Rule AlertEngine â†’ async Review
```

**Gated upgrades:** M1 0277 Â· M2 Unknown persist Â· M3 OC-SORT Â· M4 RT-DETR Â· M5 partial-face â†’ gait MVP.

**Rejected for v1 primary path:** LLM, RAG-ID, custom CNN training, Deep OC-SORT as default without PM ruling.

---

## 5. Data & Preprocessing Plan

| Stage | Action | Leakage control | Versioning |
|-------|--------|-----------------|------------|
| **Ingestion** | RTSP/file; enroll FormData | Enroll images â‰  eval clip frames | `gallery_v{date}_{sha}` |
| **Preprocessing** | Resize per model; optional low-light (`TO BE ADDED`) | Same | In manifest |
| **Validation** | SCRFD quality: det_score, blur, yaw (`VERIFIED` TAD) | Reject bad enroll | Per-template metadata |
| **Deduplication** | Cosine &gt; Ï„ between new and existing templates | Avoid duplicate neighbors | Manual review |
| **Augmentation** | **Not for v1 train** â€” optional extra **real** enroll photos only | No synthetic GT | â€” |
| **Leakage prevention** | Identity holdout; freeze gallery during test | No live labels as GT | `clip_manifest_sha256` |
| **Dataset versioning** | FAISS + metadata JSON hash; config yaml per run | Immutable test clip set | MLflow/local registry |

**Without codebase:** collect P0 clips + spreadsheet track labels â€” **no measured pipeline output yet**.

---

## 6. Training Configuration

*Maps classic training terms â†’ this product.*

| Item | v1 configuration | Notes |
|------|------------------|-------|
| **Baseline setup** | B0 frozen weights + empty/given FAISS | M0 inventory first |
| **Optimizer / scheduler** | **N/A** (no weight updates) | â€” |
| **Precision** | FP32; optional INT8 0202/0277 after baseline | Measure Îµ accuracy drop |
| **Gradient accumulation** | N/A | â€” |
| **Batch size** | 1 frame / 1 enroll image | Streaming |
| **Checkpointing** | FAISS + metadata + `config_{run_id}.yaml` | Atomic writes |
| **Validation cadence** | After each ablation; single final test | No test re-peeking |
| **Early stopping (CAL)** | Stop if false ID &gt; cap on calibration | Cap = stakeholder |
| **Seed control** | OpenVINO threads, clip order, numpy | In run manifest |
| **Metric logging** | JSON per run; optional MLflow local | No cloud required |
| **Reproducibility** | Lock model XML paths, InsightFace pack, clip hash | `INSUFFICIENT EVIDENCE` until code runs |

### â€œTraining loopâ€ = gallery build loop

```
FOR each enroll image:
  validate quality â†’ SCRFD â†’ ArcFace â†’ L2 norm â†’ FAISS.add â†’ metadata.append
  optional body views â†’ 0277 â†’ body FAISS.add
SAVE index.faiss + metadata.json (versioned)
```

---

## 7. Optimization & HPO Strategy

### 7.1 Search space (constrained)

| Parameter | Values (first grid) | Sensitivity order |
|-----------|---------------------|-------------------|
| `STRICT_MATCH_THRESHOLD` | 0.65, 0.70, 0.75 | 1 |
| `BODY_REID_THRESHOLD` | 0.55, 0.60, 0.65 | 2 |
| `REVIEW_MIN_SCORE_GAP` | 0.06, 0.08, 0.10 | 3 |
| `IDENTITY_LOCK_FRAMES` | 30, 60, 90 | 4 |
| `FRAME_SAMPLE_INTERVAL` | 1, 2, 3 | 5 (if FPS fail) |

**Max combinations (3Ã—3Ã—3 core):** 27 â€” **not brute force beyond this** without one-at-a-time follow-up.

### 7.2 Methods

| Method | Use | Why | Risk |
|--------|-----|-----|------|
| **Grid (small)** | Thresholds | Interpretable | Overfit calibration |
| **One-at-a-time sensitivity** | After grid winner | Diminishing returns | Miss interactions |
| **Optuna â‰¤20 trials** | Optional | Only if dims grow | Same overfit |
| **Pruning** | Drop combos with false ID &gt; cap | Save compute | Premature if cap wrong |
| **Multi-fidelity (Ray)** | **Do not use** | No epoch training | Misleading |
| **Rollback checkpoints** | Every winning config + prior gallery | Safe deploy | Disk |

### 7.3 Diminishing-return analysis

Stop tuning when: Î” track accuracy on calibration **&lt; 1%** (`ASSUMPTION` threshold â€” **stakeholder must define**) for +0.05 threshold change, or FPS falls below 15.

---

## 8. Hallucination & Reliability Evaluation Framework

*Adapted for CV identity system â€” not LLM benchmarks.*

| Test | Measurement method | Pass threshold | Expected behavior | Failure interpretation |
|------|-------------------|----------------|-------------------|------------------------|
| **False ID** | Labeled track GT vs assigned name | **INSUFFICIENT EVIDENCE** (numeric) â€” define in P0 | Known person never wrong name | Threshold too low / gallery confusion |
| **False Unknown** | Known person labeled Unknown | Stakeholder cap | Enrolled visible â†’ named | Threshold too high / poor enroll |
| **Top-2 ambiguity** | Score gap &lt; `REVIEW_MIN_SCORE_GAP` | â†’ review queue | No auto wrong commit | Tune gap or enroll |
| **ID switch** | Same person, new track_id in clip | Gate for M3 | Stable track | Tracker failure |
| **Missed detection** | Visible person, no box | Gate for M4 | Box present | Detector threshold/model |
| **False alert** | Rule fired vs ground truth event | Qualitative demo | Cooldown respected | Rules/thresholds |
| **Alert latency** | Event ts â†’ first channel ts | **â‰¤1000 ms** (`VERIFIED` NFR-1.2) | Sub-second | Sync blocking / overload |
| **Consistency** | Same person, 30s window | Same ID unless leave-view | Cached lock stable | Lock too short/long |
| **Adversarial (lookalike)** | Pairs of similar enrolled IDs | Manual review set | Review or reject enroll | Need stricter threshold |
| **Occlusion regression** | Fixed occlusion clip suite | No worse than B0 after change | Body/partial path works | Wrong modality order |
| **Multi-step workflow** | Enroll â†’ live â†’ alert â†’ ack | PRD Â§11 script | End-to-end | Integration bug |
| **Tool-use (API)** | Config PUT persists | Round-trip thresholds | IdentityManager reads new | Config drift |

**Regression suite:** Freeze `clip_manifest_v1` + `gallery_v1`; re-run all metrics on every release.

---

## 9. Experiment Tracking Plan

| Capability | Tool | Why | Tradeoff / risk |
|------------|------|-----|-----------------|
| Params + metrics | **JSON run manifest** | On-prem, no egress (`VERIFIED` privacy) | Less UI than W&B |
| Optional UI | **MLflow** (local file store) | Familiar team workflows | Server ops |
| **Not default** | W&B cloud | Biometric/privacy | Data residency |
| Artifacts | FAISS copy, config yaml, metrics.json | Reproducibility | Disk size |
| Dataset lineage | `clip_manifest_sha256`, `gallery_version` | Audit | Manual discipline |
| Model registry | Folder `models/` + version in manifest | Simple | Not enterprise MR |
| Eval snapshots | `experiments/{run_id}/` | Diff runs | â€” |
| Prompt versioning | **N/A** | Not LLM system | â€” |

**Reproducibility guarantees (when code exists):** same clip hash + gallery hash + config + model paths â†’ same metrics within FP noise (`ASSUMPTION`).

---

## 10. Infrastructure & Resource Budget

| Resource | Spec (`VERIFIED` where cited) | ESTIMATE |
|----------|-------------------------------|----------|
| GPU | None | $0 |
| CPU | Desktop-class | **UNKNOWN** SKU |
| RAM | 8 GB min / 16 GB rec (TAD) | RT-DETR+gait tight on 8 GB |
| Cameras demo | 1â€“2 | per NFR-2.1 |
| Identities demo | â‰¤10 | per NFR-2.1 |
| Storage | FAISS + snapshots + clips | **â‰¥50 GB** `ASSUMPTION` |
| Cloud training | None v1 | â€” |
| Eng effort to validation | M0+B0+E0+CAL | **3â€“5 person-weeks** `ASSUMPTION` |

---

## 11. Deployment & Rollback Strategy

| Layer | Deploy | Rollback |
|-------|--------|----------|
| Config | `config.yaml` + env | Prior `config_{run_id}.yaml` |
| Tracker | `TRACKER=ocsort` | `bytetrack` |
| Detector | `PERSON_DETECTOR=rtdetr` | `openvino` |
| Body | 0277 path | 0287 path |
| Gait | `ENABLE_GAIT=true` | `false` |
| Gallery | Atomic swap `gallery_v*` | Restore previous FAISS + metadata |
| Full system | Single-server on-prem | Previous release bundle + gallery |

**Canary:** Not in PRD â€” **ASSUMPTION** for production: one camera pilot before all feeds.

---

## 12. Engineering Milestones

| # | Milestone | Evidence required | Code required? |
|---|-----------|-------------------|----------------|
| 1 | P0 data pack | Clips + track labels + enroll | No (collection) |
| 2 | M0 inventory | Path parity TAD | Yes |
| 3 | B0 smoke | 1 identity match on clip | Yes |
| 4 | E0 harness | Reproducible metrics.json | Yes |
| 5 | CAL.1 | Thresholds on calibration | Yes |
| 6 | M1 0277 | Body-path improvement vs 0287 | Yes |
| 7 | M2 Unknown track | FR-2.3 clip test | Yes |
| 8 | M3/M4 A/B | Only if gates fail | Yes |
| 9 | OPS soak | 2 h, FPSâ‰¥15, alert p95â‰¤1s | Yes |
| 10 | SIGN | Held-out test frozen | Yes |

---

## 13. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
|----|------|------------|--------|------------|
| R1 | No codebase â€” no measured metrics | **High** (`VERIFIED`) | Blocks CAL/sign-off | M0 + E0 |
| R2 | InsightFace license | **UNKNOWN** | Production block | Legal + alt vendor |
| R3 | Tracker PRD/TAD conflict | **High** (`VERIFIED`) | Wrong adapter built | PM decision |
| R4 | 8 GB + RT-DETR/GaitGraph | **Medium** | FPS crash | B0 first; INT8; 16 GB |
| R5 | Threshold tune without clips | **High** if forced | Metric gaming | Amber data tier |
| R6 | False ID (CV â€œhallucinationâ€) | **Medium** | Safety | Review queue + thresholds |
| R7 | Thousands IDs FAISS latency | **UNKNOWN** prod | Slow search | Profile; IVF later |
| R8 | Unnecessary retrain proposed | Low if follow PRD | Wasted GPU | This assessment |

---

## 14. Final Recommendation

1. **Do not train neural networks for v1.** Use **pretrained B0 + FAISS retrieval + threshold calibration + gallery quality** (`VERIFIED` PRD Â§12).

2. **Do not use prompting, LLM RAG, or LoRA** for primary identity (`VERIFIED` task mismatch).

3. **Model comparison without codebase** is **indicative only** (Table Â§2 benchmarks); **product sign-off requires runnable pipeline + labeled clips** (`INSUFFICIENT EVIDENCE` for numeric claims today).

4. **Optimization order:** thresholds â†’ 0277 â†’ Unknown track â†’ OC-SORT/RT-DETR (gated) â†’ partial-face â†’ gait MVP â€” never reverse without measured failure.

5. **Frameworks:** OpenVINO + InsightFace + FAISS + scikit-learn (clustering) + optional Optuna (â‰¤20) + local JSON/MLflow tracking.

6. **â€œHallucinationâ€ testing** = false ID / false Unknown / false alert regression on frozen clip suite + alert latency NFR.

7. **Next unblock:** P0 data + M0 repo + E0 harness â€” then CAL with stakeholder false-ID/Unknown caps.

**CPU-first update:** The checked default should be the fastest low-cost CPU stack: **OpenVINO 0202 + ByteTrack + SCRFD/ArcFace + OpenVINO 0277 + FAISS IndexFlatIP**. Mark RT-DETR, Deep OC-SORT, GaitGraph/OpenGait, IVF/PQ, LLM/RAG identity, and neural retraining as **RED for default use** because they are heavier, conflicted, wrong-class, or not supported by v1 data. Mark standalone OC-SORT, 0277 INT8, partial-face ArcFace reuse, and MediaPipe/PCA gait as **GREEN only when gated** by measured clips and FPS/RAM checks.
---

## Appendix A â€” Can this Stage 4 be executed without codebase?

| Deliverable section | Without code | With code + clips |
|---------------------|--------------|-------------------|
| Â§1â€“3 Decision / necessity | **Yes** (doc evidence) | Confirm with metrics |
| Â§2 Model matrix (benchmarks) | **Indicative** | **Measured** A/B |
| Â§6â€“7 Training/HPO plan | **Plan only** | **Execute** |
| Â§8 Reliability tests | **Define** | **Run** |
| Â§10â€“11 Budget/rollback | **Plan** | **Validate** |

**INSUFFICIENT EVIDENCE** for any statement of form: â€œModel X will achieve Y% accuracy on your school camerasâ€ until E0 runs.

---

*End of Stage 4 Blueprint. Link from `ML_Agent_Analysis_School_CCTV.md` Â§9 when integrated.*



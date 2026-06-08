# Hailo-8 Quantization and Deployment Plan (V2)
## SCRFD + ArcFace + OSNet for Raspberry Pi 5

---

## 1) Goal and Scope

### Goal
Run the InsightFace pipeline on Raspberry Pi 5 using Hailo-8 by converting models to HEF with acceptable accuracy and stable runtime behavior.

### In Scope
- Quantize and compile:
  - SCRFD-10G (face detection)
  - ArcFace-R50 (face embedding)
  - OSNet-x1.0 (person ReID embedding)
- Deploy HEFs on Raspberry Pi 5 with HailoRT.
- Validate accuracy and runtime behavior against a baseline.

### Out of Scope
- Training/fine-tuning new model weights.
- Building a custom NMS plugin inside Hailo compiler flow.
- End-user UI changes.

---

## 2) Hard Reality and Feasibility Gates

This project is feasible only if these gates are true:

1. Quantization/compilation is done on an x86_64 Linux host with Hailo DFC support.
2. GPU-backed optimization is available for the validated high-quality flow (recommended for ArcFace/OSNet quality retention).
3. Raspberry Pi 5 is used for inference only (HailoRT + HEF).

If Gate 2 is not met, proceed only as an experiment and expect possible embedding degradation.

---

## 3) Target Architecture

1. Windows workstation (or developer machine):
   - Orchestration, SSH, artifact management.
2. Linux build host (x86_64):
   - Parse ONNX -> HAR
   - Optimize HAR (calibration + quantization)
   - Compile HAR -> HEF
3. Raspberry Pi 5 + Hailo-8:
   - Runtime inference only with HEF models.

---

## 4) Dependency and Compatibility Matrix

| Component | Required For | Notes |
|---|---|---|
| Hailo DFC (pinned version) | Parse/Optimize/Compile | Must match validated flow |
| HailoRT on Pi | Inference | Must be compatible with produced HEF |
| CUDA + cuDNN on Linux build host | Recommended optimization quality | Verify active usage in optimize logs |
| Python + pinned packages | DFC scripts and tooling | Avoid unpinned upgrades in same venv |
| ONNX model files | Source graphs | Must be frozen and checksummed |

Mandatory practice:
- Freeze versions in a lock file and record them in every build log.
- Record SHA256 for ONNX, HAR, and HEF artifacts.

Compatibility policy:
- Treat `DFC version`, `model-zoo/ALLS revision`, and `Pi HailoRT version` as a tested triplet.
- If any one of the three changes, force a rebuild and rerun Step 9 and Step 10 validations.
- Keep the tested triplet in `manifests/versions.md`.

---

## 5) Planning Assumptions to Challenge (Self-Critique)

Before implementation, challenge these assumptions:

1. "All outputs are uint8":
   - Not always true at runtime; output format depends on VStream params and API defaults.
   - Action: inspect output dtypes from runtime and decode accordingly.
2. "One threshold set works for all datasets":
   - False. Cosine thresholds are deployment-specific.
   - Action: calibrate thresholds on your own validation set.
3. "Single sample trio can validate quantization":
   - Weak evidence.
   - Action: evaluate on a representative dataset split and compare against ONNX baseline.
4. "Root is required for all commands":
   - Usually false.
   - Action: run as regular user, use elevated permissions only where required.
5. "Fixed layer names in ALLS are always stable":
   - Risky; graph names can change across exports.
   - Action: derive names from current parse artifacts each run.

---

## 6) Execution Plan (Authoritative)

## Step 0 - Project Controls and Folder Contract

Define a reproducible folder contract on the Linux build host:
- `onnx/`
- `calib/`
- `har/`
- `hef/`
- `logs/`
- `scripts/`
- `manifests/`

Create:
- `manifests/versions.md` (tool versions)
- `manifests/artifacts.sha256` (artifact checksums)
- `manifests/runbook.md` (commands used + timestamps + operator)
- `manifests/decision_log.md` (why key choices were made, including rejected alternatives)

Acceptance criteria:
- All directories exist.
- Version manifest created before first parse.
- Decision log initialized.

---

## Step 1 - Environment Validation

Validate:
1. DFC CLI available and correct version.
2. CUDA/cuDNN visible to runtime used by optimize.
3. Python environment has pinned dependencies and no conflicting upgrades.

Acceptance criteria:
- Environment checks pass.
- No unresolved package conflicts.

Failure handling:
- Stop and fix environment before parse.
- Do not continue with partially valid setup.

---

## Step 2 - Source ONNX Readiness

For each model ONNX:
1. Confirm input tensor name and shape.
2. Confirm output topology (especially for SCRFD multi-head outputs).
3. Save SHA256 checksum.

For SCRFD specifically:
- Confirm the chosen end nodes correspond to pre-NMS outputs and are complete.

Acceptance criteria:
- Input/output signatures documented in `manifests/runbook.md`.
- SHA256 recorded.
- SCRFD output heads are mapped to a documented decode spec (stride, anchors, bbox/kps layout).

---

## Step 3 - Calibration Dataset Curation

Build model-specific calibration sets:
- SCRFD: full scenes with faces and real background diversity.
- ArcFace: aligned/cropped face images, identity-diverse.
- OSNet: person body crops with view/lighting diversity.

Rules:
1. Use raw RGB pixel domain expected by model script normalization.
2. Do not pre-normalize to [-1,1] or [0,1] if normalization is defined in ALLS.
3. Exclude corrupt or blank images.
4. Keep dataset provenance documented (source, count, filters).
5. Keep identity/camera diversity to avoid narrow calibration bias.

Quality gates:
- Pixel range sanity checks.
- Shape and dtype checks.
- Random visual spot-check samples logged.

Acceptance criteria:
- Calibration arrays pass shape/range checks.
- Dataset report created with counts and exclusions.

---

## Step 4 - Parse ONNX -> HAR

Parse each model to HAR using fixed input shape and architecture target.

Critical validations:
1. Parse completes without unresolved layers.
2. HAR produced for all three models.
3. SCRFD end-node selection yields expected 9 output heads.

Acceptance criteria:
- HAR files generated.
- Parse logs archived under `logs/`.
- No parser warnings left unexplained in `manifests/runbook.md`.

---

## Step 5 - Optimize HAR -> Quantized HAR

Run optimize with calibration set and model script (ALLS).

Rules:
1. Confirm optimization is using expected accelerator path (if GPU is part of validated setup).
2. Confirm optimization level from logs.
3. For custom ALLS edits (like OSNet layer names), document exact reason and graph evidence.

Critical caution:
- Treat SNR as a signal, not the final decision.
- Final quality gate is downstream embedding/detection behavior vs baseline.
- Record and track quantization warnings (clipping/saturation) for each model in the runbook.

Acceptance criteria:
- Quantized HAR generated for all models.
- Optimize logs include optimization-level confirmation.
- Any ALLS customization is traceable to graph evidence and committed with rationale.

---

## Step 6 - Compile Quantized HAR -> HEF

Compile all quantized HAR files into HEF artifacts.

Post-compile checks:
1. HEF files exist and are non-empty.
2. HEF metadata inspected (input/output tensor names, shapes).
3. Tensor names exported to runtime config file (no hardcoded assumptions).
4. Tensor format expectations (quantized vs dequantized outputs) recorded for runtime decode.

Acceptance criteria:
- Three HEFs generated and validated.
- Runtime tensor mapping manifest created.

---

## Step 7 - Deploy to Raspberry Pi 5

Deploy HEFs and runtime config to Pi via secure copy.

On Pi:
1. Verify HailoRT compatibility.
2. Verify file integrity against SHA256.
3. Run tensor inspection script to confirm deployed artifacts.

Acceptance criteria:
- All HEFs verified on device.
- Runtime config matches inspected tensor names.

---

## Step 8 - Runtime Integration Changes

Update application pipeline:
1. Use raw uint8 NHWC input tensors if ALLS handles normalization.
2. Ensure preprocessing dimensions exactly match model input.
3. Decode SCRFD outputs based on actual output dtype/range, not assumptions.
4. Use robust model loader (no placeholders, no stale tensor names).
5. Keep SCRFD decode logic (anchor generation, stride mapping, bbox/kps decode, NMS) equivalent to baseline implementation.

Design rule:
- All tensor names and shapes must be loaded from config generated from `hef-info`, not manually typed in code.

Acceptance criteria:
- Application starts and runs all 3 models end-to-end.
- No tensor-name mismatch at runtime.
- No unexplained drift in SCRFD detection count and landmark quality versus ONNX baseline on same inputs.

---

## Step 9 - Accuracy Validation (Mandatory)

Use two-phase validation:

Phase A: Component-level
- SCRFD: detection quality metrics on labeled sample.
- ArcFace: same/different similarity distributions on representative pair set.
- OSNet: ReID ranking metrics on validation subset.

Phase B: Pipeline-level
- End-to-end identity and tracking scenarios in target environment.

Decision method:
- Compare HEF outputs vs ONNX baseline.
- Evaluate relative drop and operational acceptability.

Do not use only fixed hard-coded thresholds as universal pass/fail.

Minimum validation set policy:
- ArcFace: at least 300 positive pairs and 300 negative pairs from target domain.
- OSNet: at least 200 query-gallery evaluations from target domain.
- SCRFD: at least 300 labeled images covering near/far faces and varied lighting.

Acceptance criteria:
- Quantitative report with baseline delta.
- Explicit go/no-go decision.
- Threshold selection documented from validation distributions (not copied from another project).

---

## Step 10 - Performance and Reliability Validation

Measure on Pi:
1. FPS/latency per model and pipeline.
2. CPU and memory usage.
3. Thermal behavior and throttling risk.
4. Stability over long run (for example 1 to 4 hours).
5. Multi-model scheduling contention when SCRFD + ArcFace + OSNet are active concurrently.

Acceptance criteria:
- Meets operational latency/FPS targets.
- No stability regressions or resource exhaustion.

---

## 7) Risk Register and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Optimization path degrades quality | High | Enforce log-based checks + baseline comparison |
| Tensor name drift between builds | High | Generate runtime mapping from `hef-info` each build |
| Calibration mismatch to production data | High | Curate domain-matched calibration sets |
| Overfitting acceptance to tiny test sample | Medium | Use statistically meaningful validation set |
| Dependency drift | Medium | Pin versions and isolate environment |
| File permission and root side effects | Medium | Run as standard user, explicit privilege only when needed |

---

## 8) Deliverables Checklist

Required artifacts:
- `hef/scrfd_10g_bnkps.hef`
- `hef/arcface_r50.hef`
- `hef/osnet_x1_0.hef`
- `manifests/versions.md`
- `manifests/artifacts.sha256`
- `manifests/runtime_tensor_map.json`
- `manifests/decision_log.md`
- `logs/*` (parse/optimize/compile)
- `reports/accuracy_validation.md`
- `reports/performance_validation.md`

Project is complete only when all deliverables are present and validated.

---

## 9) Go/No-Go Criteria

Go:
1. All artifacts generated with checksum verification.
2. Runtime integration passes with no tensor mismatch.
3. Accuracy delta vs ONNX baseline is within agreed tolerance.
4. Pi performance/stability meets operational target.
5. SCRFD decode and NMS behavior is validated against baseline on same sample set.

No-Go:
1. Missing artifact or inconsistent tensor mapping.
2. Unexplained quality collapse.
3. Unstable runtime or unacceptable latency.
4. Output format mismatch (quantized/dequantized) not resolved and documented.

---

## 10) Windows Operator Notes (Execution from Your Current Machine)

Since your main workstation is Windows, orchestrate remote steps via SSH:

```powershell
# SSH into Linux build host
ssh <user>@<linux_build_host>

# Copy HEFs from build host to local Windows machine (optional relay)
scp <user>@<linux_build_host>:/path/to/hef/*.hef C:\temp\hef\

# Copy HEFs from Windows to Raspberry Pi
scp C:\temp\hef\*.hef pi@<pi_ip>:/path/to/models/
```

Use Linux shell commands only inside Linux/Pi sessions; use PowerShell commands on Windows.

---

## 11) Final Quality Philosophy

This plan is intentionally conservative:
- It avoids absolute claims where tooling behavior can vary by version.
- It enforces evidence-based acceptance (baseline comparisons, not anecdotal checks).
- It separates build concerns from deployment concerns for reproducibility.

If any acceptance criterion fails, stop, document, and iterate from the failing stage instead of patching downstream symptoms.


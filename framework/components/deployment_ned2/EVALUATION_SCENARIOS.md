# T25 (Parked for Hardware Run): Physical Niryo Ned2 Evaluation Scenarios

When physical cobot testing is unparked, execute the following **5 standardized sim-to-real validation scenarios** (5 trials each, 60 s per trial) on a laparoscopic phantom board:

| Scenario ID | Clinical Condition Simulated | Controller Comparison | Primary Metrics Logged | Pass Criterion |
| :---: | :--- | :--- | :--- | :--- |
| **S1** | **Nominal Tool Tracking on Benign `Fat` Phantom** | `B1 (Pure IBVS)` vs `Ours` | 2D Centering Error (px), RCM Deviation (mm), Effective FPS | Mean RCM $\le 1.0\text{ mm}$, Centering $\le 64\text{ px}$ |
| **S2** | **Peripheral Tool Sweep Near Adjacent `Gallbladder` & `GI Tract`** | `B1` vs `B3a (Rules Only)` vs `Ours` | All-Frame Organ Violation %, `<80%` Mask Retention %, `PullBack` / `MultiOrganReframe` count | `Ours` Violation % significantly lower than `B1` ($p < 0.05$) |
| **S3** | **Critical OAR Proximity (`< 4.0 cm`) Approach** | `Ours` (with T03 Dual-Halt) | Reaction Time (ms), `SafeRetreat` / `HALTED` trigger latency, `STOP_ROBOT` UDP delivery | 100% halt/retreat trigger within `< 150\text{ ms}` |
| **S4** | **Induced Lens Fog / Smoke & Occlusion Burst (3 s)** | `B1` vs `Ours` (`ViewQualityGate` + `RCMGovernance`) | `ABSTAINED` trigger latency, `MANUAL_TAKEOVER_REQUIRED` at `1.5 s`, Zero jitter during occlusion | 0 spurious camera swings during fog; clean explicit recovery |
| **S5** | **Step-Response Latency & Reaction-Time Audit** | `Ours` (`T01 ComponentProfiler` + `T16 AuditLogger`) | Per-stage p50/p95/p99 latency (ms), VRAM (MB), 90%-settling reaction time (ms), 14-col CSV completeness | E2E $\ge 10\text{ Hz}$ on RTX 5080, 100% valid 14-col audit rows |

## Required Reporting Table for Paper Subsection (Sim-to-Real Validation)
Report mean $\pm$ SD across all 5 trials per scenario for:
1. Hardware RCM Shaft Deviation (mean / max mm)
2. 2D Tip Tracking Error (px) & 90%-settling Reaction Time (ms)
3. Organ FoV Violation % & `<80%` Visible-Mask Retention %
4. Measured Wall-Clock Latency (p50 / p95 / p99 ms) & Peak GPU VRAM (MB)

# T01: Per-Component Latency, Resource & Error Profiler

## i. Why It Is Used
Quantifies exact per-stage wall-clock latency (p50/p95/p99), peak GPU VRAM, CPU %, FPS, and step-response reaction time so system latency directly drives the latency-coupled conformal dynamic margin eps_dyn(dt_sys).

## ii. Where It Is Used
Wraps every stage of `framework/pipeline.py` and `framework/evaluation/eval_private_lc_videos.py`.

## iii. What It Does
Provides `ComponentProfiler` context manager (`with profiler.stage(name):`), step-response settling calculator, and JSON/CSV exporters.

## iv. How It Does It
Uses `time.perf_counter()`, `resource.getrusage`, optional `torch.cuda.synchronize()` + `torch.cuda.max_memory_allocated()`, and percentile aggregation via NumPy.

## v. References & Citations
- Lindemann et al. (2023), *Safe Planning in Dynamic Environments Using Conformal Prediction*, IEEE RA-L.
- Dixit et al. (2023), *Adaptive Conformal Prediction for Motion Planning among Dynamic Agents*, L4DC.

## vi. Test Results
- `test_profiler.py`: 2/2 PASSED (independent latency + step-response + pipeline E2E integration).
- Master suite status: `30/30` PASSED (`0` failures, `0` errors) in `2.879 s`.

## vii. Final Evaluation Results
Real RTX 5080 (`FP32@299`, 21 local LC videos, 210 frames): E2E p50=`34.9547 ms`, p95=`40.4341 ms`, p99=`44.1741 ms`, FPS=`28.27`, Peak VRAM=`523.11 MB`, CPU neuro-symbolic stack `< 1.0 ms`.

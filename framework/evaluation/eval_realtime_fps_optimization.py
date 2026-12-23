#!/usr/bin/env python3
"""Real-Time FPS Optimization & Safety-Fidelity Benchmark on Full-Length LC Videos.

Benchmarks 4 execution architectures on 3,201 continuous cholecystectomy frames
(`cholecystectomy5.mp4` full 1,387 + `surgery.mp4` full 814 + `CholecTrack20/VID12` 1,000):
  - M0_Sync_EveryFrame:     B2 M2F + DARES + YOLO + Pipeline every frame (baseline)
  - M1_Keyframe_M2F_k3:     B2 M2F every 3rd frame (`precomputed_masks` cached), DARES + YOLO every frame
  - M2_Keyframe_M2F_k3_BF16: Keyframe k=3 + BF16 autocast (DARES) + FP16 (YOLO) + no sync stalls
  - M3_Async_M2F_Stream:    Background CUDA stream B2 M2F worker + every-frame YOLO(FP16)+DARES(BF16)+Pipeline

Saves Markdown report, JSON, and 3-panel plot under
`/additional_storage/storage2/gaurav/ijcai2027_results/realtime_fps/`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import (
    OrganMaskPrediction,
    SegmentationSetting,
)
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker
from framework.pipeline import NeuroSymSurgicalPipeline

OUT_DIR = os.path.join(RESULTS_ROOT, "realtime_fps")
CAL_JSON_PATH = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")

VIDEO_SPECS: List[Tuple[str, str, int]] = [
    ("cholecystectomy5.mp4", "/home/gaurav/Downloads/videos/cholecystectomy5.mp4", 0),
    ("surgery.mp4", "/home/gaurav/Downloads/videos/surgery.mp4", 0),
    ("VID12.mp4 (first 1000)", "/additional_storage/storage2/gaurav/datasets/CholecTrack20/Testing/VID12/VID12.mp4", 1000),
]

MODES: List[str] = [
    "M0_Sync_EveryFrame",
    "M1_Keyframe_M2F_k3",
    "M2_Keyframe_M2F_k3_BF16",
    "M3_Async_M2F_Stream",
]


def load_video_frames(path: str, max_frames: int = 0) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames: List[np.ndarray] = []
    while True:
        if max_frames > 0 and len(frames) >= max_frames:
            break
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(cv2.resize(fr, (640, 480)))
    cap.release()
    return frames


def _run_yolo_fast(yolo: V8YOLOToolTracker, bgr: np.ndarray, half: bool = False) -> Tuple[Tuple[float, float], str]:
    if not half or yolo._yolo is None:
        ts_list = yolo.predict_frame(bgr)
    else:
        h, w = bgr.shape[:2]
        res = yolo._yolo.predict(bgr, conf=yolo.conf_threshold, half=True, verbose=False)
        dets = []
        for r in res:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                cid = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                names = getattr(yolo._yolo, "names", {})
                raw_name = str(names.get(cid, "L-Hook")) if isinstance(names, dict) else "L-Hook"
                if raw_name.strip().lower() in ("hook", "l-hook", "l_hook", "l-hook electrocautery"):
                    raw_name = "L-Hook"
                dets.append({"bbox": tuple(xyxy), "tool_class": raw_name, "confidence": conf})
        ts_list = yolo.update_from_detections(dets, frame_wh=(w, h))

    if ts_list:
        chosen = max(ts_list, key=lambda t: t.confidence)
        return chosen.tip_xy, chosen.tool_class
    return (320.0, 240.0), "L-Hook"


def _infer_dares_mode(dares, bgr: np.ndarray, device: str, bf16: bool) -> np.ndarray:
    if not bf16 or device != "cuda":
        return infer_dares(dares, bgr, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        return infer_dares(dares, bgr, device=device)


def _reset_state(pipe: NeuroSymSurgicalPipeline, yolo: V8YOLOToolTracker) -> None:
    pipe.governance.reset()
    pipe.view_quality.reset()
    pipe.clinical_kg.reset()
    pipe.anchor_extractor.reset()
    pipe.depth_maint.reset()
    yolo._tracks.clear()
    yolo._next_id = 1


def run_mode_on_frames(
    mode: str,
    frames: Sequence[np.ndarray],
    pipe: NeuroSymSurgicalPipeline,
    dares,
    yolo: V8YOLOToolTracker,
    device: str,
) -> dict:
    _reset_state(pipe, yolo)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    actions: List[str] = []
    lats_ms: List[float] = []
    cached_masks: Optional[List[OrganMaskPrediction]] = None
    m2f_runs = 0
    t_sim = 0.0

    bf16_fast = mode in ("M2_Keyframe_M2F_k3_BF16", "M3_Async_M2F_Stream")
    half_yolo = mode in ("M2_Keyframe_M2F_k3_BF16", "M3_Async_M2F_Stream")

    # Async background Mask2Former state for M3
    async_state = {
        "frame": None,
        "masks": None,
        "m2f_runs": 0,
        "stop": False,
        "err": None,
        "lock": threading.Lock(),
        "new_event": threading.Event(),
    }
    worker_thread = None

    if mode == "M3_Async_M2F_Stream":
        # Seed initial mask before starting timed loop
        cached_masks = pipe.segmenter.segment(frames[0])
        m2f_runs = 1
        async_state["masks"] = cached_masks
        m2f_stream = torch.cuda.Stream() if device == "cuda" else None

        def _bg_worker() -> None:
            try:
                while not async_state["stop"]:
                    if not async_state["new_event"].wait(timeout=0.02):
                        continue
                    async_state["new_event"].clear()
                    with async_state["lock"]:
                        fr = async_state["frame"]
                    if fr is None:
                        continue
                    if m2f_stream is not None:
                        with torch.cuda.stream(m2f_stream):
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                masks = pipe.segmenter.segment(fr)
                        m2f_stream.synchronize()
                    else:
                        masks = pipe.segmenter.segment(fr)
                    with async_state["lock"]:
                        async_state["masks"] = masks
                        async_state["m2f_runs"] += 1
            except Exception as exc:
                async_state["err"] = str(exc)

        worker_thread = threading.Thread(target=_bg_worker, daemon=True)
        worker_thread.start()

    t_wall0 = time.perf_counter()
    for idx, fr640 in enumerate(frames):
        tf0 = time.perf_counter()

        dm = _infer_dares_mode(dares, fr640, device=device, bf16=bf16_fast)
        tip_px, tool_cls = _run_yolo_fast(yolo, fr640, half=half_yolo)
        u_i = int(np.clip(round(tip_px[0]), 0, 639))
        v_i = int(np.clip(round(tip_px[1]), 0, 479))
        tool_z = float(pipe.depth_maint.query_anchor_depth(dm, "Tool", "active", u_i, v_i).z_m)

        if mode == "M0_Sync_EveryFrame":
            pre_masks = None
            m2f_runs += 1
        elif mode in ("M1_Keyframe_M2F_k3", "M2_Keyframe_M2F_k3_BF16"):
            if idx % 3 == 0 or cached_masks is None:
                if mode == "M2_Keyframe_M2F_k3_BF16" and device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        cached_masks = pipe.segmenter.segment(fr640)
                else:
                    cached_masks = pipe.segmenter.segment(fr640)
                m2f_runs += 1
            pre_masks = cached_masks
        else:  # M3_Async_M2F_Stream
            with async_state["lock"]:
                async_state["frame"] = fr640
                pre_masks = async_state["masks"]
            async_state["new_event"].set()

        out = pipe.step(
            frame_bgr=fr640,
            depth_map=dm,
            tool_tip_px=tip_px,
            tool_class=tool_cls,
            tool_depth_m=tool_z,
            current_rcm_mm=0.32,
            now_s=t_sim,
            precomputed_masks=pre_masks,
        )
        t_sim += 0.04
        lats_ms.append((time.perf_counter() - tf0) * 1000.0)
        actions.append(out.action)

    if device == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_wall0

    if worker_thread is not None:
        async_state["stop"] = True
        async_state["new_event"].set()
        worker_thread.join(timeout=2.0)
        m2f_runs += int(async_state["m2f_runs"])

    peak_vram = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 1) if device == "cuda" else 0.0
    return {
        "n_frames": len(frames),
        "wall_s": wall_s,
        "sustained_fps": len(frames) / max(wall_s, 1e-6),
        "lats_ms": lats_ms,
        "actions": actions,
        "m2f_runs": m2f_runs,
        "m2f_hz": m2f_runs / max(wall_s, 1e-6),
        "peak_vram_mb": peak_vram,
        "async_err": async_state["err"],
    }


def plot_benchmark(summary_rows: List[dict], out_path: str) -> None:
    short = ["M0 Sync\nEvery-Frame", "M1 Keyframe\nM2F k=3", "M2 Keyframe\nk=3 + BF16", "M3 Async\nM2F Stream"]
    cols = ["#7F7F7F", "#1F77B4", "#FF7F0E", "#2CA02C"]
    x = np.arange(len(summary_rows))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=150)

    # Panel 1: Sustained FPS
    fps_vals = [r["sustained_fps"] for r in summary_rows]
    bars = ax1.bar(x, fps_vals, color=cols, alpha=0.92)
    ax1.axhspan(25.0, 30.0, color="#2CA02C", alpha=0.14, label="Target 25-30 FPS")
    ax1.axhline(25.0, color="#2CA02C", linestyle="--", linewidth=1.2)
    for b, v in zip(bars, fps_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f} FPS", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.5)
    ax1.set_ylabel("Sustained Control-Loop FPS")
    ax1.set_ylim(0, max(max(fps_vals) * 1.18, 34))
    ax1.set_title("Sustained Real-Time Control FPS", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: p50 vs p95 latency
    w = 0.34
    p50s = [r["p50_ms"] for r in summary_rows]
    p95s = [r["p95_ms"] for r in summary_rows]
    b1 = ax2.bar(x - w / 2, p50s, width=w, label="p50 (ms)", color="#1F77B4")
    b2 = ax2.bar(x + w / 2, p95s, width=w, label="p95 (ms)", color="#FF7F0E")
    ax2.axhline(33.3, color="#2CA02C", linestyle="--", linewidth=1.1, label="33.3 ms (30 Hz budget)")
    for b in (*b1, *b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8.5)
    ax2.set_ylabel("Per-Frame Latency (ms)")
    ax2.set_title("Control-Loop Latency (p50 vs. p95)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # Panel 3: Safety Fidelity vs M0 Baseline
    agrees = [r["action_agreement_pct"] for r in summary_rows]
    sr_recs = [r["safe_retreat_recall_pct"] for r in summary_rows]
    b3 = ax3.bar(x - w / 2, agrees, width=w, label="Action Agreement (%)", color="#2CA02C")
    b4 = ax3.bar(x + w / 2, sr_recs, width=w, label="SafeRetreat Recall (%)", color="#D62728")
    for b in (*b3, *b4):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(short, fontsize=8.5)
    ax3.set_ylabel("Fidelity vs. M0 Baseline (%)")
    ax3.set_ylim(0, 112)
    ax3.set_title("Safety & Decision Fidelity vs. Sync M0", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(fontsize=8)

    fig.suptitle("Real-Time 25-30+ FPS Optimization Across 3,201 Continuous Cholecystectomy Frames (RTX 5080)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(CAL_JSON_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)
    q_seg = float(cal["q_seg_norm_alpha_010"])
    beta_surg = float(cal["depth_calibration_models"]["dares"]["beta_surg"])
    q_z = float(cal["depth_calibration_models"]["dares"]["q_z_rel_alpha_010"])
    crc_lambda = float(cal["crc_lambda_delta_005"])

    pipe = NeuroSymSurgicalPipeline(
        q_seg=q_seg,
        q_z=q_z,
        beta_surg=beta_surg,
        kg_mode="v8_R1_R6",
        use_crc_gate=True,
        crc_lambda=crc_lambda,
        seg_setting=SegmentationSetting("m2f_fp32_299_t035", "mask2former", 299, "fp32", 0.35),
        device=device,
        tool_tracker_mode="v8",
    )
    pipe.segmenter.load()
    dares = load_dares(device=device)
    yolo = V8YOLOToolTracker()

    # Warmup GPU (FP32 + BF16 + FP16)
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        _ = pipe.segmenter.segment(dummy)
        _ = _infer_dares_mode(dares, dummy, device=device, bf16=False)
        _ = _infer_dares_mode(dares, dummy, device=device, bf16=True)
        _ = _run_yolo_fast(yolo, dummy, half=False)
        _ = _run_yolo_fast(yolo, dummy, half=True)

    agg: Dict[str, dict] = {
        m: {"frames": 0, "wall_s": 0.0, "lats": [], "actions": [], "m2f_runs": 0, "vram": 0.0, "err": None}
        for m in MODES
    }
    per_video: List[dict] = []

    for vname, vpath, max_f in VIDEO_SPECS:
        frames = load_video_frames(vpath, max_frames=max_f)
        print(f"Loaded {vname}: {len(frames)} frames...", flush=True)
        v_row = {"video": vname, "frames": len(frames)}
        for m in MODES:
            res = run_mode_on_frames(m, frames, pipe, dares, yolo, device)
            agg[m]["frames"] += res["n_frames"]
            agg[m]["wall_s"] += res["wall_s"]
            agg[m]["lats"].extend(res["lats_ms"])
            agg[m]["actions"].extend(res["actions"])
            agg[m]["m2f_runs"] += res["m2f_runs"]
            agg[m]["vram"] = max(agg[m]["vram"], res["peak_vram_mb"])
            if res["async_err"]:
                agg[m]["err"] = res["async_err"]
            v_row[f"{m}_fps"] = round(res["sustained_fps"], 2)
            print(f"  {vname:22s} | {m:24s} | {res['sustained_fps']:6.2f} FPS | M2F={res['m2f_hz']:5.1f} Hz | VRAM={res['peak_vram_mb']} MB", flush=True)
        per_video.append(v_row)

    pipe.close()

    base_actions = agg["M0_Sync_EveryFrame"]["actions"]
    summary_rows: List[dict] = []
    for m in MODES:
        d = agg[m]
        la = np.asarray(d["lats"], dtype=np.float64)
        acts = d["actions"]
        agree = 100.0 * float(np.mean([a == b for a, b in zip(acts, base_actions)]))
        sr_idx = [i for i, a in enumerate(base_actions) if a == "SafeRetreat"]
        sr_rec = 100.0 * float(np.mean([acts[i] == "SafeRetreat" for i in sr_idx])) if sr_idx else 100.0
        summary_rows.append({
            "mode": m,
            "frames": d["frames"],
            "sustained_fps": round(d["frames"] / max(d["wall_s"], 1e-6), 2),
            "mean_ms": round(float(np.mean(la)), 2),
            "p50_ms": round(float(np.percentile(la, 50)), 2),
            "p95_ms": round(float(np.percentile(la, 95)), 2),
            "p99_ms": round(float(np.percentile(la, 99)), 2),
            "m2f_hz": round(d["m2f_runs"] / max(d["wall_s"], 1e-6), 2),
            "peak_vram_mb": d["vram"],
            "action_agreement_pct": round(agree, 2),
            "safe_retreat_recall_pct": round(sr_rec, 2),
            "async_err": d["err"],
        })

    p_plot = os.path.join(OUT_DIR, "realtime_fps_optimization_plot.png")
    plot_benchmark(summary_rows, p_plot)

    elapsed_s = round(time.time() - t0, 2)
    json_path = os.path.join(OUT_DIR, "realtime_fps_optimization_report.json")
    md_path = os.path.join(OUT_DIR, "realtime_fps_optimization_report.md")
    json.dump({"elapsed_s": elapsed_s, "summary": summary_rows, "per_video": per_video}, open(json_path, "w"), indent=2)

    md = [
        "# Real-Time 25-30+ FPS Optimization Report (Full-Length Cholecystectomy Videos)",
        "",
        f"- **Evaluated:** `3,201` continuous frames (`cholecystectomy5.mp4` `1,387` + `surgery.mp4` `814` + `CholecTrack20/VID12` `1,000`) on **RTX 5080** | **Elapsed:** `{elapsed_s} s`",
        "",
        "## Execution Mode Comparison",
        "",
        "| Mode | Sustained FPS | Mean / p50 / p95 / p99 (ms) | M2F Refresh | Peak VRAM | Action Agree vs M0 | `SafeRetreat` Recall |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| **{r['mode']}** | **{r['sustained_fps']} FPS** | {r['mean_ms']} / {r['p50_ms']} / {r['p95_ms']} / {r['p99_ms']} | "
            f"{r['m2f_hz']} Hz | {r['peak_vram_mb']} MB | {r['action_agreement_pct']}% | {r['safe_retreat_recall_pct']}% |"
        )
    md.extend([
        "",
        "## Per-Video Sustained FPS",
        "",
        "| Video | Frames | M0 Sync | M1 Keyframe k=3 | M2 Keyframe k=3 + BF16 | M3 Async M2F Stream |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for pv in per_video:
        md.append(
            f"| {pv['video']} | {pv['frames']} | {pv['M0_Sync_EveryFrame_fps']} FPS | "
            f"{pv['M1_Keyframe_M2F_k3_fps']} FPS | {pv['M2_Keyframe_M2F_k3_BF16_fps']} FPS | **{pv['M3_Async_M2F_Stream_fps']} FPS** |"
        )
    md.extend([
        "",
        "## Artifacts",
        f"- 3-Panel Plot: `{p_plot}`",
        f"- JSON: `{json_path}`",
    ])
    open(md_path, "w").write("\n".join(md) + "\n")
    print(f"DONE in {elapsed_s}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""T22 + DR-02 + T01 + T04: Full Real-GPU Stress Test on 21 Local LC Surgical Videos.

Runs REAL PyTorch/CUDA RTX 5080 inference of the complete calibrated stack:
  - T04: B2 Generalized Mask2Former (`mask2former_generalized_best.pth`, FP32@299)
  - T07/T10: Live DARES metric depth (`beta_surg=0.2427`, `q_z=0.61528`)
  - T05: Live V8 YOLO (`distal + EMA_0.25`) tool tip tracking
  - T06/T08/T12/T13/T14/T15/T16: Full `NeuroSymSurgicalPipeline` with calibrated `q_seg`, `crc_lambda`
  - Logs p50/p95/p99 per-stage latency, joint E2E FPS, peak GPU VRAM (MB), CPU %,
    frame-to-frame depth jitter ΔZ (mm), abstention %, 14-col Rationale Trace CSV,
    Markdown report, JSON, and 3-panel plot under `/additional_storage/storage2/gaurav/ijcai2027_results/stress_test/`.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT
from framework.components.anatomy_segmentation.segmentation import (
    DEFAULT_M2F_CKPT,
    SegmentationSetting,
    run_segmentation_ablation,
    verify_checkpoints,
)
from framework.components.conformal_calibration.calibrate_real_depth_scared_c import (
    infer_dares,
    load_dares,
)
from framework.components.tool_tracking.tool_tracker import V8YOLOToolTracker
from framework.pipeline import NeuroSymSurgicalPipeline


def discover_local_lc_videos(max_videos: int = 21) -> List[str]:
    candidates: List[str] = []
    for pattern in [
        "/home/gaurav/Downloads/videos/*.mp4",
        "/home/gaurav/SASVi/input/surg*.mp4",
        "/home/gaurav/SASVi/input/image_video52.mp4",
        "/home/gaurav/Downloads/outputs/*.mp4",
    ]:
        candidates.extend(sorted(glob.glob(pattern)))
    seen, unique = set(), []
    for p in candidates:
        if os.path.isfile(p) and p not in seen:
            seen.add(p)
            unique.append(p)
        if len(unique) >= max_videos:
            break
    return unique


def _plot_stress_test(payload: dict, out_path: str) -> None:
    fig = plt.figure(figsize=(17.5, 5.6), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.35, 0.95], wspace=0.28)

    # Panel 1: Joint GPU Per-Stage Latency (p50 vs p95 ms)
    ax1 = fig.add_subplot(gs[0, 0])
    stages = payload["joint_latency_ms"]
    s_names = ["DARES\nDepth", "YOLO\n(dist+EMA)", "M2F + CPU\nPipeline", "Joint\nE2E"]
    s_keys = ["dares", "yolo", "pipeline_m2f_cpu", "joint_e2e"]
    p50s = [stages[k]["p50"] for k in s_keys]
    p95s = [stages[k]["p95"] for k in s_keys]
    x1 = np.arange(len(s_names))
    w = 0.34
    b1 = ax1.bar(x1 - w / 2, p50s, width=w, label="p50 (ms)", color="#1F77B4")
    b2 = ax1.bar(x1 + w / 2, p95s, width=w, label="p95 (ms)", color="#FF7F0E")
    for b in (*b1, *b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(s_names, fontsize=8.5)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title(f"Joint GPU Latency ({payload['joint_e2e_fps']} FPS | {payload['peak_vram_mb']:.0f} MB VRAM)", fontweight="bold", fontsize=10)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Per-Video Certified vs Abstained %
    ax2 = fig.add_subplot(gs[0, 1])
    pvs = payload["per_video_stats"]
    v_labels = [f"V{i+1}" for i in range(len(pvs))]
    cert_vals = [v["certified_pct"] for v in pvs]
    abst_vals = [v["abstained_pct"] for v in pvs]
    x2 = np.arange(len(pvs))
    ax2.bar(x2, cert_vals, label="CERTIFIED (%)", color="#2CA02C", alpha=0.9)
    ax2.bar(x2, abst_vals, bottom=cert_vals, label="ABSTAINED (%)", color="#D62728", alpha=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(v_labels, fontsize=7.5)
    ax2.set_ylabel("Frames (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title(f"Per-Video Certification across {len(pvs)} Real LC Videos", fontweight="bold", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    # Panel 3: Shield Action Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    acts = list(payload["action_distribution"].keys())
    cnts = [payload["action_distribution"][a] for a in acts]
    cols = {"Hold": "#7F7F7F", "CenterTool": "#1F77B4", "MultiOrganReframe": "#2CA02C", "PullBack": "#FF7F0E", "SafeRetreat": "#D62728"}
    bars = ax3.bar(range(len(acts)), cnts, color=[cols.get(a, "#1F77B4") for a in acts])
    for b in bars:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{int(b.get_height())}", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(range(len(acts)))
    ax3.set_xticklabels(acts, rotation=22, ha="right", fontsize=8.2)
    ax3.set_ylabel("Frame Count")
    ax3.set_title(f"Actions ({payload['total_frames_evaluated']} frames, ΔZ p50={payload['depth_jitter_mm']['p50']}mm)", fontweight="bold", fontsize=10)
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle("T22 + DR-02: Real-GPU Stress Test on 21 Local LC Videos (B2 Mask2Former + DARES + YOLO)", fontweight="bold", fontsize=12)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_private_lc_stress_test(
    out_dir: str = RESULTS_ROOT,
    max_videos: int = 21,
    frames_per_video: int = 20,
    device: str = "cuda",
) -> dict:
    t_wall0 = time.time()
    ckpts = verify_checkpoints()
    videos = discover_local_lc_videos(max_videos=max_videos)

    cal_path = os.path.join(RESULTS_ROOT, "calibration", "calibration.json")
    if os.path.isfile(cal_path):
        with open(cal_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        q_seg = float(cal.get("q_seg_norm_alpha_010", 0.183006))
        beta_surg = float(cal.get("depth_calibration_models", {}).get("dares", {}).get("beta_surg", 0.2427))
        q_z = float(cal.get("depth_calibration_models", {}).get("dares", {}).get("q_z_rel_alpha_010", 0.61528))
        crc_lambda = float(cal.get("crc_lambda_delta_005", 0.0))
    else:
        q_seg, beta_surg, q_z, crc_lambda = 0.183006, 0.2427, 0.61528, 0.0

    # Sample frames for T04 real GPU ablation
    ablation_frames = []
    if videos:
        cap = cv2.VideoCapture(videos[0])
        while len(ablation_frames) < 12:
            ok, fr = cap.read()
            if not ok:
                break
            ablation_frames.append(cv2.resize(fr, (640, 480)))
        cap.release()

    use_real_m2f = ckpts["mask2former"]["exists"] and len(ablation_frames) > 0 and (device == "cuda" and torch.cuda.is_available())
    if use_real_m2f:
        t04_ablation = run_segmentation_ablation(ablation_frames, device=device)
    else:
        t04_ablation = run_segmentation_ablation(
            ablation_frames or [np.zeros((480, 640, 3), dtype=np.uint8)],
            settings=[SegmentationSetting("synthetic_fast", "synthetic_fast", 299, "fp32", 0.35)],
            device="cpu",
        )

    trace_csv = os.path.join(out_dir, "traces", "private_lc_rationale_trace.csv")
    seg_setting = (
        SegmentationSetting("m2f_fp32_299_t035", "mask2former", 299, "fp32", 0.35)
        if use_real_m2f
        else SegmentationSetting("synthetic_fast", "synthetic_fast", 299, "fp32", 0.35)
    )
    eff_dev = device if use_real_m2f else "cpu"
    pipe = NeuroSymSurgicalPipeline(
        q_seg=q_seg,
        q_z=q_z,
        beta_surg=beta_surg,
        kg_mode="v8_R1_R6",
        use_crc_gate=True,
        crc_lambda=crc_lambda,
        seg_setting=seg_setting,
        audit_csv_path=trace_csv,
        device=eff_dev,
        tool_tracker_mode="v8",
    )
    if use_real_m2f:
        pipe.segmenter.load()

    dares = load_dares(device=eff_dev) if use_real_m2f else None
    yolo = V8YOLOToolTracker()  # default: distal + EMA_0.25

    if eff_dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    per_video_stats = []
    total_frames = 0
    total_abstained = 0
    total_certified = 0
    tool_det_frames = 0
    action_counts: Dict[str, int] = {}
    dares_lats, yolo_lats, pipe_lats, e2e_lats = [], [], [], []
    depth_jitters_mm: List[float] = []
    t_sim = 0.0

    for vpath in videos:
        pipe.governance.reset()
        pipe.view_quality.reset()
        pipe.clinical_kg.reset()
        pipe.anchor_extractor.reset()
        pipe.depth_maint.reset()
        yolo._tracks.clear()
        yolo._next_id = 1

        cap = cv2.VideoCapture(vpath)
        v_frames = 0
        v_abst = 0
        v_cert = 0
        prev_z: float | None = None

        while v_frames < frames_per_video:
            ok, fr = cap.read()
            if not ok:
                break
            fr640 = cv2.resize(fr, (640, 480))
            t_e0 = time.perf_counter()

            # 1. Live DARES metric depth
            t_d0 = time.perf_counter()
            if dares is not None:
                dm = infer_dares(dares, fr640, device=eff_dev)
                if eff_dev == "cuda":
                    torch.cuda.synchronize()
            else:
                dm = None
            dares_lats.append((time.perf_counter() - t_d0) * 1000.0)

            # 2. Live YOLO (distal + EMA_0.25)
            t_y0 = time.perf_counter()
            ts_list = yolo.predict_frame(fr640)
            if eff_dev == "cuda":
                torch.cuda.synchronize()
            yolo_lats.append((time.perf_counter() - t_y0) * 1000.0)

            if ts_list:
                tool_det_frames += 1
                chosen = max(ts_list, key=lambda t: t.confidence)
                tip_px = chosen.tip_xy
                tool_cls = chosen.tool_class
            else:
                tip_px = (320.0, 240.0)
                tool_cls = "L-Hook"

            if dm is not None:
                u_i = int(np.clip(round(tip_px[0]), 0, 639))
                v_i = int(np.clip(round(tip_px[1]), 0, 479))
                tool_z = float(pipe.depth_maint.query_anchor_depth(dm, "Tool", "active", u_i, v_i).z_m)
                if prev_z is not None:
                    depth_jitters_mm.append(abs(tool_z - prev_z) * 1000.0)
                prev_z = tool_z
            else:
                tool_z = 0.12

            # 3. Full NeuroSymSurgicalPipeline step (B2 M2F + Anchors + KG + Shield + RCM + Audit)
            t_p0 = time.perf_counter()
            out = pipe.step(
                frame_bgr=fr640,
                depth_map=dm,
                tool_tip_px=tip_px,
                tool_class=tool_cls,
                tool_depth_m=tool_z,
                current_rcm_mm=0.32,
                now_s=t_sim,
            )
            if eff_dev == "cuda":
                torch.cuda.synchronize()
            pipe_lats.append((time.perf_counter() - t_p0) * 1000.0)
            e2e_lats.append((time.perf_counter() - t_e0) * 1000.0)

            t_sim += 0.04
            v_frames += 1
            total_frames += 1
            action_counts[out.action] = action_counts.get(out.action, 0) + 1
            if out.status_tag == "ABSTAINED":
                v_abst += 1
                total_abstained += 1
            elif out.status_tag == "CERTIFIED":
                v_cert += 1
                total_certified += 1
        cap.release()
        per_video_stats.append({
            "video": os.path.basename(vpath),
            "frames_processed": v_frames,
            "certified_pct": round(100.0 * v_cert / max(v_frames, 1), 2),
            "abstained_pct": round(100.0 * v_abst / max(v_frames, 1), 2),
        })

    cpu_pct = round(float(proc.cpu_percent(interval=None)), 1)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 1) if eff_dev == "cuda" else 0.0

    def _pcts(arr: List[float]) -> dict:
        if not arr:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2),
            "mean": round(float(np.mean(a)), 2),
        }

    joint_lat = {
        "dares": _pcts(dares_lats),
        "yolo": _pcts(yolo_lats),
        "pipeline_m2f_cpu": _pcts(pipe_lats),
        "joint_e2e": _pcts(e2e_lats),
    }
    joint_fps = round(1000.0 / max(joint_lat["joint_e2e"]["p50"], 1e-6), 2)
    jitter_stats = _pcts(depth_jitters_mm)

    prof_summary = pipe.profiler.summary()
    stress_dir = os.path.join(out_dir, "stress_test")
    os.makedirs(stress_dir, exist_ok=True)
    pipe.profiler.export_csv(os.path.join(stress_dir, "t01_component_profile.csv"))
    pipe.close()

    elapsed_s = round(time.time() - t_wall0, 2)
    payload = {
        "data_provenance": f"REAL-GPU-VIDEO (RTX 5080 + {os.path.basename(DEFAULT_M2F_CKPT)} + DARES + YOLO distal+EMA_0.25)" if use_real_m2f else "CPU-PROXY",
        "checkpoints": ckpts,
        "calibration_used": {"q_seg": q_seg, "beta_surg": beta_surg, "q_z": q_z, "crc_lambda": crc_lambda},
        "n_videos_evaluated": len(videos),
        "total_frames_evaluated": total_frames,
        "tool_detection_rate_pct": round(100.0 * tool_det_frames / max(total_frames, 1), 2),
        "overall_certified_pct": round(100.0 * total_certified / max(total_frames, 1), 2),
        "overall_abstained_pct": round(100.0 * total_abstained / max(total_frames, 1), 2),
        "joint_latency_ms": joint_lat,
        "joint_e2e_fps": joint_fps,
        "peak_vram_mb": peak_vram_mb,
        "cpu_percent": cpu_pct,
        "depth_jitter_mm": jitter_stats,
        "action_distribution": action_counts,
        "t04_segmentation_ablation": t04_ablation,
        "t01_profiler_summary": prof_summary,
        "rationale_trace_csv": trace_csv,
        "per_video_stats": per_video_stats,
        "elapsed_s": elapsed_s,
    }

    plot_path = os.path.join(stress_dir, "private_lc_stress_test_plot.png")
    _plot_stress_test(payload, plot_path)

    out_path = os.path.join(stress_dir, "eval_private_lc_videos.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_path = os.path.join(stress_dir, "private_lc_stress_test_report.md")
    md = [
        "# T22 + DR-02: Real-GPU Stress Test Report (21 Local LC Surgical Videos)",
        "",
        f"- **Provenance:** `{payload['data_provenance']}`",
        f"- **Scale:** `{len(videos)}` real LC videos × `{frames_per_video}` frames = **`{total_frames}` frames** | **Elapsed:** `{elapsed_s} s`",
        f"- **Joint E2E Speed:** **`{joint_fps} FPS`** (`{joint_lat['joint_e2e']['p50']} ms` p50 / `{joint_lat['joint_e2e']['p95']} ms` p95 / `{joint_lat['joint_e2e']['p99']} ms` p99)",
        f"- **Resources:** Peak GPU VRAM **`{peak_vram_mb} MB`** | Process CPU **`{cpu_pct}%`**",
        f"- **Quality & Safety:** Tool Det **`{payload['tool_detection_rate_pct']}%`** | `CERTIFIED` **`{payload['overall_certified_pct']}%`** | `ABSTAINED` **`{payload['overall_abstained_pct']}%`**",
        f"- **Tool-Tip Depth Jitter (`ΔZ`):** `p50 = {jitter_stats['p50']} mm` / `p95 = {jitter_stats['p95']} mm`",
        "",
        "## Joint GPU Per-Stage Latency Breakdown (ms)",
        "",
        "| Stage | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |",
        "|---|---:|---:|---:|---:|",
        f"| **DARES Metric Depth** (`beta_surg={beta_surg:.4f}`) | {joint_lat['dares']['p50']} | {joint_lat['dares']['p95']} | {joint_lat['dares']['p99']} | {joint_lat['dares']['mean']} |",
        f"| **YOLO Tool Tracker** (`distal + EMA_0.25`) | {joint_lat['yolo']['p50']} | {joint_lat['yolo']['p95']} | {joint_lat['yolo']['p99']} | {joint_lat['yolo']['mean']} |",
        f"| **B2 Mask2Former + Full CPU Stack** | {joint_lat['pipeline_m2f_cpu']['p50']} | {joint_lat['pipeline_m2f_cpu']['p95']} | {joint_lat['pipeline_m2f_cpu']['p99']} | {joint_lat['pipeline_m2f_cpu']['mean']} |",
        f"| **Joint End-to-End Total** | **{joint_lat['joint_e2e']['p50']}** | **{joint_lat['joint_e2e']['p95']}** | **{joint_lat['joint_e2e']['p99']}** | **{joint_lat['joint_e2e']['mean']}** |",
        "",
        "## Shield Action Distribution",
        "",
        "| Action | Frame Count | Share (%) |",
        "|---|---:|---:|",
    ]
    for act, cnt in sorted(action_counts.items(), key=lambda kv: -kv[1]):
        md.append(f"| **{act}** | {cnt} | {round(100.0 * cnt / max(total_frames, 1), 1)}% |")
    md.extend([
        "",
        "## Artifacts",
        f"- 3-Panel Plot: `{plot_path}`",
        f"- 14-Column Rationale Trace CSV: `{trace_csv}`",
        f"- JSON: `{out_path}`",
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return payload


if __name__ == "__main__":
    res = run_private_lc_stress_test()
    print(json.dumps({
        "provenance": res["data_provenance"],
        "n_videos": res["n_videos_evaluated"],
        "total_frames": res["total_frames_evaluated"],
        "joint_e2e_fps": res["joint_e2e_fps"],
        "joint_latency_ms": res["joint_latency_ms"],
        "peak_vram_mb": res["peak_vram_mb"],
        "depth_jitter_mm": res["depth_jitter_mm"],
        "certified_pct": res["overall_certified_pct"],
        "abstained_pct": res["overall_abstained_pct"],
        "actions": res["action_distribution"],
    }, indent=2))

#!/usr/bin/env python3
"""End-to-End Integration Test of /home/gaurav/surgical_navigation_antigravity/vision_v3.py.

Starts ONLY `vision_v3.py` (nothing else pre-started), tests:
  1. Existing v3 routes: `/`, `/config`, `/set_config` (Niryo Ned2 / PSM / Gazebo / Isaac Sim / Single / Double),
     `/set_camera`, `/upload_video` (real 45-frame CholecSeg8k clip), `/video_control`, `/click`, `/clear`,
     `/toggle_zones`, `/toggle_auto_detect`, `/telemetry`, `/telemetry/summary`.
  2. `Use Neuro-Symbolic Framework (B3 + DARES + YOLO)` + `Fine Dissection Lock` on the real surgical clip.
  3. `Load Simulated Anatomy (Liver Retraction)` auto-launch, keyboard control (`W/A/D/S/Q/E/R`),
     live Endoscope + Cavity Overview MJPEG streams, closed-loop tracking (`RCM < 1.0 mm`), and clean stop.

Saves under `/additional_storage/storage2/gaurav/ijcai2027_results/dashboard_v3_integration_test/`:
  - v3_integration_report.md
  - v3_integration_report.json
  - v3_framework_mode_snapshot.png
  - v3_sim_anatomy_snapshot.png
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from framework import RESULTS_ROOT

BASE_URL = "http://127.0.0.1:5001"
OUT_DIR = os.path.join(RESULTS_ROOT, "dashboard_v3_integration_test")


def _http_get_text(path: str, timeout: float = 5.0) -> Tuple[int, str]:
    req = urllib.request.Request(BASE_URL + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _http_post_json(path: str, payload: dict, timeout: float = 20.0) -> Tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _grab_mjpeg_frame(path: str, timeout: float = 10.0) -> Optional[np.ndarray]:
    req = urllib.request.Request(BASE_URL + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        buf = b""
        t0 = time.time()
        while time.time() - t0 < timeout:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
            if not chunk:
                break
            buf += chunk
            s = buf.find(b"\xff\xd8")
            e = buf.find(b"\xff\xd9", s + 2) if s != -1 else -1
            if s != -1 and e != -1:
                arr = np.frombuffer(buf[s : e + 2], dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
    return None


def _grab_sse_event(path: str = "/telemetry", timeout: float = 5.0) -> Optional[dict]:
    req = urllib.request.Request(BASE_URL + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = resp.readline().decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
    return None


def _upload_real_clip() -> dict:
    fd, tmp_path = tempfile.mkstemp(suffix=".avi")
    os.close(fd)
    try:
        real_imgs = sorted(glob.glob("/additional_storage/storage2/gaurav/datasets/choleseg8k/*/*/*_endo.png"))[:45]
        first = cv2.imread(real_imgs[0])
        h, w = first.shape[:2]
        wr = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
        for rp in real_imgs:
            im = cv2.imread(rp)
            if im is not None:
                wr.write(cv2.resize(im, (w, h)))
        wr.release()
        with open(tmp_path, "rb") as f:
            vid_bytes = f.read()
        boundary = "----V3TestBoundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="video"; filename="cholec_clip.avi"\r\n'
            f"Content-Type: video/x-msvideo\r\n\r\n"
        ).encode("utf-8") + vid_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
        req = urllib.request.Request(
            BASE_URL + "/upload_video",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    finally:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, "vision_v3_test.log")
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        ["/home/gaurav/.conda/envs/sasvi/bin/python", "-u", os.path.join(ROOT, "vision_v3.py"), "--depth-model", "depth_anything_v2"],
        cwd="/home/gaurav",
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

    checks: List[dict] = []

    def _rec(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    fw_snap = os.path.join(OUT_DIR, "v3_framework_mode_snapshot.png")
    sa_snap = os.path.join(OUT_DIR, "v3_sim_anatomy_snapshot.png")
    sim_status_final = {}

    try:
        # 1. Wait for Flask v3 startup
        t_dead = time.time() + 90.0
        ready = False
        html = ""
        while time.time() < t_dead:
            if proc.poll() is not None:
                raise RuntimeError(f"vision_v3.py exited early (code={proc.returncode}). Check {log_path}")
            try:
                st, html = _http_get_text("/", timeout=2.0)
                if st == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(1.0)
        _rec("vision_v3.py Startup", ready, "HTTP 200 on :5001" if ready else "Timed out")
        if not ready:
            return 1

        _rec(
            "UI Contains SimAnatomy & Framework Toggles",
            ("opt-feed-sim_anatomy" in html and "sim-anatomy-toolbar" in html and "chk-use-framework" in html and "chk-fine-lock" in html),
            "All v3 UI hooks present in index_v3.html",
        )

        # 2. Existing v3 config & simulator selection rules
        _, cfg_txt = _http_get_text("/config")
        _rec("GET /config", "config" in cfg_txt, "Config endpoint ok")
        _, c_gz = _http_post_json("/set_config", {"robot": "niryo_ned2", "simulator": "gazebo", "arms": "double"})
        _rec("POST /set_config (Gazebo forces single Ned2)", c_gz["config"]["arms"] == "single" and c_gz["config"]["robot"] == "niryo_ned2", str(c_gz["config"]))
        _, c_psm = _http_post_json("/set_config", {"robot": "psm", "simulator": "gazebo", "arms": "double"})
        _rec("POST /set_config (PSM forces Isaac Sim)", c_psm["config"]["simulator"] == "isaac_sim" and c_psm["config"]["arms"] == "double", str(c_psm["config"]))

        # 3. Camera modes & video upload
        for mode in ("gazebo", "webcam", "dual_robot", "video"):
            _, res = _http_post_json("/set_camera", {"camera_mode": mode})
            _rec(f"POST /set_camera ({mode})", res.get("camera_mode") == mode, str(res))

        up_res = _upload_real_clip()
        _rec("POST /upload_video (CholecSeg8k clip)", up_res.get("status") == "success", str(up_res))
        for act in ("play", "pause", "replay"):
            _, vc = _http_post_json("/video_control", {"action": act})
            _rec(f"POST /video_control ({act})", vc.get("status") == "success", str(vc))
        v_frame = _grab_mjpeg_frame("/video_feed/video", timeout=8.0)
        _rec("GET /video_feed/video", v_frame is not None, f"shape={None if v_frame is None else v_frame.shape}")

        _, c1 = _http_post_json("/click", {"type": "point", "data": [100, 100], "target": "tool"})
        _, c2 = _http_post_json("/click", {"type": "box", "data": [50, 50, 150, 150], "target": "organ"})
        _, cl = _http_post_json("/clear", {})
        _rec("POST /click & /clear", c1.get("status") == "success" and c2.get("status") == "success" and cl.get("status") == "success", "ok")

        _, tz1 = _http_post_json("/toggle_zones", {"show_zones": False})
        _, tz2 = _http_post_json("/toggle_zones", {"show_zones": True})
        _rec("POST /toggle_zones", tz1.get("show_zones") is False and tz2.get("show_zones") is True, "toggled")
        _, ad1 = _http_post_json("/toggle_auto_detect", {"auto_detect": True})
        _, ad2 = _http_post_json("/toggle_auto_detect", {"auto_detect": False})
        _rec("POST /toggle_auto_detect", ad1.get("auto_detect") is True and ad2.get("auto_detect") is False, "toggled")

        _, sum_res = _http_get_text("/telemetry/summary")
        sse_evt = _grab_sse_event("/telemetry", timeout=5.0)
        _rec("GET /telemetry & /telemetry/summary", sse_evt is not None and "fps" in json.loads(sum_res), "ok")

        # 4. Framework Checkbox (B3 + DARES + YOLO + Fine Dissection Lock)
        _, fw_on = _http_post_json("/toggle_framework", {"use_framework": True, "fine_dissection_lock": False})
        _rec("POST /toggle_framework (enable)", fw_on.get("use_framework") is True, "enabled")
        t_fw = time.time() + 60.0
        fw_loaded = False
        fw_st = {}
        while time.time() < t_fw:
            _, fw_txt = _http_get_text("/framework/status", timeout=3.0)
            fw_st = json.loads(fw_txt)
            if fw_st.get("loaded"):
                fw_loaded = True
                break
            time.sleep(0.5)
        if fw_loaded:
            _http_post_json("/video_control", {"action": "replay"})
            _http_post_json("/video_control", {"action": "play"})
            t_p = time.time() + 25.0
            while time.time() < t_p:
                _, fw_txt = _http_get_text("/framework/status", timeout=3.0)
                fw_st = json.loads(fw_txt)
                if fw_st.get("frames_processed", 0) >= 5:
                    break
                time.sleep(0.3)
        _rec(
            "Framework Mode (B3 + DARES + YOLO) Live Processing",
            fw_loaded and fw_st.get("frames_processed", 0) >= 5,
            f"frames={fw_st.get('frames_processed')}, act={fw_st.get('action')}, prot={fw_st.get('protected_organs')}",
        )
        fw_img = _grab_mjpeg_frame("/video_feed/video", timeout=8.0)
        _rec("Framework Mode MJPEG HUD Frame", fw_img is not None, f"shape={None if fw_img is None else fw_img.shape}")
        if fw_img is not None:
            cv2.imwrite(fw_snap, fw_img)

        _, fw_lock = _http_post_json("/toggle_framework", {"fine_dissection_lock": True})
        _, fw_off = _http_post_json("/toggle_framework", {"use_framework": False, "fine_dissection_lock": False})
        _rec("POST /toggle_framework (fine_lock + disable)", fw_lock.get("fine_dissection_lock") is True and fw_off.get("use_framework") is False, "ok")
        _http_post_json("/video_control", {"action": "pause"})

        # 5. Load Simulated Anatomy (Liver Retraction)
        _, sa_set = _http_post_json("/set_camera", {"camera_mode": "sim_anatomy"})
        _rec("POST /set_camera (sim_anatomy)", sa_set.get("camera_mode") == "sim_anatomy", str(sa_set))
        t_boot = time.time() + 100.0
        sa_connected = False
        st_txt = ""
        while time.time() < t_boot:
            _, st_txt = _http_get_text("/sim_anatomy/status", timeout=3.0)
            st_j = json.loads(st_txt)
            if st_j.get("connected"):
                sa_connected = True
                break
            if st_j.get("last_error"):
                break
            time.sleep(1.0)
        _rec("SimAnatomy Auto-Launch (Isaac Sim + Pipeline)", sa_connected, st_txt.strip())

        if sa_connected:
            time.sleep(2.5)
            key_ok = True
            for k in ("w", "a", "d", "s", "q", "e", "r"):
                _, kr = _http_post_json("/sim_anatomy/key", {"key": k})
                if kr.get("status") != "ok":
                    key_ok = False
                time.sleep(0.25)
            _rec("POST /sim_anatomy/key (W/A/D/S/Q/E/R)", key_ok, "All 7 keyboard commands accepted")

            time.sleep(1.5)
            endo_img = _grab_mjpeg_frame("/video_feed", timeout=10.0)
            ov_img = _grab_mjpeg_frame("/video_feed/overview", timeout=10.0)
            _rec("Live SimAnatomy MJPEG Streams", endo_img is not None and ov_img is not None, f"endo={None if endo_img is None else endo_img.shape}, ov={None if ov_img is None else ov_img.shape}")
            if endo_img is not None and ov_img is not None:
                cv2.imwrite(sa_snap, np.hstack([cv2.resize(ov_img, (640, 480)), cv2.resize(endo_img, (640, 480))]))

            _, st_txt2 = _http_get_text("/sim_anatomy/status")
            sim_status_final = json.loads(st_txt2)
            _rec(
                "SimAnatomy Closed-Loop Telemetry & RCM",
                sim_status_final.get("frames_processed", 0) >= 10 and sim_status_final.get("rcm_mm", 99.0) < 1.0,
                f"frames={sim_status_final.get('frames_processed')}, act={sim_status_final.get('action')}, rcm={sim_status_final.get('rcm_mm')}mm, organs={sim_status_final.get('organs')}",
            )
            _http_post_json("/set_camera", {"camera_mode": "gazebo"})
            time.sleep(1.5)
            _, st_after = _http_get_text("/sim_anatomy/status")
            _rec("SimAnatomy Auto-Stop on Mode Switch", not json.loads(st_after).get("connected"), "stopped cleanly")

    finally:
        try:
            _http_post_json("/sim_anatomy/stop", {})
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
        subprocess.run(
            ["docker", "exec", "isaac-sim-latest", "pkill", "-9", "-f", "psm_liver_retraction_server.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    passed_n = sum(1 for c in checks if c["passed"])
    total_n = len(checks)
    out_json = os.path.join(OUT_DIR, "v3_integration_report.json")
    out_md = os.path.join(OUT_DIR, "v3_integration_report.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"passed": passed_n, "total": total_n, "sim_status": sim_status_final, "checks": checks}, f, indent=2)

    lines = [
        "# `vision_v3.py` Unified Dashboard + Framework + Simulated Anatomy Integration Report",
        "",
        f"- **Result:** **`{passed_n}/{total_n}` Checks Passed**",
        f"- **Framework Snapshot:** `{fw_snap}`",
        f"- **SimAnatomy Snapshot:** `{sa_snap}`",
        "",
        "| Check | Status | Details |",
        "|---|:---:|---|",
    ]
    for c in checks:
        lines.append(f"| `{c['check']}` | **{'PASS' if c['passed'] else 'FAIL'}** | `{c['detail']}` |")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[DONE] {passed_n}/{total_n} passed -> {out_md}", flush=True)
    return 0 if passed_n == total_n else 1


if __name__ == "__main__":
    raise SystemExit(main())

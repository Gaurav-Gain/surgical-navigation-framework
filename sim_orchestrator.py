#!/usr/bin/env python3
"""
Backend Simulator & Task Orchestrator for Surgical Navigation v3.

Manages Docker subprocesses in:
  - 'isaac-sim'      (conda env: robotic_surgery, DISPLAY=:1)
  - 'ned2_sim_new' (ROS Noetic + MoveIt + Gazebo + web_video_server)

Starts completely idle on boot; launches/stops simulators and task controllers
on demand from the v3 dashboard so only one simulator stack runs at a time.
"""

import json
import socket
import subprocess
import threading
import time
from collections import deque

import os

ISAAC_CONTAINER = os.environ.get("ISAAC_CONTAINER", "isaac-sim-latest")
GAZEBO_CONTAINER = os.environ.get("GAZEBO_CONTAINER", "ned2_sim_new")

ISAAC_PYTHON = "/workspace/arena/.venv/bin/python"
ISAAC_BASE = (
    "/workspace/i4h-workflows/workflows/robotic_surgery/scripts/simulation/"
    "scripts/environments/state_machine/robot_control_antigravity"
)
GAZEBO_BASE = "/root/ned2_ws/robot_control_antigravity"
ROS_SETUP = "source /opt/ros/noetic/setup.bash && source /root/ned2_ws/devel/setup.bash"

UDP_HOST = "127.0.0.1"
UDP_PORT_IMITATION = 5006
UDP_PORT_IBVS = 5007
UDP_PORT_R1_RPC = 5012


class SimOrchestrator:
    def __init__(self):
        self._lock = threading.Lock()
        self.status = "stopped"  # "stopped" | "starting" | "running" | "error"
        self.message = "Idle — select setup and click Launch Simulator"
        self.active_stack = None  # {"robot": ..., "simulator": ..., "arms": ...}
        self.active_tasks = {"imitation": False, "tracking": False}
        self._sim_procs = []
        self._task_procs = {"imitation": None, "tracking": None}
        self._logs = deque(maxlen=60)
        self._launch_seq = 0
        self._gz_host_cache = "127.0.0.1"
        self._gz_host_cache_ts = 0.0

    def _log(self, line: str):
        line = line.rstrip()
        if line:
            self._logs.append(line)

    def _stream_output(self, proc: subprocess.Popen, prefix: str):
        if proc.stdout is None:
            return
        try:
            for raw in iter(proc.stdout.readline, ""):
                if not raw:
                    break
                self._log(f"[{prefix}] {raw.rstrip()}")
        except Exception:
            pass

    def _spawn(self, cmd_list, prefix: str) -> subprocess.Popen:
        proc = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._stream_output, args=(proc, prefix), daemon=True).start()
        return proc

    @staticmethod
    def _is_port_open(host: str, port: int, timeout=0.2) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def get_gazebo_host(self) -> str:
        """Resolve Gazebo container IP (bridge network) or 127.0.0.1 if host-mapped (5s TTL cache)."""
        now = time.time()
        if now - self._gz_host_cache_ts < 5.0:
            return self._gz_host_cache
        resolved = "127.0.0.1"
        if not self._is_port_open("127.0.0.1", 8080, timeout=0.1):
            try:
                net_mode = subprocess.check_output(
                    ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", GAZEBO_CONTAINER],
                    text=True, timeout=2.0, stderr=subprocess.DEVNULL
                ).strip()
                if net_mode != "host":
                    ip = subprocess.check_output(
                        ["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", GAZEBO_CONTAINER],
                        text=True, timeout=2.0, stderr=subprocess.DEVNULL
                    ).strip()
                    if ip:
                        resolved = ip
            except Exception:
                pass
        self._gz_host_cache = resolved
        self._gz_host_cache_ts = now
        return resolved

    def _send_udp(self, port: int, payload: bytes):
        targets = [UDP_HOST]
        with self._lock:
            is_gazebo = (self.active_stack is not None and self.active_stack.get("simulator") == "gazebo")
        if is_gazebo:
            gz_host = self.get_gazebo_host()
            if gz_host not in targets:
                targets.append(gz_host)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for host in targets:
                try:
                    sock.sendto(payload, (host, port))
                except OSError:
                    pass
        finally:
            sock.close()

    @staticmethod
    def _ping_isaac_r1(timeout=0.5) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        try:
            sock.sendto(json.dumps({"command": "PING"}).encode("utf-8"), (UDP_HOST, UDP_PORT_R1_RPC))
            data, _ = sock.recvfrom(4096)
            resp = json.loads(data.decode("utf-8"))
            return resp.get("status") == "connected"
        except Exception:
            return False
        finally:
            sock.close()

    def _terminate_proc(self, proc: subprocess.Popen | None):
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _pkill_container(self, container: str, pattern: str, force: bool = True):
        try:
            subprocess.run(
                ["docker", "exec", container, "pkill", "-f", pattern],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            if force:
                time.sleep(0.3)
                subprocess.run(
                    ["docker", "exec", container, "pkill", "-9", "-f", pattern],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                )
        except Exception:
            pass

    def stop_task(self, task_name: str):
        if task_name not in ("imitation", "tracking"):
            return {"status": "error", "message": f"Unknown task: {task_name}"}

        port = UDP_PORT_IMITATION if task_name == "imitation" else UDP_PORT_IBVS
        self._send_udp(port, b"STOP_ROBOT")

        with self._lock:
            proc = self._task_procs.get(task_name)
            self._task_procs[task_name] = None
            self.active_tasks[task_name] = False

        self._terminate_proc(proc)
        if task_name == "imitation":
            self._pkill_container(ISAAC_CONTAINER, "psm_imitation.py|niryo_imitation.py")
            self._pkill_container(GAZEBO_CONTAINER, "imitation_new.py")
        else:
            self._pkill_container(ISAAC_CONTAINER, "psm_ibvs.py|niryo_ibvs.py")
            self._pkill_container(GAZEBO_CONTAINER, "ibvs_rcm.py")

        self._log(f"[ORCH] Stopped task '{task_name}'.")
        return {"status": "stopped", "task": task_name}

    def stop_all(self):
        with self._lock:
            self._launch_seq += 1

        self._send_udp(UDP_PORT_IMITATION, b"STOP_ROBOT")
        self._send_udp(UDP_PORT_IBVS, b"STOP_ROBOT")

        with self._lock:
            task_procs = list(self._task_procs.values())
            self._task_procs = {"imitation": None, "tracking": None}
            self.active_tasks = {"imitation": False, "tracking": False}
            sim_procs = list(self._sim_procs)
            self._sim_procs = []

        for p in task_procs + sim_procs:
            self._terminate_proc(p)

        # Guarantee clean container state (zero orphaned processes)
        self._pkill_container(ISAAC_CONTAINER, "psm_server.py|psm_liver_retraction_server.py|psm_imitation.py|psm_ibvs.py|niryo_auto_server.py|niryo_imitation.py|niryo_ibvs.py")
        self._pkill_container(GAZEBO_CONTAINER, "ibvs_rcm.py|imitation_new.py|web_video_server|move_group|desktop_gazebo_simulation|gzserver|gzclient")

        with self._lock:
            self.status = "stopped"
            self.active_stack = None
            self.message = "Idle — select setup and click Launch Simulator"
        self._log("[ORCH] All simulators and controllers stopped.")

    def launch_simulator(self, robot: str, simulator: str, arms: str):
        self.stop_all()
        with self._lock:
            self._launch_seq += 1
            seq = self._launch_seq
            self.status = "starting"
            self.active_stack = {"robot": robot, "simulator": simulator, "arms": arms}
            self.message = f"Starting {robot} in {simulator} ({arms} arm)..."
            self._logs.clear()

        self._log(f"[ORCH] Launching {robot} / {simulator} / {arms}...")
        threading.Thread(
            target=self._launch_worker,
            args=(seq, robot, simulator, arms),
            daemon=True,
        ).start()
        return self.get_state()

    def _launch_worker(self, seq: int, robot: str, simulator: str, arms: str):
        try:
            if simulator == "gazebo":
                self._launch_gazebo(seq)
            elif robot == "psm_liver" or simulator == "isaac_liver":
                self._launch_isaac(seq, f"{ISAAC_BASE}/psm/psm_liver_retraction_server.py", arms, "PSM-LIVER")
            elif robot == "psm":
                self._launch_isaac(seq, f"{ISAAC_BASE}/psm/psm_server.py", arms, "PSM")
            else:
                self._launch_isaac(seq, f"{ISAAC_BASE}/niryo_ned2/niryo_auto_server.py", arms, "NIRYO")
        except Exception as exc:
            with self._lock:
                if self._launch_seq == seq:
                    self.status = "error"
                    self.message = f"Launch failed: {exc}"
            self._log(f"[ORCH ERROR] {exc}")

    def _ensure_container_running(self, container: str):
        try:
            state = subprocess.check_output(
                ["docker", "inspect", "-f", "{{.State.Running}}", container],
                text=True, timeout=3.0, stderr=subprocess.DEVNULL
            ).strip()
            if state != "true":
                self._log(f"[ORCH] Starting Docker container '{container}'...")
                subprocess.run(["docker", "start", container], check=True, timeout=15.0)
        except Exception as exc:
            self._log(f"[ORCH WARN] Could not verify/start '{container}': {exc}")

    def _launch_isaac(self, seq: int, script_path: str, arms: str, tag: str):
        self._ensure_container_running(ISAAC_CONTAINER)
        cmd = [
            "docker", "exec", "-e", "DISPLAY=:1", ISAAC_CONTAINER,
            ISAAC_PYTHON, "-u", script_path, "--arms", arms
        ]
        proc = self._spawn(cmd, f"ISAAC-{tag}")
        with self._lock:
            if self._launch_seq != seq:
                self._terminate_proc(proc)
                return
            self._sim_procs.append(proc)

        deadline = time.time() + 90.0
        while time.time() < deadline:
            with self._lock:
                if self._launch_seq != seq:
                    return
            if proc.poll() is not None:
                raise RuntimeError(f"{tag} server exited early with code {proc.returncode}")
            if self._ping_isaac_r1(timeout=0.5):
                with self._lock:
                    if self._launch_seq == seq:
                        self.status = "running"
                        self.message = f"Running: {tag} ({arms} arm) in Isaac Sim"
                self._log(f"[ORCH] Isaac Sim {tag} server ready on UDP 5012/5013.")
                return
            time.sleep(1.5)

        raise RuntimeError(f"Timed out waiting for Isaac Sim {tag} server (90s)")

    def _launch_gazebo(self, seq: int):
        self._ensure_container_running(GAZEBO_CONTAINER)
        p1 = self._spawn(
            ["docker", "exec", GAZEBO_CONTAINER, "bash", "-c",
             f"{ROS_SETUP} && roslaunch niryo_robot_bringup desktop_gazebo_simulation.launch"],
            "GAZEBO-SIM",
        )
        with self._lock:
            if self._launch_seq != seq:
                self._terminate_proc(p1)
                return
            self._sim_procs.append(p1)

        time.sleep(6.0)
        with self._lock:
            if self._launch_seq != seq:
                return

        p2 = self._spawn(
            ["docker", "exec", GAZEBO_CONTAINER, "bash", "-c",
             f"{ROS_SETUP} && roslaunch niryo_moveit_config_standalone move_group.launch"],
            "GAZEBO-MOVEIT",
        )
        p3 = self._spawn(
            ["docker", "exec", GAZEBO_CONTAINER, "bash", "-c",
             f"{ROS_SETUP} && rosrun web_video_server web_video_server"],
            "GAZEBO-VID",
        )
        with self._lock:
            self._sim_procs.extend([p2, p3])

        time.sleep(4.0)
        with self._lock:
            if self._launch_seq != seq:
                return

        subprocess.run(
            ["docker", "exec", GAZEBO_CONTAINER, "bash", "-c",
             f"{ROS_SETUP} && rosrun gazebo_ros spawn_model -file /root/ned2_ws/objects/pen_morelength.urdf -urdf -model target_pen_original -x 0.3 -y 0.0 -z 0.4"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        )

        gazebo_host = self.get_gazebo_host()
        self._log(f"[ORCH] Waiting for Gazebo web_video_server at {gazebo_host}:8080...")
        deadline = time.time() + 45.0
        while time.time() < deadline:
            with self._lock:
                if self._launch_seq != seq:
                    return
            if self._is_port_open("127.0.0.1", 8080, timeout=0.2) or self._is_port_open(gazebo_host, 8080, timeout=0.2):
                with self._lock:
                    if self._launch_seq == seq:
                        self.status = "running"
                        self.message = f"Running: Niryo Ned2 (single arm) in Gazebo ({gazebo_host}:8080)"
                self._log(f"[ORCH] Gazebo + MoveIt + web_video_server ready at {gazebo_host}:8080.")
                return
            time.sleep(1.0)

        raise RuntimeError(f"Timed out waiting for Gazebo web_video_server on {gazebo_host}:8080")

    def start_task(self, task_name: str):
        if task_name not in ("imitation", "tracking"):
            return {"status": "error", "message": f"Unknown task: {task_name}"}

        with self._lock:
            if self.status != "running" or self.active_stack is None:
                return {"status": "error", "message": "Launch a simulator first before starting tasks."}
            stack = dict(self.active_stack)

        # Single-arm mode: mutually exclusive tasks
        if stack["arms"] == "single":
            other = "tracking" if task_name == "imitation" else "imitation"
            if self.active_tasks.get(other):
                self.stop_task(other)

        with self._lock:
            proc = self._task_procs.get(task_name)
            already_running = (proc is not None and proc.poll() is None)

        if not already_running:
            if task_name == "imitation":
                self._pkill_container(ISAAC_CONTAINER, "psm_imitation.py|niryo_imitation.py")
                self._pkill_container(GAZEBO_CONTAINER, "imitation_new.py")
            else:
                self._pkill_container(ISAAC_CONTAINER, "psm_ibvs.py|niryo_ibvs.py")
                self._pkill_container(GAZEBO_CONTAINER, "ibvs_rcm.py")

            if stack["simulator"] == "gazebo":
                script = f"{GAZEBO_BASE}/{'imitation_new.py' if task_name == 'imitation' else 'ibvs_rcm.py'}"
                cmd = ["docker", "exec", GAZEBO_CONTAINER, "bash", "-c", f"{ROS_SETUP} && python3 -u {script}"]
            elif stack["robot"] in ("psm", "psm_liver") or stack["simulator"] == "isaac_liver":
                script = f"{ISAAC_BASE}/psm/{'psm_imitation.py' if task_name == 'imitation' else 'psm_ibvs.py'}"
                cmd = ["docker", "exec", ISAAC_CONTAINER, ISAAC_PYTHON, "-u", script]
            else:
                script = f"{ISAAC_BASE}/niryo_ned2/{'niryo_imitation.py' if task_name == 'imitation' else 'niryo_ibvs.py'}"
                cmd = ["docker", "exec", ISAAC_CONTAINER, ISAAC_PYTHON, "-u", script]

            new_proc = self._spawn(cmd, f"TASK-{task_name.upper()}")
            with self._lock:
                self._task_procs[task_name] = new_proc
            # Give client script time to connect to server, home, and bind UDP control port
            time.sleep(2.2)

            if new_proc.poll() is not None:
                with self._lock:
                    self._task_procs[task_name] = None
                    self.active_tasks[task_name] = False
                msg = f"Task '{task_name}' exited early (code {new_proc.returncode})"
                self._log(f"[ORCH ERROR] {msg}")
                return {"status": "error", "message": msg}

        if task_name == "imitation":
            self._send_udp(UDP_PORT_IMITATION, b"START_IMITATION")
        else:
            self._send_udp(UDP_PORT_IBVS, b"START_IBVS")

        with self._lock:
            self.active_tasks[task_name] = True
        self._log(f"[ORCH] Started task '{task_name}' for {stack['robot']} ({stack['simulator']}).")
        return {"status": "started", "task": task_name, "active_tasks": dict(self.active_tasks)}

    def set_arms_live(self, arms: str) -> dict:
        """Switch single <-> double arm live inside a running Isaac Sim session."""
        if arms not in ("single", "double"):
            return {"status": "error", "live_switched": False}
        with self._lock:
            if self.status != "running" or not self.active_stack or self.active_stack.get("simulator") not in ("isaac_sim", "isaac_liver"):
                return {"status": "ignored", "live_switched": False}
            robot = self.active_stack.get("robot", "psm")
            tag = "PSM" if robot in ("psm", "psm_liver") else "NIRYO"

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.5)
        try:
            sock.sendto(json.dumps({"command": "SET_ARMS", "arms": arms}).encode("utf-8"), (UDP_HOST, UDP_PORT_R1_RPC))
            data, _ = sock.recvfrom(4096)
            resp = json.loads(data.decode("utf-8"))
            if resp.get("status") == "ok":
                with self._lock:
                    if self.active_stack:
                        self.active_stack["arms"] = arms
                    self.message = f"Running: {tag} ({arms} arm) in Isaac Sim"
                self._log(f"[ORCH] Live switched {tag} arms mode -> {arms}")
                return {"status": "ok", "live_switched": True}
            return {"status": "error", "live_switched": False, "message": resp.get("message", "")}
        except Exception as exc:
            return {"status": "error", "live_switched": False, "message": str(exc)}
        finally:
            sock.close()

    def get_state(self) -> dict:
        with self._lock:
            return {
                "sim_status": self.status,
                "sim_message": self.message,
                "active_stack": dict(self.active_stack) if self.active_stack else None,
                "active_tasks": dict(self.active_tasks),
                "backend_logs": list(self._logs),
                "gazebo_host": self.get_gazebo_host(),
            }

import csv
import json
import socket
import threading
import os
from datetime import datetime
from config import CSV_PATH, CSV_DIR, UDP_HOST, UDP_DESTINATIONS

os.makedirs(CSV_DIR, exist_ok=True)

class IOManager:
    def __init__(self):
        # CSV Setup
        self.csv_file = open(CSV_PATH, "a", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_lock = threading.Lock()
        
        # UDP Setup
        self.udp_sock_data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock_ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def log_trajectory(self, frame_counter, is_detected, t_x, t_y, b_area):
        with self.csv_lock:
            self.csv_writer.writerow([
                frame_counter, is_detected, t_x, t_y, b_area, 
                datetime.now().strftime("%H:%M:%S.%f")[:-3]
            ])
            if frame_counter % 30 == 0:
                self.csv_file.flush()

    def reset_csv(self):
        with self.csv_lock:
            self.csv_file.seek(0)
            self.csv_file.truncate()
            self.csv_writer.writerow(["frame", "detected", "tip_x", "tip_y", "bbox_area", "timestamp"])
            self.csv_file.flush()

    def broadcast_telemetry(self, payload):
        try:
            payload_bytes = json.dumps(payload).encode()
            for port in UDP_DESTINATIONS:
                self.udp_sock_data.sendto(payload_bytes, (UDP_HOST, port))
        except OSError:
            pass

    def send_control_signal(self, message: bytes, port: int):
        try:
            self.udp_sock_ctrl.sendto(message, (UDP_HOST, port))
        except OSError as e:
            print(f"Network Socket Exception: {e}")

    def close(self):
        with self.csv_lock:
            try:
                self.csv_file.flush()
                self.csv_file.close()
            except Exception:
                pass
        for s in (self.udp_sock_data, self.udp_sock_ctrl):
            try:
                s.close()
            except Exception:
                pass
            
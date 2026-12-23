"""T16: PHI-Free 14-Column Rationale Trace CSV Logger (`audit_logger.py`).

Exact IJCAI 2027 PHI-free hospital QA & M&M audit schema (14 columns):
  1. timestamp_ms
  2. frame_id
  3. tool_class
  4. active_rule_ids
  5. protected_organs
  6. min_margin_px
  7. q_seg
  8. q_z
  9. crc_lambda_score
 10. status_tag
 11. oar_alert_tier
 12. fine_dissection_lock
 13. rcm_error_mm
 14. twist_scale
"""

from __future__ import annotations

import csv
import os
import threading
import time
from typing import Iterable, Optional, Sequence

AUDIT_COLUMNS = [
    "timestamp_ms",
    "frame_id",
    "tool_class",
    "active_rule_ids",
    "protected_organs",
    "min_margin_px",
    "q_seg",
    "q_z",
    "crc_lambda_score",
    "status_tag",
    "oar_alert_tier",
    "fine_dissection_lock",
    "rcm_error_mm",
    "twist_scale",
]


class RationaleAuditLogger:
    """Thread-safe 14-column PHI-free CSV logger for clinical M&M auditability."""

    def __init__(self, csv_path: str, flush_every: int = 20) -> None:
        self.csv_path = os.path.abspath(csv_path)
        self.flush_every = max(1, int(flush_every))
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self._lock = threading.Lock()
        self._count = 0
        self._fh = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=AUDIT_COLUMNS)
        self._writer.writeheader()
        self._fh.flush()

    def log_frame(
        self,
        frame_id: int,
        tool_class: str,
        active_rule_ids: Sequence[str],
        protected_organs: Sequence[str],
        min_margin_px: float,
        q_seg: float,
        q_z: float,
        crc_lambda_score: float,
        status_tag: str,
        oar_alert_tier: str,
        fine_dissection_lock: bool,
        rcm_error_mm: float,
        twist_scale: float,
        timestamp_ms: Optional[int] = None,
    ) -> dict:
        row = {
            "timestamp_ms": int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms),
            "frame_id": int(frame_id),
            "tool_class": str(tool_class),
            "active_rule_ids": "|".join(active_rule_ids) if active_rule_ids else "NONE",
            "protected_organs": "|".join(protected_organs) if protected_organs else "NONE",
            "min_margin_px": round(float(min_margin_px), 3),
            "q_seg": round(float(q_seg), 6),
            "q_z": round(float(q_z), 5),
            "crc_lambda_score": round(float(crc_lambda_score), 5),
            "status_tag": str(status_tag),
            "oar_alert_tier": str(oar_alert_tier),
            "fine_dissection_lock": bool(fine_dissection_lock),
            "rcm_error_mm": round(float(rcm_error_mm), 4),
            "twist_scale": round(float(twist_scale), 5),
        }
        with self._lock:
            self._writer.writerow(row)
            self._count += 1
            if self._count % self.flush_every == 0:
                self._fh.flush()
        return row

    @property
    def row_count(self) -> int:
        return self._count

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()

    def __enter__(self) -> "RationaleAuditLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

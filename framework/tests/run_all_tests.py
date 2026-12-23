#!/usr/bin/env python3
"""Master test runner executing independent, integration, and E2E tests for all 16 components."""

from __future__ import annotations

import json
import os
import sys
import time
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    start = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=os.path.join(ROOT, "framework", "components"),
        pattern="test_*.py",
        top_level_dir=ROOT,
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed_s = round(time.perf_counter() - start, 3)

    summary = {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "passed": result.wasSuccessful(),
        "elapsed_s": elapsed_s,
    }
    out_path = "/additional_storage/storage2/gaurav/ijcai2027_results/test_suite_summary.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[TEST SUMMARY] {json.dumps(summary)}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

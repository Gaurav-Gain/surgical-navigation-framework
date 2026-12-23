"""Modular Neuro-Symbolic Conformal Surgical Navigation Framework (IJCAI 2027)."""

import os

__version__ = "2.0.0"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_ROOT = os.environ.get("SURGICAL_NAV_RESULTS", os.path.join(_REPO_ROOT, "results"))

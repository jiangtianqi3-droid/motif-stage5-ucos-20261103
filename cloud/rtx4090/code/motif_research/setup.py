"""Migration shim for the historical incident_api.check() ROOT import.
The original checkout has no setup.py; runtime kernels are unchanged.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent

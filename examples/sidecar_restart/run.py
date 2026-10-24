"""Strict Sidecar schedule with checkpoint resume; uses the small distance example.

PYTHONPATH=src python examples/sidecar_restart/run.py --steps 40
PYTHONPATH=src python examples/sidecar_restart/run.py --steps 80

The second command constructs a fresh Context and restores MD and Sidecar state.
This demonstrates a clean extension; fault-injection tests cover crash recovery separately.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"harmonic_distance"))
from run import main


if __name__ == "__main__":
    main(sidecar=True)

"""Compatibility entry point for the explorer's original build command."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sites"))
from build import main

if __name__ == "__main__":
    main(default_output=ROOT / "build/explorer.html")

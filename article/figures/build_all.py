#!/usr/bin/env python3
"""Rebuild every figure of the article from its own committed data.

    python article/figures/build_all.py            # all figures
    python article/figures/build_all.py fig2 toc   # only those whose folder name starts so

Each figure folder is self-contained: make_*.py reads only its ./data/*.csv and
writes <folder>.pdf (vector, fonts embedded) and <folder>.png (600 dpi). The
prepare_data.py scripts that refresh the CSV files from raw results are NOT run
here; see README.md.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = ["fig1_architecture", "fig2_speed_agreement", "fig3_mos2_screening",
        "fig4_mg4c60_production", "fig5_mg4c60_wigner", "toc_graphic"]


def main(argv):
    want = [f for f in FIGS if not argv or any(f.startswith(a) for a in argv)]
    if not want:
        sys.exit(f"no figure matches {argv}; choose from {FIGS}")
    failed = []
    for name in want:
        script = next((HERE / name).glob("make_*.py"))
        print(f"== {name}: {script.name}", flush=True)
        r = subprocess.run([sys.executable, str(script)], cwd=script.parent)
        if r.returncode:
            failed.append(name)
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}")
    print(f"built {len(want)} figure(s)")


if __name__ == "__main__":
    main(sys.argv[1:])

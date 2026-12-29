"""Run the full reproducible experiment and figure pipeline end-to-end.

Usage:
    python run_all.py            # Run scripts 01 through 07 sequentially
    python run_all.py --from 5   # Resume from script 05 through 07
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ("01", "Data integrity audit", PROJECT_ROOT / "src" / "01_data_audit.py"),
    ("02", "Exploratory data analysis", PROJECT_ROOT / "src" / "02_eda_visuals.py"),
    ("03", "Outlier and VIF diagnostics", PROJECT_ROOT / "src" / "03_outliers_and_vif.py"),
    ("04", "Literature experiments (RQ1-RQ4 random & baseline)", PROJECT_ROOT / "src" / "04_autonomous_literature_experiments.py"),
    ("05", "24-pipeline tournament and 5-fold CV", PROJECT_ROOT / "src" / "05_modular_pipeline_tournament.py"),
    ("06", "Chronological CV, Duan smearing, RQ3/RQ4 pruning & derivatives", PROJECT_ROOT / "src" / "06_chronological_cv_and_pruning.py"),
    ("07", "Paper data figures (fig02-fig08, 300 DPI)", PROJECT_ROOT / "src" / "07_build_paper_figures.py"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all paper tables, summaries, and figures.")
    parser.add_argument(
        "--from",
        dest="start_stage",
        type=int,
        default=1,
        choices=range(1, len(SCRIPTS) + 1),
        help="Start execution at stage number (1-7). Default: 1.",
    )
    args = parser.parse_args()

    total_t0 = time.perf_counter()
    for idx, (code, label, script_path) in enumerate(SCRIPTS, start=1):
        if idx < args.start_stage:
            continue
        print(f"\n=== [{code}/07] {label}: {script_path.name} ===", flush=True)
        stage_t0 = time.perf_counter()
        subprocess.run([sys.executable, "-u", str(script_path)], cwd=str(PROJECT_ROOT), check=True)
        elapsed = time.perf_counter() - stage_t0
        print(f"--- Finished [{code}/07] in {elapsed:.1f}s ---", flush=True)

    total_elapsed = time.perf_counter() - total_t0
    print(f"\nAll selected stages finished cleanly in {total_elapsed:.1f}s.")


if __name__ == "__main__":
    main()

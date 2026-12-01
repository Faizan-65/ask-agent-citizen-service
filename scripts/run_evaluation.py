#!/usr/bin/env python3
"""Run the V1/V2/V3 evaluation (thin CLI wrapper around evaluation.evaluate).

    python scripts/run_evaluation.py                     # all three versions
    python scripts/run_evaluation.py --versions v2,v3    # subset
    python scripts/run_evaluation.py --run-id run_XXXX --resume
    python scripts/run_evaluation.py --limit 5           # quick test
    python scripts/run_evaluation.py --no-judge          # save quota
"""
import sys
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from evaluation.evaluate import main

if __name__ == "__main__":
    sys.exit(main())

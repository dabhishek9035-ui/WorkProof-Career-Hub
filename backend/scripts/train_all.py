"""Train every ML model and write metrics. Run from the project root:

    python -m backend.scripts.train_all
"""

from __future__ import annotations

import sys

from backend.ml.train_fraud import train as train_fraud
from backend.ml.train_matcher import train as train_matcher
from backend.ml.train_role import train as train_role


def main() -> int:
    results = {}
    for name, fn in (("matcher", train_matcher), ("role_clf", train_role), ("fraud_clf", train_fraud)):
        print(f"=== training {name} ===")
        results[name] = fn()
    print("\nAll metrics written to backend/ml/models/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

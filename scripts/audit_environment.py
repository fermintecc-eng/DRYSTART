"""Run this with the SAME Python interpreter that runs your prototype."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.audit import save_audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/local/environment.json")
    args = parser.parse_args()
    print(save_audit(ROOT, args.out))

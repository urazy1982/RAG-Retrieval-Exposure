"""Verify the archived research distribution with Python 3.11+."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

root = Path(__file__).resolve().parent

def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))

def check(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)

if not __debug__:
    raise SystemExit("Run without -O so test assertions are enabled.")
entries = {}
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    path = root / name
    check(path.resolve().is_relative_to(root) and path.is_file(), name)
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
    entries[name] = digest
entries.pop("RELEASE_SHA256.json")
check(entries == load("RELEASE_SHA256.json"), "manifest mismatch")
print(f"PASS {len(entries)} payload files and JSON manifest")
a = load("results/ITEM_COUNTS.json")
s = load("results/SENSITIVITY_SUMMARY.json")
h = a["frequency_histogram"]
check(sum(h.values()) == a["distinct_strings"] == 601, "strings")
check(sum(int(k)*v for k,v in h.items()) == a["items"] == s["n_adjudication_items"] == 1076, "items")
check(a["original_blind_sha256"] == s["inputs_sha256"]["ORIGINAL_BLIND_1076.csv"], "blind digest reference")
check(sum(s["original_response_label_status"].values()) == 1076, "statuses")
check(s["n_generation_cases"]*4 == s["n_arm_assignments"] == 2640, "arm count")
print("PASS item frequencies and archived counts")
for name, func in runpy.run_path(str(root/"tests/test_science_output.py")).items():
    if name.startswith("test_"):
        func()
        print("PASS", name)
out = subprocess.check_output([sys.executable, root/"scripts/check_m1_m2.py"])
check(json.loads(out) == load("results/recomputed/M1_M2_INDEPENDENT_ROW_CHECK.json"), "diagnostic counts")
print("PASS all paired M1 and M2 tallies")

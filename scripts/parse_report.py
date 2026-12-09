"""Diagnostics for the PDF parser: clause counts per law, and the raw lines
around where an expected clause number was not detected. Prints short
excerpts only (the law book is copyrighted)."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
clauses = [json.loads(line) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()]
by_law = defaultdict(list)
for c in clauses:
    if "." in c["ref"] and c["law"].isdigit():
        by_law[c["law"]].append(int(c["ref"].split(".")[1]))
print({law: max(nums) for law, nums in sorted(by_law.items(), key=lambda x: int(x[0]))})
print(
    "definitions:",
    sum(c["law"] == "Definitions" for c in clauses),
    "variations:",
    sum(" " in c["law"] for c in clauses),
)
# Clauses per law in the 2026 edition.
EXPECTED = {
    1: 12,
    2: 7,
    3: 34,
    4: 7,
    5: 10,
    6: 31,
    7: 3,
    8: 29,
    9: 30,
    10: 11,
    11: 7,
    12: 19,
    13: 4,
    14: 11,
    15: 20,
    16: 19,
    17: 7,
    18: 38,
    19: 39,
    20: 17,
    21: 17,
}
for law in range(1, 22):
    nums = by_law.get(str(law), [])
    nxt = (max(nums) if nums else 0) + 1
    if nxt - 1 >= EXPECTED[law]:
        continue
    pages = [i for i, line in enumerate(text) if re.match(rf"^LAW {law} ", line.strip())]
    lo, hi = (min(pages) - 120, max(pages)) if pages else (0, 0)
    hits = [i for i in range(max(lo, 0), hi) if re.match(rf"^\s*{nxt}\b", text[i])]
    # lines that start with a number-like token near the law, to spot odd renderings
    odd = [
        i
        for i in range(max(lo, 0), hi)
        if re.match(r"^\s*\d[\d ]*\s*[.)]?\s", text[i]) and not re.match(r"^\s*\d+\.\s", text[i])
    ][:6]
    print(f"law {law}: stops at {nxt - 1}; header pages at lines {pages[:3]}..; '{nxt}' at {hits[:6]}")
    for i in hits[:2] + odd[:4]:
        for j in range(max(0, i - 3), i + 2):
            print(f"   {j}: {text[j][:70]!r}")

"""Diagnostics for the PDF parser: clause counts per law, and the raw lines
around where an expected clause number was not detected. Prints short
excerpts only (the law book is copyrighted)."""

import json
import re
import sys
from collections import defaultdict

text = open(sys.argv[1], encoding="utf-8").read().splitlines()
clauses = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8")]
by_law = defaultdict(list)
for c in clauses:
    if "." in c["ref"] and c["law"].isdigit():
        by_law[c["law"]].append(int(c["ref"].split(".")[1]))
print({law: max(nums) for law, nums in sorted(by_law.items(), key=lambda x: int(x[0]))})
print("definitions:", sum(c["law"] == "Definitions" for c in clauses),
      "variations:", sum(" " in c["law"] for c in clauses))
# Clauses per law in the 2026 edition.
EXPECTED = {1: 12, 2: 7, 3: 34, 4: 7, 5: 10, 6: 31, 7: 3, 8: 29, 9: 30, 10: 11, 11: 7, 12: 19, 13: 4,
            14: 11, 15: 20, 16: 19, 17: 7, 18: 38, 19: 39, 20: 17, 21: 17}
for law in range(1, 22):
    nums = by_law.get(str(law), [])
    nxt = (max(nums) if nums else 0) + 1
    if nxt - 1 >= EXPECTED[law]:
        continue
    start = next((i for i, line in enumerate(text) if line.strip().startswith(f"LAW {law} ")), 0)
    hits = [i for i, line in enumerate(text) if i >= start - 400 and re.match(rf"^\s*{nxt}\s*\.", line)]
    print(f"law {law}: stops at {nxt - 1}; lines starting with '{nxt}.': {hits[:6]}")
    for i in hits[:3]:
        for j in range(max(0, i - 3), i + 2):
            print(f"   {j}: {text[j][:70]!r}")

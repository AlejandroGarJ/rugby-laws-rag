"""Layout diagnostics: one line per page with its footer number, running
header and the clause numbers found on it (numbers only, no law text)."""

import re
import sys
from pathlib import Path

from rugby_rag.parse import split_pages

text = Path(sys.argv[1]).read_text(encoding="utf-8").replace("\r", "")
for p in split_pages(text):
    nums = [m.group(1) for line in p.lines if (m := re.match(r"^\s*(\d+)\.\s", line))]
    laws = [line.strip()[:28] for line in p.lines if re.match(r"^\s*LAW \d+", line)]
    print(f"p{p.number:>3} | {p.section[:40]:<40} | {' '.join(nums)[:60]:<60} | LAW lines inside: {laws}")

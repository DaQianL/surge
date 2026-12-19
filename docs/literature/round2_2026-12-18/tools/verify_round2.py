# -*- coding: utf-8 -*-
"""Self-check for the round-2 archive: files, PDFs, notes, local links, INDEX."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
LIT = ROOT.parent
MANIFEST = json.loads((ROOT / "meta" / "pdf_manifest.json").read_text(encoding="utf-8"))
errors = []
warnings = []

# 1) Manifest counts and actual PDF validation
entries = MANIFEST["entries"]
if len(entries) != 25:
    errors.append(f"manifest entries={len(entries)}, expected 25")
pdfs = sorted((ROOT / "pdf").glob("*.pdf"))
if len(pdfs) != 15:
    errors.append(f"pdf count={len(pdfs)}, expected 15")
for e in entries:
    if e.get("pdf_status") == "downloaded":
        p = ROOT / e["pdf"]
        if not p.exists():
            errors.append(f"manifest lists missing PDF {e['pdf']}")
            continue
        data = p.read_bytes()
        if data[:5] != b"%PDF-":
            errors.append(f"{e['pdf']}: bad header")
        if b"%%EOF" not in data[-4096:]:
            errors.append(f"{e['pdf']}: missing EOF")
        if len(data) != e["bytes"]:
            errors.append(f"{e['pdf']}: byte mismatch")
        if hashlib.sha256(data).hexdigest() != e["sha256"]:
            errors.append(f"{e['pdf']}: sha mismatch")
    elif e.get("pdf_status") == "download_failed":
        if e["short"] != "Davis & Zhong 2017":
            errors.append(f"unexpected failed entry: {e['short']}")
    elif e.get("pdf_status") == "paid_metadata_only":
        if e.get("pdf") is not None:
            errors.append(f"paid entry has pdf: {e['short']}")
    else:
        errors.append(f"unknown pdf_status for {e['short']}")

# 2) Notes required sections and evidence boundary
notes = sorted((ROOT / "notes").glob("*.md"))
if len(notes) != 25:
    errors.append(f"notes count={len(notes)}, expected 25")
required = ["## 一句话", "## 论文结论（摘要级，非全文精读）", "## 对 SurgeMind 能拿来做什么（推断）", "## 不能说明什么 / 不能误用"]
for n in notes:
    text = n.read_text(encoding="utf-8")
    for sec in required:
        if sec not in text:
            errors.append(f"{n.name}: missing section {sec}")
    if "摘要级" not in text or "未精读全文" not in text:
        errors.append(f"{n.name}: missing abstract-level boundary")
    # paid notes must explicitly say no PDF / not read in full
    if "付费/仅元数据" in text and "未读全文" not in text:
        errors.append(f"{n.name}: paid note missing 未读全文")
    for m in re.finditer(r"\]\(([^)]+)\)", text):
        t = m.group(1).strip()
        if t.startswith(("http://", "https://", "#")):
            continue
        if not (n.parent / t).resolve().exists():
            errors.append(f"{n.name}: broken link {t}")

# 3) Memo sections and local links
memo = ROOT / "ROUND2_2026-12-18.md"
mtext = memo.read_text(encoding="utf-8")
for sec in ["## 2. 主题 A", "## 3. 主题 B", "## 4. 主题 C", "## 5. 主题 D", "## 6. 主题 E", "## 7. 文献地图", "## 8. 对下一步实验", "## 9. 局限/慎用"]:
    if sec not in mtext:
        errors.append(f"memo missing section: {sec}")
top_sections = re.findall(r"^## (.+)$", mtext, re.M)
if top_sections[-2:] != ["8. 对下一步实验/读出的建议", "9. 局限/慎用"]:
    errors.append(f"memo ordering: last top-level sections are {top_sections[-2:]!r}")
for paper in ["Murre & Dros 2015", "Wixted 2004", "Davis & Zhong 2017", "Fusi, Drew & Abbott 2005", "Benna & Fusi 2016",
              "Lahiri & Ganguli 2013", "Anderson & Schooler 1991", "Roxin & Fusi 2013", "Clopath et al. 2008",
              "Frey & Morris 1997", "Redondo & Morris 2011", "Cepeda et al. 2006", "Beggs & Plenz 2003",
              "Plenz et al. 2021", "Christoff et al. 2016", "Amit & Fusi 1994", "Fusi 2021", "Bricken & Pehlevan 2021",
              "Unlimiformer", "Infini-attention", "Prefix-Tuning", "Prompt Tuning", "CAA", "RepE", "ActAdd"]:
    if paper not in mtext:
        errors.append(f"memo missing paper mention: {paper}")
for m in re.finditer(r"\]\(([^)]+)\)", mtext):
    t = m.group(1).strip()
    if t.startswith(("http://", "https://", "#")):
        continue
    if not (memo.parent / t).resolve().exists():
        errors.append(f"memo: broken link {t}")

# 4) INDEX append
idx = (LIT / "INDEX.md").read_text(encoding="utf-8")
for needle in [
    "## 第二轮（2026-12-18）新增",
    "round2_2026-12-18/ROUND2_2026-12-18.md",
    "round2_2026-12-18/meta/pdf_manifest.json",
    "9(7):e1003146",
]:
    if needle not in idx:
        errors.append(f"INDEX missing {needle!r}")
# local links in the appended section
appended = idx.split("## 第二轮（2026-12-18）新增", 1)[-1]
for m in re.finditer(r"\]\(([^)]+)\)", appended):
    t = m.group(1).strip()
    if t.startswith(("http://", "https://", "#")):
        continue
    if not (LIT / t).resolve().exists():
        errors.append(f"INDEX: broken link {t}")

print(f"PDFs: {len(pdfs)} valid={sum(1 for p in pdfs if p.read_bytes()[:5] == b'%PDF-' and b'%%EOF' in p.read_bytes()[-4096:])}")
print(f"Notes: {len(notes)}; Memo chars: {len(mtext)}; manifest: downloaded={MANIFEST['open_or_free_downloaded']} failed={MANIFEST['download_failed']} paid={MANIFEST['paid_metadata_only']}")
print(f"ERRORS: {len(errors)}")
for e in errors:
    print(" -", e)
if warnings:
    print("WARNINGS:")
    for w in warnings:
        print(" -", w)
raise SystemExit(1 if errors else 0)

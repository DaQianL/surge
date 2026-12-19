# -*- coding: utf-8 -*-
"""Download only openly/freely available round-2 PDFs into ../pdf.

No paywalled items are attempted. Every candidate URL is an official
publisher/PMC/arXiv/NeurIPS endpoint. PDFs are validated by magic bytes,
minimum size, EOF marker, and SHA-256. Results go to ../meta/download_log.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "pdf"
META = ROOT / "meta"
PDF_DIR.mkdir(exist_ok=True)
META.mkdir(exist_ok=True)
UA = "SurgeMind-literature-archiver/1.0 (academic archiving; local project)"
HEADERS = {"User-Agent": UA, "Accept": "application/pdf,*/*;q=0.8"}

# key -> (filename stem, list of official/free candidate URLs, access note)
ITEMS = {
    "roxin2013": (
        "01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems",
        [
            "https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1003146&type=printable",
            "https://europepmc.org/articles/PMC3723499?pdf=render",
        ],
        "PLOS Computational Biology, CC BY 4.0 (Crossref license)",
    ),
    "murre2015": (
        "02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve",
        [
            "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0120644&type=printable",
            "https://europepmc.org/articles/PMC4492928?pdf=render",
        ],
        "PLOS ONE, CC BY 4.0 (Crossref license)",
    ),
    "clopath2008": (
        "03_Clopath_2008_Tag_Trigger_Consolidation",
        [
            "https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1000248&type=printable",
            "https://europepmc.org/articles/PMC2596310?pdf=render",
        ],
        "PLOS Computational Biology (open access; Crossref license field empty)",
    ),
    "beggs2003": (
        "04_Beggs_Plenz_2003_Neuronal_avalanches",
        [
            "https://europepmc.org/articles/PMC6741045?pdf=render",
            "https://www.jneurosci.org/content/23/35/11167.full.pdf",
        ],
        "J Neurosci; free via PMC6741045/Europe PMC (Europe PMC isOpenAccess=N; Crossref license CC BY-NC-SA 4.0)",
    ),
    "plenz2021": (
        "05_Plenz_2021_Self_Organized_Criticality_Brain",
        ["https://arxiv.org/pdf/2102.09124"],
        "arXiv:2102.09124 (q-bio.NC)",
    ),
    "davis2017": (
        "06_Davis_Zhong_2017_Biology_of_Forgetting",
        [
            "https://europepmc.org/articles/PMC5657245?pdf=render",
        ],
        "Neuron; free PMC author manuscript PMC5657245 (Europe PMC isOpenAccess=N; not claimed CC BY)",
    ),
    "fusi2021": (
        "07_Fusi_2021_Memory_capacity_neural_network_models",
        ["https://arxiv.org/pdf/2108.07839"],
        "arXiv:2108.07839 (q-bio.NC; book chapter preprint)",
    ),
    "lahiri2013": (
        "08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses",
        [
            "https://proceedings.neurips.cc/paper_files/paper/2013/file/7f24d240521d99071c93af3917215ef7-Paper.pdf",
            "https://proceedings.neurips.cc/paper/2013/file/7f24d240521d99071c93af3917215ef7-Paper.pdf",
        ],
        "NeurIPS 2013 proceedings (open proceedings)",
    ),
    "bricken2021": (
        "09_Bricken_Pehlevan_2021_Attention_approximates_SDM",
        ["https://arxiv.org/pdf/2111.05498"],
        "arXiv:2111.05498 (NeurIPS 2021)",
    ),
    "unlimiformer2023": (
        "10_Bertsch_2023_Unlimiformer",
        ["https://arxiv.org/pdf/2305.01625"],
        "arXiv:2305.01625 (NeurIPS 2023)",
    ),
    "infini2024": (
        "11_Munkhdalai_2024_Infini_attention",
        ["https://arxiv.org/pdf/2404.07143"],
        "arXiv:2404.07143",
    ),
    "prefix2021": (
        "12a_Li_Liang_2021_Prefix_Tuning",
        ["https://arxiv.org/pdf/2101.00190"],
        "arXiv:2101.00190 (ACL 2021)",
    ),
    "prompt2021": (
        "12b_Lester_2021_Prompt_Tuning",
        ["https://arxiv.org/pdf/2104.08691"],
        "arXiv:2104.08691 (EMNLP 2021)",
    ),
    "caa2023": (
        "13a_Panickssery_2023_Contrastive_Activation_Addition",
        ["https://arxiv.org/pdf/2312.06681"],
        "arXiv:2312.06681",
    ),
    "repe2023": (
        "13b_Zou_2023_Representation_Engineering",
        ["https://arxiv.org/pdf/2310.01405"],
        "arXiv:2310.01405",
    ),
    "actadd2023": (
        "13c_Turner_2023_Activation_Engineering_ActAdd",
        ["https://arxiv.org/pdf/2308.10248"],
        "arXiv:2308.10248",
    ),
}


def look_pdf(data: bytes) -> tuple[bool, str]:
    if len(data) < 100_000:
        return False, f"too small ({len(data)} bytes)"
    if not data.lstrip()[:5] == b"%PDF-":
        return False, "missing %PDF- header: " + repr(data[:80])
    tail = data[-4096:]
    if b"%%EOF" not in tail:
        return False, "missing %%EOF marker near end"
    return True, "ok"


def main() -> None:
    log = []
    for key, (stem, urls, access) in ITEMS.items():
        out = PDF_DIR / f"{stem}.pdf"
        entry = {"key": key, "file": f"pdf/{stem}.pdf", "access": access, "attempts": []}
        success = False
        if out.exists():
            existing = out.read_bytes()
            ok, why = look_pdf(existing)
            if ok:
                entry["attempts"].append({"url": "(existing file)", "status": "reused", "bytes": len(existing)})
                entry["sha256"] = hashlib.sha256(existing).hexdigest()
                success = True
        if not success:
            for url in urls:
                attempt = {"url": url}
                try:
                    r = requests.get(url, headers=HEADERS, timeout=90, allow_redirects=True)
                    attempt["http_status"] = r.status_code
                    attempt["content_type"] = r.headers.get("content-type", "")
                    attempt["final_url"] = r.url
                    attempt["bytes"] = len(r.content)
                    ok, why = look_pdf(r.content)
                    attempt["validation"] = why
                    if r.status_code == 200 and ok:
                        out.write_bytes(r.content)
                        entry["sha256"] = hashlib.sha256(r.content).hexdigest()
                        entry["source_url"] = url
                        entry["final_url"] = r.url
                        attempt["status"] = "saved"
                        success = True
                        break
                    attempt["status"] = "rejected"
                except Exception as exc:  # noqa: BLE001
                    attempt["status"] = "error"
                    attempt["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    entry["attempts"].append(attempt)
                time.sleep(1.0)
        entry["ok"] = success
        if success:
            entry["bytes"] = out.stat().st_size
            print(f"OK   {key:18s} {out.stat().st_size:>10,d} bytes  {out.name}")
        else:
            print(f"FAIL {key:18s} {entry['attempts']}")
        log.append(entry)
        time.sleep(1.0)  # be polite to arXiv / publisher endpoints
    (META / "download_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {sum(1 for e in log if e['ok'])}/{len(log)}; log -> {META / 'download_log.json'}")


if __name__ == "__main__":
    main()

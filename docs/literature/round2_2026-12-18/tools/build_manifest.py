# -*- coding: utf-8 -*-
"""Build the round-2 PDF manifest and a compact machine-readable catalog.

The manifest is authoritative for final PDF status; download_log.json keeps
the raw attempts made by download_pdfs.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "pdf"
META = ROOT / "meta"

# key -> source URL actually used (or attempted for the failure)
SOURCES = {
    "roxin2013": "https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1003146&type=printable",
    "murre2015": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0120644&type=printable",
    "clopath2008": "https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1000248&type=printable",
    "beggs2003": "https://europepmc.org/articles/PMC6741045?pdf=render",
    "plenz2021": "https://arxiv.org/pdf/2102.09124",
    "davis2017": "(attempted) https://europepmc.org/articles/PMC5657245?pdf=render ; https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245/pdf/nihms881449.pdf ; https://www.cell.com/article/S0896627317304981/pdf",
    "fusi2021": "https://arxiv.org/pdf/2108.07839",
    "lahiri2013": "https://proceedings.neurips.cc/paper_files/paper/2013/file/7f24d240521d99071c93af3917215ef7-Paper.pdf",
    "bricken2021": "https://arxiv.org/pdf/2111.05498",
    "unlimiformer2023": "https://arxiv.org/pdf/2305.01625",
    "infini2024": "https://arxiv.org/pdf/2404.07143",
    "prefix2021": "https://arxiv.org/pdf/2101.00190",
    "prompt2021": "https://arxiv.org/pdf/2104.08691",
    "caa2023": "https://arxiv.org/pdf/2312.06681",
    "repe2023": "https://arxiv.org/pdf/2310.01405",
    "actadd2023": "https://arxiv.org/pdf/2308.10248",
}

STEM_TO_KEY = {
    "01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems": "roxin2013",
    "02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve": "murre2015",
    "03_Clopath_2008_Tag_Trigger_Consolidation": "clopath2008",
    "04_Beggs_Plenz_2003_Neuronal_avalanches": "beggs2003",
    "05_Plenz_2021_Self_Organized_Criticality_Brain": "plenz2021",
    "06_Davis_Zhong_2017_Biology_of_Forgetting": "davis2017",
    "07_Fusi_2021_Memory_capacity_neural_network_models": "fusi2021",
    "08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses": "lahiri2013",
    "09_Bricken_Pehlevan_2021_Attention_approximates_SDM": "bricken2021",
    "10_Bertsch_2023_Unlimiformer": "unlimiformer2023",
    "11_Munkhdalai_2024_Infini_attention": "infini2024",
    "12a_Li_Liang_2021_Prefix_Tuning": "prefix2021",
    "12b_Lester_2021_Prompt_Tuning": "prompt2021",
    "13a_Panickssery_2023_Contrastive_Activation_Addition": "caa2023",
    "13b_Zou_2023_Representation_Engineering": "repe2023",
    "13c_Turner_2023_Activation_Engineering_ActAdd": "actadd2023",
}

ACCESS_NOTES = {
    "roxin2013": "PLOS Computational Biology, CC BY 4.0",
    "murre2015": "PLOS ONE, CC BY 4.0",
    "clopath2008": "PLOS Computational Biology, open access (Crossref license field empty)",
    "beggs2003": "J Neurosci; free via PMC6741045/Europe PMC; Europe PMC isOpenAccess=N; Crossref license CC BY-NC-SA 4.0",
    "plenz2021": "arXiv:2102.09124",
    "davis2017": "Neuron; PMC author manuscript PMC5657245 (Europe PMC isOpenAccess=N); not claimed CC BY",
    "fusi2021": "arXiv:2108.07839 (book-chapter preprint)",
    "lahiri2013": "NeurIPS 2013 proceedings (open proceedings)",
    "bricken2021": "arXiv:2111.05498 (NeurIPS 2021)",
    "unlimiformer2023": "arXiv:2305.01625 (NeurIPS 2023)",
    "infini2024": "arXiv:2404.07143",
    "prefix2021": "arXiv:2101.00190",
    "prompt2021": "arXiv:2104.08691 (EMNLP 2021)",
    "caa2023": "arXiv:2312.06681",
    "repe2023": "arXiv:2310.01405",
    "actadd2023": "arXiv:2308.10248",
}

PDF_KEYS = list(SOURCES.keys())


def main() -> None:
    notes = json.loads((META / "notes_registry.json").read_text(encoding="utf-8"))
    entries = []
    for row in notes:
        stem = row["stem"]
        key = STEM_TO_KEY.get(stem)
        p = PDF_DIR / f"{stem}.pdf"
        entry = {
            "num": row["num"],
            "stem": stem,
            "short": row["short"],
            "title": row["title"],
            "theme": row["theme"],
            "url": row["url"],
            "access": row["access"],
            "note": row["note"],
        }
        if key:
            entry["key"] = key
            entry["access_note"] = ACCESS_NOTES[key]
            entry["source_url"] = SOURCES[key]
            if p.exists():
                data = p.read_bytes()
                head_ok = data[:5] == b"%PDF-"
                eof_ok = b"%%EOF" in data[-4096:]
                entry.update(
                    {
                        "pdf": f"pdf/{stem}.pdf",
                        "pdf_status": "downloaded",
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "header_pdf": head_ok,
                        "eof_marker": eof_ok,
                        "valid": bool(head_ok and eof_ok and len(data) > 100_000),
                    }
                )
                if key == "clopath2008":
                    entry["resolution_note"] = (
                        "Initial script attempts failed (PLOS connection reset; Europe PMC 403); "
                        "a direct curl retry of the official PLOS URL succeeded, and the validated PDF was saved."
                    )
                if key == "repe2023":
                    entry["resolution_note"] = (
                        "Initial requests read timed out; a curl retry with a longer timeout succeeded."
                    )
            elif key == "davis2017":
                entry.update(
                    {
                        "pdf": None,
                        "pdf_status": "download_failed",
                        "reason": "Europe PMC/Cell 403; PMC PDF returned proof-of-work HTML challenge; did not bypass",
                    }
                )
            else:
                entry.update({"pdf": None, "pdf_status": "download_failed", "reason": "unknown; see download_log.json"})
        else:
            entry.update(
                {
                    "pdf": None,
                    "pdf_status": "paid_metadata_only",
                    "reason": "paid/metadata-only per task brief; no PDF downloaded; full text not read",
                }
            )
        entries.append(entry)

    manifest = {
        "round": "round2_2026-12-18",
        "date": "2026-12-18",
        "source_of_truth": "actual files in pdf/ (validated); retry/failure notes in this manifest and meta/README.md",
        "open_or_free_expected": 16,
        "open_or_free_downloaded": sum(1 for e in entries if e.get("pdf_status") == "downloaded"),
        "paid_metadata_only": sum(1 for e in entries if e.get("pdf_status") == "paid_metadata_only"),
        "download_failed": sum(1 for e in entries if e.get("pdf_status") == "download_failed"),
        "notes_level": "abstract/metadata only; PDFs were not read in full",
        "entries": entries,
    }
    (META / "pdf_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Compact machine-readable catalog for later quoting/citation.
    catalog = [
        {
            "num": e["num"],
            "short": e["short"],
            "title": e["title"],
            "theme": e["theme"],
            "url": e["url"],
            "access": e["access"],
            "note": e["note"],
            "pdf": e.get("pdf"),
            "pdf_status": e.get("pdf_status"),
            "sha256": e.get("sha256"),
            "bytes": e.get("bytes"),
        }
        for e in entries
    ]
    (META / "round2_catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (META / "round2_catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["num", "short", "title", "theme", "url", "access", "note", "pdf", "pdf_status", "sha256", "bytes"],
        )
        w.writeheader()
        w.writerows(catalog)
    print(
        f"entries={len(entries)} downloaded={manifest['open_or_free_downloaded']} "
        f"failed={manifest['download_failed']} paid={manifest['paid_metadata_only']}"
    )
    for e in entries:
        if e.get("pdf_status") == "downloaded":
            print(f"  {e['pdf']}  {e['bytes']:>10,d}  sha256={e['sha256'][:12]}  valid={e['valid']}")
        elif e.get("pdf_status") == "download_failed":
            print(f"  MISSING {e['short']}: {e.get('reason')}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Fetch bibliographic metadata for the round-2 literature set.

Sources: Europe PMC REST (DOI records + abstracts), arXiv API (preprints),
NeurIPS 2013 proceedings page (abstract). Raw copies are saved under meta/.
No paywalled PDFs are fetched.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "meta"
META.mkdir(parents=True, exist_ok=True)
UA = "SurgeMind-literature-archiver/1.0 (academic metadata; contact: local project)"

EPMC_DOIS = {
    "roxin2013": "10.1371/journal.pcbi.1003146",
    "murre2015": "10.1371/journal.pone.0120644",
    "clopath2008": "10.1371/journal.pcbi.1000248",
    "beggs2003": "10.1523/JNEUROSCI.23-35-11167.2003",
    "davis2017": "10.1016/j.neuron.2017.05.039",
    "fusi2005": "10.1016/j.neuron.2005.02.001",
    "benna2016": "10.1038/nn.4401",
    "wixted2004": "10.1146/annurev.psych.55.090902.141555",
    "frey1997": "10.1038/385533a0",
    "redondo2011": "10.1038/nrn2963",
    "cepeda2006": "10.1037/0033-2909.132.3.354",
    "anderson1991": "10.1111/j.1467-9280.1991.tb00174.x",
    "amit1994": "10.1162/neco.1994.6.5.957",
    "christoff2016": "10.1038/nrn.2016.113",
}

ARXIV_IDS = {
    "plenz2021": "2102.09124",
    "fusi2021": "2108.07839",
    "bricken2021": "2111.05498",
    "unlimiformer2023": "2305.01625",
    "infini2024": "2404.07143",
    "prefix2021": "2101.00190",
    "prompt2021": "2104.08691",
    "caa2023": "2312.06681",
    "repe2023": "2310.01405",
    "actadd2023": "2308.10248",
}

NEURIPS_URL = "https://proceedings.neurips.cc/paper/2013/hash/7f24d240521d99071c93af3917215ef7-Abstract.html"


def get(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main() -> None:
    epmc = {}
    crossref = {}
    for key, doi in EPMC_DOIS.items():
        query = urllib.parse.quote(f'DOI:"{doi}"')
        url = (
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            f"?query={query}&format=json&resultType=core&pageSize=5"
        )
        epmc[key] = None
        for attempt in range(3):
            try:
                data = json.loads(get(url))
                (META / f"epmc_{key}.json").write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                results = data.get("resultList", {}).get("result", [])
                epmc[key] = results[0] if results else None
                print(f"EPMC {key}: hits={data.get('hitCount')} title={epmc[key].get('title') if epmc[key] else 'NONE'}")
                break
            except Exception as exc:  # noqa: BLE001
                print(f"EPMC {key}: attempt {attempt + 1} ERROR {exc}", file=sys.stderr)
                if attempt < 2:
                    time.sleep(1.5)
        if epmc[key] is None:
            raw = META / f"epmc_{key}.json"
            if raw.exists():
                try:
                    data = json.loads(raw.read_text(encoding="utf-8"))
                    results = data.get("resultList", {}).get("result", [])
                    epmc[key] = results[0] if results else None
                    if epmc[key] is not None:
                        print(f"EPMC {key}: using previously saved raw response")
                except Exception:  # noqa: BLE001
                    epmc[key] = None
        # Crossref supplies a second, independent check of volume/issue/pages and
        # abstracts for the two records absent from Europe PMC.
        msg = None
        raw_cr = META / f"crossref_{key}.json"
        for attempt in range(3):
            try:
                cr = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")))
                msg = cr.get("message", {})
                raw_cr.write_text(
                    json.dumps(msg, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                break
            except Exception as exc:  # noqa: BLE001
                print(f"CROSSREF {key}: attempt {attempt + 1} ERROR {exc}", file=sys.stderr)
                if attempt < 2:
                    time.sleep(1.5)
        if msg is None and raw_cr.exists():
            try:
                msg = json.loads(raw_cr.read_text(encoding="utf-8"))
                print(f"CROSSREF {key}: using previously saved raw response")
            except Exception:  # noqa: BLE001
                msg = None
        if msg is not None:
            crossref[key] = {
                "doi": msg.get("DOI"),
                "title": " ".join(msg.get("title", [])),
                "authors": [
                    f"{a.get('family', '')} {a.get('given', '')}".strip()
                    for a in msg.get("author", [])
                ],
                "journal": " ".join(msg.get("container-title", [])),
                "volume": msg.get("volume"),
                "issue": msg.get("issue"),
                "page": msg.get("page"),
                "published": msg.get("issued", {}).get("date-parts", [[None]])[0],
                "abstract": re.sub(r"<[^>]+>", " ", msg.get("abstract", "") or "").strip(),
            }
            print(f"CROSSREF {key}: {crossref[key]['volume']}({crossref[key]['issue']}) {crossref[key]['page']} abstract={bool(crossref[key]['abstract'])}")
        else:
            crossref[key] = None
        time.sleep(0.3)

    # arXiv API (one call, all ids)
    arxiv = {}
    ids = ",".join(ARXIV_IDS.values())
    url = f"https://export.arxiv.org/api/query?id_list={ids}&max_results=20"
    try:
        raw = get(url)
        (META / "arxiv_raw.xml").write_bytes(raw)
        ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        root = ET.fromstring(raw)
        by_id = {}
        for entry in root.findall("a:entry", ns):
            eid = entry.findtext("a:id", default="", namespaces=ns)
            short = eid.rsplit("/abs/", 1)[-1]
            by_id[short.split("v")[0]] = entry
        for key, aid in ARXIV_IDS.items():
            entry = by_id.get(aid)
            if entry is None:
                print(f"ARXIV {key}: NOT FOUND", file=sys.stderr)
                continue
            arxiv[key] = {
                "id": aid,
                "title": " ".join(entry.findtext("a:title", default="", namespaces=ns).split()),
                "abstract": " ".join(entry.findtext("a:summary", default="", namespaces=ns).split()),
                "published": entry.findtext("a:published", default="", namespaces=ns),
                "updated": entry.findtext("a:updated", default="", namespaces=ns),
                "authors": [a.findtext("a:name", default="", namespaces=ns) for a in entry.findall("a:author", ns)],
                "categories": [c.attrib.get("term") for c in entry.findall("a:category", ns)],
                "comment": entry.findtext("arxiv:comment", default="", namespaces=ns),
                "journal_ref": entry.findtext("arxiv:journal_ref", default="", namespaces=ns),
                "doi": entry.findtext("arxiv:doi", default="", namespaces=ns),
            }
            print(f"ARXIV {key}: {arxiv[key]['title']} | {arxiv[key]['published'][:10]}")
    except Exception as exc:  # noqa: BLE001
        print(f"ARXIV: ERROR {exc}", file=sys.stderr)

    # NeurIPS abstract page
    try:
        raw = get(NEURIPS_URL)
        (META / "neurips_lahiri_ganguli_2013.html").write_bytes(raw)
        text = raw.decode("utf-8", errors="replace")
        m = re.search(r'<p class="paper-abstract">(.*?)</p>', text, re.S)
        abstract = ""
        if m:
            abstract = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))).strip()
        title_m = re.search(r'<meta name="citation_title" content="([^"]+)"', text)
        title = html.unescape(title_m.group(1)) if title_m else ""
        # Official metadata JSON carries full author list and page range.
        meta_url = (
            "https://proceedings.neurips.cc/paper_files/paper/2013/file/"
            "7f24d240521d99071c93af3917215ef7-Metadata.json"
        )
        nm = json.loads(get(meta_url))
        (META / "neurips_lahiri_ganguli_2013_raw.json").write_text(
            json.dumps(nm, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        authors = [
            f"{a.get('given_name', '')} {a.get('family_name', '')}".strip()
            for a in nm.get("authors", [])
        ]
        print(f"NEURIPS title={title!r} abstract_len={len(abstract)} authors={authors}")
        (META / "neurips_lahiri_ganguli_2013.json").write_text(
            json.dumps(
                {
                    "title": title,
                    "abstract": abstract or nm.get("abstract", ""),
                    "authors": authors,
                    "book": nm.get("book"),
                    "page_first": nm.get("page_first"),
                    "page_last": nm.get("page_last"),
                    "url": NEURIPS_URL,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"NEURIPS: ERROR {exc}", file=sys.stderr)

    # compact summary for inspection
    summary = {
        "crossref": crossref,
        "epmc": {
            k: {
                "doi": v.get("doi"),
                "title": v.get("title"),
                "authorString": v.get("authorString"),
                "journal": v.get("journalInfo", {}).get("journal", {}).get("title"),
                "year": v.get("pubYear"),
                "volume": v.get("journalInfo", {}).get("volume"),
                "issue": v.get("journalInfo", {}).get("issue"),
                "pages": v.get("pageInfo"),
                "pmid": v.get("pmid"),
                "pmcid": v.get("pmcid"),
                "isOpenAccess": v.get("isOpenAccess"),
                "inEPMC": v.get("inEPMC"),
                "pdfUrls": [
                    x.get("url")
                    for x in (v.get("fullTextUrlList", {}) or {}).get("fullTextUrl", [])
                    if x.get("documentStyle") == "pdf"
                ],
                "abstract": v.get("abstractText"),
            }
            if v
            else None
            for k, v in epmc.items()
        },
        "arxiv": arxiv,
    }
    (META / "round2_metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("WROTE", META / "round2_metadata.json")


if __name__ == "__main__":
    main()

"""Download open arXiv PDFs into docs/literature/pdf and record integrity metadata."""
import concurrent.futures as cf
import hashlib
import json
import os
import time
from datetime import datetime

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.dirname(HERE)
META = json.load(open(os.path.join(LIT, "meta", "arxiv_verified.json"), encoding="utf-8"))
SLUG = {
    "1612.00796": "EWC_catastrophic_forgetting",
    "2603.22473": "Component_Ablation_Hybrid_Language_Models",
    "2407.04620": "TTT_Learning_to_Learn_at_Test_Time",
    "2102.11174": "Linear_Transformers_Fast_Weight_Programmers",
    "2203.08913": "Memorizing_Transformers",
    "2405.21060": "Transformers_are_SSMs_Mamba2",
    "2408.00109": "Back_to_the_Continuous_Attractor",
    "1511.07139": "Kuramoto_Model_in_Complex_Networks",
    "2008.02217": "Hopfield_Networks_Are_All_You_Need",
    "2501.00663": "Titans_Learning_to_Memorize_at_Test_Time",
    "2207.06881": "Recurrent_Memory_Transformer",
    "2412.06464": "Gated_Delta_Networks",
    "2504.16084": "TTRL_Test_Time_Reinforcement_Learning",
    "2611.06932": "Oscillatory_Phase_Coding_Adaptive_RNNs",
}
PDFDIR = os.path.join(LIT, "pdf")
os.makedirs(PDFDIR, exist_ok=True)


def fetch(p):
    pid = p["id"]
    fn = f"{pid}_{SLUG[pid]}.pdf"
    dst = os.path.join(PDFDIR, fn)
    url = p["pdf_url"]
    rec = {"id": pid, "title": p["title"], "url": url, "file": f"pdf/{fn}"}
    if os.path.exists(dst):
        raw = open(dst, "rb").read()
        if raw.startswith(b"%PDF"):
            rec.update({"status": "already_present", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            return rec
    for attempt in range(1, 5):
        try:
            tmp = dst + ".part"
            h = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(20, 90), headers={"User-Agent": "Mozilla/5.0 SurgeMind-lit-review"}) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                if "pdf" not in r.headers.get("content-type", "").lower():
                    raise RuntimeError("content-type not pdf: " + str(r.headers.get("content-type")))
                n = 0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(256 * 1024):
                        if block:
                            f.write(block)
                            h.update(block)
                            n += len(block)
            raw_head = open(tmp, "rb").read(5)
            if not raw_head.startswith(b"%PDF"):
                raise RuntimeError("downloaded body is not a PDF")
            os.replace(tmp, dst)
            rec.update({"status": "downloaded", "bytes": n, "sha256": h.hexdigest(), "downloaded_at": datetime.now().astimezone().isoformat(timespec="seconds")})
            return rec
        except Exception as e:
            rec_err = str(e)
            time.sleep(3 * attempt)
    rec.update({"status": "failed", "error": rec_err})
    return rec


def main():
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(fetch, META))
    for r in results:
        print(r["status"], r["id"], r.get("bytes", r.get("error")), r["title"][:80])
    out = os.path.join(LIT, "meta", "pdf_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "source": "arXiv abs/pdf (open-access preprints)", "files": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

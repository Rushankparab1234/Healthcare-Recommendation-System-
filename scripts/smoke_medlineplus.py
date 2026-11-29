"""Make one no-PHI request to the official MedlinePlus search endpoint."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT / "backend", ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.services.rag.web_search import MedlinePlusProvider, SourceUnavailable

REPORT_PATH = ROOT / "data" / "rag_evaluation" / "live_medlineplus_smoke.json"


def save_report(payload: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    verified_at = datetime.now(timezone.utc).isoformat()
    try:
        response = MedlinePlusProvider().search("abdominal pain", max_results=1)
    except SourceUnavailable as exc:
        report = {
            "verified_at": verified_at,
            "evaluation_mode": "single live MedlinePlus Web Service smoke request",
            "question": "abdominal pain",
            "status": "unavailable",
            "detail": str(exc),
            "clinical_validation": False,
        }
        save_report(report)
        print(json.dumps({**report, "report": str(REPORT_PATH)}, indent=2))
        return 2

    report = {
        "verified_at": verified_at,
        "evaluation_mode": "single live MedlinePlus Web Service smoke request",
        "question": "abdominal pain",
        "status": "ok" if response.documents else "no_results",
        "retrieved_at": response.retrieved_at.isoformat(),
        "cached": response.from_cache,
        "sources": [
            {
                "title": doc.title,
                "url": doc.url,
                "publisher": doc.publisher,
                "summary": doc.summary,
                "snippet": doc.snippet,
            }
            for doc in response.documents
        ],
        "clinical_validation": False,
    }
    save_report(report)
    print(json.dumps({**report, "report": str(REPORT_PATH)}, indent=2))
    return 0 if response.documents else 1


if __name__ == "__main__":
    raise SystemExit(main())

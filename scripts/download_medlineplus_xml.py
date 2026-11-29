"""Download the latest official MedlinePlus compressed Health Topic XML dataset.

The original archive is retained under data/knowledge_base/raw/medlineplus with
an immutable checksum manifest. The downloader never replaces an existing file.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PAGE = "https://medlineplus.gov/xml.html"
OUTPUT_DIR = ROOT / "data" / "knowledge_base" / "raw" / "medlineplus"
MAX_PAGE_BYTES = 2_000_000
MAX_ARCHIVE_BYTES = 20_000_000


class _DownloadLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.current_heading = ""
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag == "h3":
            self.current_heading = ""
        elif tag == "a" and values.get("href"):
            self.links.append((self.current_heading, values["href"]))

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.current_heading = f"{self.current_heading} {data.strip()}".strip()


def _read_url(url: str, *, limit: int) -> bytes:
    request = Request(url, headers={"User-Agent": "HealthWiseAI-KnowledgeIngestion/1.0"})
    with urlopen(request, timeout=45) as response:
        if response.status != 200:
            raise RuntimeError(f"MedlinePlus download returned HTTP {response.status}")
        body = response.read(limit + 1)
    if len(body) > limit:
        raise RuntimeError(f"Response exceeds configured {limit}-byte safety limit")
    return body


def latest_archive_url(page: bytes) -> tuple[str, str]:
    parser = _DownloadLinkParser()
    parser.feed(page.decode("utf-8", errors="strict"))
    for _, href in parser.links:
        match = re.search(r"mplus_topics_compressed_(\d{4}-\d{2}-\d{2})\.zip$", href)
        if not match:
            continue
        if "medlineplus.gov" not in href:
            from urllib.parse import urljoin, urlparse

            absolute = urljoin(SOURCE_PAGE, href)
        else:
            absolute = href
        from urllib.parse import urlparse

        parsed = urlparse(absolute)
        if parsed.scheme != "https" or parsed.hostname != "medlineplus.gov":
            raise RuntimeError("Refusing a Health Topic archive outside the official MedlinePlus host")
        return absolute, match.group(1)
    raise RuntimeError("The official MedlinePlus XML page did not list a compressed Health Topic archive")


def download() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    page = _read_url(SOURCE_PAGE, limit=MAX_PAGE_BYTES)
    archive_url, dataset_date = latest_archive_url(page)
    destination = OUTPUT_DIR / f"mplus_topics_compressed_{dataset_date}.zip"
    manifest_path = OUTPUT_DIR / f"manifest_{dataset_date}.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing original archive: {destination}")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing download manifest: {manifest_path}")

    payload = _read_url(archive_url, limit=MAX_ARCHIVE_BYTES)
    if not payload.startswith(b"PK\x03\x04"):
        raise RuntimeError("The official archive response is not a ZIP file")
    digest = hashlib.sha256(payload).hexdigest()
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        temporary.write_bytes(payload)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    manifest = {
        "source_page": SOURCE_PAGE,
        "source_url": archive_url,
        "dataset_date": dataset_date,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "file": destination.name,
        "bytes": len(payload),
        "sha256": digest,
        "format": "official MedlinePlus compressed Health Topic XML ZIP",
        "publisher": "U.S. National Library of Medicine / MedlinePlus",
        "reuse_basis": (
            "MedlinePlus permits use of health-topic summaries with MedlinePlus attribution; "
            "third-party linked materials are excluded."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(destination), **manifest}, indent=2))
    return destination


if __name__ == "__main__":
    try:
        download()
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        print(f"MedlinePlus XML download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

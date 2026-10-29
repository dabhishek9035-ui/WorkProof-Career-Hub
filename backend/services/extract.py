"""Input extraction: turn whatever the student submitted (text, file, or URL)
into the plain text that the verification engine and resume scorer work on.

Every failure is explicit and honest — the caller reports what could not be
read instead of silently guessing.
"""

from __future__ import annotations

import io
import ipaddress
import re
import socket
from urllib.parse import urlparse

import requests

MAX_URL_BYTES = 1_000_000  # 1 MB of HTML is plenty for an offer page
REQUEST_TIMEOUT = 10  # seconds

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
TEXT_EXTENSIONS = {".txt", ".md", ".text", ".rtf"}


class ExtractionError(Exception):
    """Raised when an input cannot be read; the message is shown to the user."""


def extract_from_upload(filename: str, content: bytes) -> str:
    """Dispatch on file extension. Returns extracted text, may raise ExtractionError."""
    name = (filename or "").lower()
    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ""

    if suffix == ".pdf":
        return _extract_pdf(content)
    if suffix == ".docx":
        return _extract_docx(content)
    if suffix == ".doc":
        raise ExtractionError(
            "Legacy .doc files are not supported. Save the file as .docx or paste the text."
        )
    if suffix in IMAGE_EXTENSIONS:
        return _extract_image(content)
    if suffix in TEXT_EXTENSIONS or suffix == "":
        return _decode_text(content)
    # Unknown extension: try plain text before giving up.
    try:
        return _decode_text(content)
    except ExtractionError:
        raise ExtractionError(f"Unsupported file type: {filename or 'unknown'}")


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError("Could not decode the file as text.")


def _extract_pdf(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError("PDF support is not installed on the server.") from exc
    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ExtractionError("Could not read the PDF — is it password-protected?") from exc
    text = "\n".join(pages).strip()
    if not text:
        raise ExtractionError(
            "No selectable text found in the PDF (it may be a scan). Paste the text instead."
        )
    return text


def _extract_docx(content: bytes) -> str:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError("DOCX support is not installed on the server.") from exc
    try:
        document = docx.Document(io.BytesIO(content))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append("\t".join(cell.text for cell in row.cells))
    except Exception as exc:
        raise ExtractionError("Could not read the DOCX file.") from exc
    text = "\n".join(parts).strip()
    if not text:
        raise ExtractionError("The DOCX file contains no readable text.")
    return text


def _extract_image(content: bytes) -> str:
    """OCR is optional: pytesseract needs the Tesseract binary installed separately."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise ExtractionError(
            "OCR is not available on this server. Paste the offer text or upload a PDF instead."
        )
    try:
        image = Image.open(io.BytesIO(content))
        return pytesseract.image_to_string(image)
    except Exception as exc:
        raise ExtractionError("Could not read the image for OCR.") from exc


def fetch_url_text(url: str) -> str:
    """Fetch a public offer/job URL and return its readable text.

    Basic SSRF guard: only public HTTP(S) hosts, no private/loopback addresses.
    """
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        url = "https://" + url

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ExtractionError("Only http(s) URLs can be fetched.")
    host = parsed.hostname or ""
    if not host:
        raise ExtractionError("That URL does not look valid.")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ExtractionError(f"Could not resolve the host '{host}'.") from exc
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
        ):
            raise ExtractionError("Refusing to fetch private or local addresses.")

    try:
        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": "WorkProof/0.1 (hackathon project)"},
            stream=True,
        )
        response.raise_for_status()
        chunks, total = [], 0
        for chunk in response.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > MAX_URL_BYTES:
                raise ExtractionError("The page is too large to fetch.")
            chunks.append(chunk)
    except ExtractionError:
        raise
    except requests.RequestException as exc:
        raise ExtractionError(f"Could not fetch the URL: {exc.__class__.__name__}") from exc

    html = b"".join(chunks).decode("utf-8", errors="replace")
    return _html_to_text(html)


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>", "\n", html)
    html = re.sub(r"(?i)</(p|div|li|h[1-6]|tr)>", "\n", html)
    text = re.sub(r"<[^>]+>", " ", html)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&#x27;", "'")
        .replace("&quot;", '"')
    )
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)

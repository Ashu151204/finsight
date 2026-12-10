import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf

logger = logging.getLogger(__name__)


class PDFValidationError(Exception):
    """Raised when uploaded file is invalid, corrupted, or empty."""


class ScannedPDFError(PDFValidationError):
    """Raised when a PDF appears to be scanned/image-only with no extractable text."""


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed original PDF page
    text: str
    raw_char_count: int


@dataclass
class ParsedPDF:
    page_count: int
    content_hash: str
    pages: List[ExtractedPage]


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(filename: str, data: bytes, max_bytes: int) -> None:
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Only PDF files (.pdf) are supported.")
    if not data:
        raise PDFValidationError("Uploaded PDF file is empty (0 bytes).")
    if len(data) > max_bytes:
        raise PDFValidationError(
            f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise PDFValidationError("Invalid PDF header. File does not appear to be a valid PDF.")


def _normalize_line(line: str) -> str:
    line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", line)
    return re.sub(r"\s+", " ", line).strip()


def _is_page_number_line(line: str) -> bool:
    stripped = line.strip()
    return bool(
        re.fullmatch(r"(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4}|\s+of\s+\d{1,4})?", stripped, re.I)
        or re.fullmatch(r"[-–—]\s*\d{1,4}\s*[-–—]", stripped)
    )


def _clean_page_lines(raw_pages: List[List[str]]) -> List[str]:
    """Remove boilerplate headers/footers repeated across pages and collapse noisy whitespace."""
    total_pages = len(raw_pages)
    top_counter: Counter[str] = Counter()
    bottom_counter: Counter[str] = Counter()

    if total_pages >= 4:
        for lines in raw_pages:
            non_empty = [l for l in lines if l]
            for l in non_empty[:2]:
                if len(l) <= 120 and not re.search(r"\$\s*\d|\d{2,},\d{3}", l):
                    top_counter[l] += 1
            for l in non_empty[-2:]:
                if len(l) <= 120 and not re.search(r"\$\s*\d|\d{2,},\d{3}", l):
                    bottom_counter[l] += 1

    threshold = max(3, int(total_pages * 0.35))
    repeated_headers = {k for k, v in top_counter.items() if v >= threshold}
    repeated_footers = {k for k, v in bottom_counter.items() if v >= threshold}

    cleaned_pages: List[str] = []
    for lines in raw_pages:
        non_empty = [l for l in lines if l]
        kept: List[str] = []
        n = len(non_empty)
        for idx, line in enumerate(non_empty):
            if idx < 2 and (line in repeated_headers or _is_page_number_line(line)):
                continue
            if idx >= max(0, n - 2) and (line in repeated_footers or _is_page_number_line(line)):
                continue
            kept.append(line)
        text = "\n".join(kept)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        cleaned_pages.append(text)
    return cleaned_pages


def extract_pdf_pages(file_path: Path, data: bytes | None = None) -> ParsedPDF:
    """Extract page-aware cleaned text from a PDF file using PyMuPDF."""
    if data is None:
        data = file_path.read_bytes()
    content_hash = compute_sha256_bytes(data)

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open PDF %s: %s", file_path.name, exc)
        raise PDFValidationError(f"Corrupted or unreadable PDF: {exc}") from exc

    try:
        if doc.needs_pass:
            raise PDFValidationError("Password-protected PDFs are not supported.")
        page_count = len(doc)
        if page_count == 0:
            raise PDFValidationError("PDF contains zero pages.")

        raw_pages_lines: List[List[str]] = []
        raw_char_counts: List[int] = []

        for page in doc:
            raw_text = page.get_text("text", sort=True) or ""
            raw_char_counts.append(len(raw_text.strip()))
            lines = [_normalize_line(ln) for ln in raw_text.splitlines()]
            raw_pages_lines.append(lines)

        total_chars = sum(raw_char_counts)
        avg_chars = total_chars / max(1, page_count)
        if total_chars < 150 or (page_count >= 2 and avg_chars < 35):
            raise ScannedPDFError(
                "No extractable text was found in this PDF (likely a scanned image-based PDF). "
                "OCR is not enabled; please upload a text-selectable PDF."
            )

        cleaned_texts = _clean_page_lines(raw_pages_lines)
        pages: List[ExtractedPage] = []
        for idx, text in enumerate(cleaned_texts):
            if text.strip():
                pages.append(
                    ExtractedPage(
                        page_number=idx + 1,
                        text=text,
                        raw_char_count=raw_char_counts[idx],
                    )
                )

        if not pages:
            raise ScannedPDFError(
                "All pages yielded empty text after cleaning. OCR is not enabled."
            )

        return ParsedPDF(page_count=page_count, content_hash=content_hash, pages=pages)
    finally:
        doc.close()


_KNOWN_COMPANIES = [
    ("amazon.com", "Amazon"),
    ("amazon", "Amazon"),
    ("alphabet", "Alphabet"),
    ("google", "Google"),
    ("microsoft", "Microsoft"),
    ("nvidia", "NVIDIA"),
    ("apple", "Apple"),
    ("tesla", "Tesla"),
    ("meta platforms", "Meta"),
    ("netflix", "Netflix"),
    ("oracle", "Oracle"),
    ("adobe", "Adobe"),
    ("salesforce", "Salesforce"),
    ("intel", "Intel"),
    ("advanced micro devices", "AMD"),
]


def _normalize_company_name(raw_name: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_name).strip(" \t\r\n,.-–—|:")
    low = cleaned.lower()
    for needle, canonical in _KNOWN_COMPANIES:
        if needle in low:
            return canonical
    stripped = re.sub(
        r",?\s*\b(?:incorporated|inc\.?|corporation|corp\.?|company|co\.?|limited|ltd\.?|llc|l\.l\.c\.|plc|n\.v\.|s\.a\.|holdings?)\b\.?",
        "",
        cleaned,
        flags=re.I,
    ).strip(" \t\r\n,.-–—|:")
    return (stripped or cleaned)[:128]


def detect_pdf_metadata(
    pages: List[ExtractedPage],
    filename: str,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
) -> Tuple[str, str, str]:
    """Automatically infer (company, financial_year, document_type) from parsed PDF pages."""
    head_pages = pages[:6]
    head_text = "\n".join(p.text for p in head_pages)
    head_low = head_text.lower()

    # 1. Detect document type
    if re.search(r"\bform\s+10-q\b|\bquarterly report\b", head_low):
        document_type = "quarterly_report"
    elif re.search(r"\bform\s+10-k\b|\bform\s+20-f\b|\bannual report\b|\bannual review\b", head_low):
        document_type = "annual_report"
    elif re.search(r"\b(?:investor|earnings)\s+presentation\b|\bearnings\s+release\b", head_low):
        document_type = "investor_presentation"
    elif re.search(r"\bresearch\s+report\b|\bequity\s+research\b", head_low):
        document_type = "research_report"
    elif re.search(r"\b(?:consolidated\s+)?(?:statements of income|balance sheets|statements of operations)\b", head_low):
        document_type = "financial_statement"
    else:
        document_type = "annual_report"

    # 2. Detect financial year
    financial_year = ""
    m_sec_period = re.search(
        r"for the (?:fiscal )?(?:year|quarterly period|transition period) ended\s+[A-Za-z]+\s+\d{1,2},?\s*(20\d{2})\b",
        head_text,
        re.I,
    )
    if m_sec_period:
        financial_year = m_sec_period.group(1)
    if not financial_year:
        m_cover_yr = re.search(
            r"(?:(?:annual report|annual review|form\s+10-[kq]|fiscal year|fy)[^\n]{0,40}?\b(20\d{2})\b|\b(20\d{2})\b[^\n]{0,40}?\b(?:annual report|annual review|form\s+10-[kq]))",
            head_text,
            re.I,
        )
        if m_cover_yr:
            financial_year = m_cover_yr.group(1) or m_cover_yr.group(2) or ""
    if not financial_year:
        m_fn_yr = re.search(r"(20\d{2})", filename)
        if m_fn_yr:
            financial_year = m_fn_yr.group(1)
    if not financial_year:
        all_yrs = re.findall(r"\b(20\d{2})\b", head_text)
        if all_yrs:
            financial_year = max(all_yrs)

    # 3. Detect company name from SEC registrant line or cover header
    company = ""
    for pg in head_pages:
        lines = [ln.strip() for ln in pg.text.splitlines() if ln.strip()]
        for idx, ln in enumerate(lines):
            if "exact name of registrant" in ln.lower():
                for back in range(1, min(4, idx + 1)):
                    cand = lines[idx - back]
                    if cand and not re.search(r"(commission file|jurisdiction|state or other|i\.r\.s\.|form 10-)", cand, re.I):
                        company = _normalize_company_name(cand)
                        break
                if company:
                    break
        if company:
            break

    if not company:
        first_chunk = "\n".join(p.text for p in pages[:2]).lower()
        for needle, canonical in _KNOWN_COMPANIES:
            if needle in first_chunk:
                company = canonical
                break

    # 4. Optional Gemini fallback if deterministic metadata is incomplete
    if (not company or not financial_year) and gemini_api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_api_key)
            snippet = "\n\n".join(f"[Page {p.page_number}]\n{p.text[:1500]}" for p in pages[:3])
            prompt = (
                "Extract the company name (short common name like Apple, Microsoft, NVIDIA, Amazon, Google, Tesla), "
                "4-digit reporting financial_year (e.g. '2025'), and document_type "
                "(one of: annual_report, quarterly_report, investor_presentation, financial_statement, research_report) "
                "from these opening pages. Return JSON only.\n\n"
                f"Filename: {filename}\n{snippet}"
            )
            resp = client.models.generate_content(
                model=gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            parsed = json.loads((resp.text or "{}").strip())
            if not company and parsed.get("company"):
                company = _normalize_company_name(str(parsed["company"]))
            if not financial_year and re.fullmatch(r"20\d{2}", str(parsed.get("financial_year", "")).strip()):
                financial_year = str(parsed["financial_year"]).strip()
            if parsed.get("document_type") in (
                "annual_report",
                "quarterly_report",
                "investor_presentation",
                "financial_statement",
                "research_report",
            ):
                document_type = str(parsed["document_type"])
        except Exception as exc:
            logger.debug("Gemini metadata fallback skipped: %s", exc)

    # 5. Filename fallback for company/year if still empty
    if not company:
        stem = Path(filename).stem
        tokens = [
            t
            for t in re.split(r"[_\-\s.]+", stem)
            if t and not re.fullmatch(r"(?:20\d{2}|10k|10q|q[1-4]|fy\d{2,4}|annual|report|filing|sec)", t, re.I)
        ]
        company = _normalize_company_name(tokens[0]) if tokens else "Unknown"
    if not financial_year:
        financial_year = "2025"

    return company, financial_year, document_type

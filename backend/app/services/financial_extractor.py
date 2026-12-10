import json
import logging
import re
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document, FinancialMetric
from app.services.pdf_parser import ExtractedPage

logger = logging.getLogger(__name__)

STANDARD_METRICS = [
    "Revenue",
    "Net income",
    "Operating income",
    "Operating expenses",
    "Total assets",
    "Total liabilities",
    "Total debt",
    "Shareholders' equity",
    "Cash flow from operations",
    "Earnings per share",
]

_NUM_TOKEN_RE = re.compile(r"\(?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?|—|--")


def _parse_financial_number(token: str) -> Optional[float]:
    tok = token.strip()
    if not tok or tok in ("—", "--", "-"):
        return None
    neg = tok.startswith("(") and tok.endswith(")")
    cleaned = tok.strip("()$,% ")
    cleaned = cleaned.replace(",", "")
    try:
        val = float(cleaned)
        return -val if neg else val
    except ValueError:
        return None


def _detect_unit_and_currency(page_text: str) -> Tuple[str, str]:
    header = "\n".join(page_text.splitlines()[:15]).lower()
    currency = "USD"
    if "€" in header or "eur " in header:
        currency = "EUR"
    elif "£" in header or "gbp" in header:
        currency = "GBP"
    elif "₹" in header or "inr" in header:
        currency = "INR"

    unit = "million"
    if "in billions" in header:
        unit = "billion"
    elif "in thousands" in header and "shares, which are reflected in thousands" not in header and "except" not in header.split("in thousands")[0]:
        unit = "thousand"
    elif "(in millions" in header or "in millions" in header:
        unit = "million"
    return unit, currency


def _detect_accounting_period(page_text: str, target_year: str) -> str:
    header = " ".join(page_text.splitlines()[:18])
    # Match explicit Month Day near or with target_year first
    m_exact = re.search(
        rf"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{{1,2}}),?\s*{re.escape(target_year)}\b",
        header,
        re.I,
    )
    if m_exact:
        return f"FY ended {m_exact.group(1)}, {target_year}"
    m_month_day = re.search(
        r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2})",
        header,
        re.I,
    )
    if m_month_day:
        return f"FY ended {m_month_day.group(1)}, {target_year}"
    return f"FY {target_year}"


def _detect_year_columns(page_text: str) -> List[str]:
    """Find chronological/ordered column years near the top of a financial table."""
    lines = page_text.splitlines()[:22]
    # Prefer the line(s) containing column header years without prose
    header_years: List[str] = []
    for line in lines:
        low = line.lower()
        if any(skip in low for skip in ["par value", "note ", "form 10-k"]):
            continue
        yrs = re.findall(r"\b(20\d{2})\b", line)
        if len(yrs) >= 2:
            return yrs
        if len(yrs) == 1 and re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|year|fiscal)", low):
            header_years.extend(yrs)
    return header_years


def _choose_column_index(col_years: List[str], target_year: str) -> int:
    if not col_years:
        return 0
    if target_year in col_years:
        return col_years.index(target_year)
    # Fallback to most recent year column
    max_yr = max(col_years)
    return col_years.index(max_yr)


def _extract_row_value(
    lines: List[str],
    label_patterns: List[str],
    col_idx: int,
    num_cols: int,
    exclude_patterns: Optional[List[str]] = None,
    prefer_last_match: bool = False,
) -> Optional[Tuple[float, str]]:
    """Find a financial statement row matching label_patterns and pick the right column value."""
    matches: List[Tuple[float, str]] = []
    for line in lines:
        clean_line = re.sub(r"\s+", " ", line).strip()
        if not clean_line:
            continue
        low = clean_line.lower()
        if exclude_patterns and any(re.search(ep, low) for ep in exclude_patterns):
            continue
        matched_pat = None
        for pat in label_patterns:
            if re.search(pat, low):
                matched_pat = pat
                break
        if not matched_pat:
            continue

        # Remove leading text up to the matched label so parenthetical labels like ($0.01 par value) don't pollute numbers
        m = re.search(matched_pat, low)
        tail = clean_line[m.end() :] if m else clean_line
        raw_nums = _NUM_TOKEN_RE.findall(tail)
        parsed = [_parse_financial_number(t) for t in raw_nums]
        # Keep dashes as 0.0 if right-sized, otherwise filter None
        if len(raw_nums) >= max(2, num_cols) and col_idx < len(raw_nums):
            val = _parse_financial_number(raw_nums[col_idx])
            if val is not None:
                matches.append((val, clean_line))
                continue
        non_none = [v for v in parsed if v is not None]
        if non_none:
            pick = non_none[col_idx] if col_idx < len(non_none) else non_none[-1]
            matches.append((pick, clean_line))

    if not matches:
        return None
    return matches[-1] if prefer_last_match else matches[0]


def _score_statement_page(page_text: str, kind: str) -> int:
    lines = [l.strip().lower() for l in page_text.splitlines()[:12] if l.strip()]
    top_text = " ".join(lines)
    low = page_text.lower()
    if "expressed as a percentage" in low:
        return -100
    num_count = len(re.findall(r"\b\d{1,3},\d{3}\b", page_text))
    if num_count < 2:
        return 0
    score = num_count
    if kind == "income":
        if (
            "consolidated statements of income" in top_text
            or "consolidated statements of operations" in top_text
            or any(ln in ("income statements", "consolidated statements of income", "consolidated statements of operations") for ln in lines)
        ):
            score += 100
        if "in millions" in top_text or "in thousands" in top_text:
            score += 30
        if "operating income" in low:
            score += 40
        if "net income" in low:
            score += 40
        if "weighted" in low or "earnings per share" in low or "net income per share" in low:
            score += 25
    elif kind == "balance":
        if "consolidated balance sheets" in top_text or any(ln in ("balance sheets", "consolidated balance sheets") for ln in lines):
            score += 100
        if "total assets" in low and ("shareholders" in low or "stockholders" in low):
            score += 60
        if "in millions" in top_text or "in thousands" in top_text:
            score += 30
    elif kind == "cashflow":
        if "consolidated statements of cash flows" in top_text or any(ln in ("cash flows statements", "consolidated statements of cash flows") for ln in lines):
            score += 100
        if (
            ("operating activities" in low and ("provided by operating" in low or "generated by operating" in low))
            or "net cash from operations" in low
        ):
            score += 60
    return score


def _find_best_statement_pages(pages: List[ExtractedPage]) -> Dict[str, Optional[ExtractedPage]]:
    best: Dict[str, Tuple[int, Optional[ExtractedPage]]] = {
        "income": (40, None),
        "balance": (40, None),
        "cashflow": (40, None),
    }
    for page in pages:
        for kind in best:
            sc = _score_statement_page(page.text, kind)
            if sc > best[kind][0]:
                best[kind] = (sc, page)
    return {k: v[1] for k, v in best.items()}


def _extract_deterministic_from_pages(
    pages: List[ExtractedPage],
    document_id: str,
    financial_year: str,
) -> List[Dict[str, object]]:
    stmt_pages = _find_best_statement_pages(pages)
    extracted: List[Dict[str, object]] = []
    seen_metrics = set()

    income_page = stmt_pages.get("income")
    if income_page is not None:
        lines = income_page.text.splitlines()
        unit, currency = _detect_unit_and_currency(income_page.text)
        col_years = _detect_year_columns(income_page.text)
        col_idx = _choose_column_index(col_years, financial_year)
        num_cols = max(1, len(col_years))
        target_fy = col_years[col_idx] if col_years and col_idx < len(col_years) else financial_year
        period = _detect_accounting_period(income_page.text, target_fy)

        income_specs = [
            ("Revenue", [r"^total net sales\b", r"^revenue\b", r"^net sales\b", r"^total revenue\b"], [r"unearned", r"deferred", r"cost of"]),
            ("Operating expenses", [r"^total operating expenses\b", r"^operating expenses\b"], None),
            ("Operating income", [r"^operating income\b", r"^income from operations\b"], None),
            ("Net income", [r"^net income\b"], [r"per share", r"before", r"reconcile"]),
        ]
        for metric_name, pats, excl in income_specs:
            res = _extract_row_value(lines, pats, col_idx, num_cols, exclude_patterns=excl)
            if res is not None:
                val, src_line = res
                extracted.append(
                    {
                        "metric_name": metric_name,
                        "value": val,
                        "currency": currency,
                        "unit": unit,
                        "financial_year": target_fy,
                        "accounting_period": period,
                        "document_id": document_id,
                        "page_number": income_page.page_number,
                        "source_text": src_line,
                        "extraction_method": "deterministic",
                    }
                )
                seen_metrics.add(metric_name)

        # Some filers (e.g., Microsoft) report R&D, S&M, and G&A lines without a "Total operating expenses" subtotal
        if "Operating expenses" not in seen_metrics:
            opex_parts: List[Tuple[float, str]] = []
            for component_pats in [
                [r"^research and development\b"],
                [r"^sales and marketing\b", r"^selling, general and administrative\b", r"^sales, general and administrative\b"],
                [r"^general and administrative\b"],
            ]:
                comp_res = _extract_row_value(lines, component_pats, col_idx, num_cols)
                if comp_res is not None:
                    opex_parts.append(comp_res)
            if len(opex_parts) >= 2:
                extracted.append(
                    {
                        "metric_name": "Operating expenses",
                        "value": sum(v for v, _ in opex_parts),
                        "currency": currency,
                        "unit": unit,
                        "financial_year": target_fy,
                        "accounting_period": period,
                        "document_id": document_id,
                        "page_number": income_page.page_number,
                        "source_text": " + ".join(sl for _, sl in opex_parts),
                        "extraction_method": "deterministic",
                    }
                )
                seen_metrics.add("Operating expenses")

        # Diluted Earnings per share (or basic fallback)
        eps_res = None
        for idx_ln, ln in enumerate(lines):
            if re.search(r"\b(earnings per share|net income per share)\b", ln.lower()):
                sub_lines = lines[idx_ln : idx_ln + 6]
                eps_res = _extract_row_value(sub_lines, [r"\bdiluted\b"], col_idx, num_cols, exclude_patterns=[r"weighted", r"shares"])
                if eps_res is None:
                    eps_res = _extract_row_value(sub_lines, [r"\bbasic\b"], col_idx, num_cols, exclude_patterns=[r"weighted", r"shares"])
                if eps_res:
                    break
        if eps_res is None:
            eps_res = _extract_row_value(
                lines,
                [r"^diluted earnings per share\b", r"^diluted net income per share\b"],
                col_idx,
                num_cols,
            )
        if eps_res is not None:
            val, src_line = eps_res
            extracted.append(
                {
                    "metric_name": "Earnings per share",
                    "value": val,
                    "currency": currency,
                    "unit": "per_share",
                    "financial_year": target_fy,
                    "accounting_period": period,
                    "document_id": document_id,
                    "page_number": income_page.page_number,
                    "source_text": src_line,
                    "extraction_method": "deterministic",
                }
            )
            seen_metrics.add("Earnings per share")

    balance_page = stmt_pages.get("balance")
    if balance_page is not None:
        lines = balance_page.text.splitlines()
        unit, currency = _detect_unit_and_currency(balance_page.text)
        col_years = _detect_year_columns(balance_page.text)
        col_idx = _choose_column_index(col_years, financial_year)
        num_cols = max(1, len(col_years))
        target_fy = col_years[col_idx] if col_years and col_idx < len(col_years) else financial_year
        period = _detect_accounting_period(balance_page.text, target_fy)

        bs_specs = [
            ("Total assets", [r"^total assets\b"], None),
            ("Total liabilities", [r"^total liabilities\b"], [r"and shareholders", r"and stockholders"]),
            ("Shareholders' equity", [r"^total shareholders[’']?\s*equity\b", r"^total stockholders[’']?\s*equity\b"], None),
        ]
        for metric_name, pats, excl in bs_specs:
            res = _extract_row_value(lines, pats, col_idx, num_cols, exclude_patterns=excl)
            if res is not None:
                val, src_line = res
                extracted.append(
                    {
                        "metric_name": metric_name,
                        "value": val,
                        "currency": currency,
                        "unit": unit,
                        "financial_year": target_fy,
                        "accounting_period": period,
                        "document_id": document_id,
                        "page_number": balance_page.page_number,
                        "source_text": src_line,
                        "extraction_method": "deterministic",
                    }
                )
                seen_metrics.add(metric_name)

        # Some filers (e.g., Microsoft) report R&D, S&M, and G&A lines without a "Total operating expenses" subtotal
        if "Operating expenses" not in seen_metrics:
            opex_parts: List[Tuple[float, str]] = []
            for component_pats in [
                [r"^research and development\b"],
                [r"^sales and marketing\b", r"^selling, general and administrative\b", r"^sales, general and administrative\b"],
                [r"^general and administrative\b"],
            ]:
                comp_res = _extract_row_value(lines, component_pats, col_idx, num_cols)
                if comp_res is not None:
                    opex_parts.append(comp_res)
            if len(opex_parts) >= 2:
                extracted.append(
                    {
                        "metric_name": "Operating expenses",
                        "value": sum(v for v, _ in opex_parts),
                        "currency": currency,
                        "unit": unit,
                        "financial_year": target_fy,
                        "accounting_period": period,
                        "document_id": document_id,
                        "page_number": income_page.page_number,
                        "source_text": " + ".join(sl for _, sl in opex_parts),
                        "extraction_method": "deterministic",
                    }
                )
                seen_metrics.add("Operating expenses")

        # Total debt: sum debt components if present (Short-term debt / Commercial paper / Term debt / Long-term debt)
        # Check for an explicit Total debt line first
        explicit_debt = _extract_row_value(lines, [r"^total debt\b"], col_idx, num_cols)
        if explicit_debt is not None:
            val, src_line = explicit_debt
            extracted.append(
                {
                    "metric_name": "Total debt",
                    "value": val,
                    "currency": currency,
                    "unit": unit,
                    "financial_year": target_fy,
                    "accounting_period": period,
                    "document_id": document_id,
                    "page_number": balance_page.page_number,
                    "source_text": src_line,
                    "extraction_method": "deterministic",
                }
            )
            seen_metrics.add("Total debt")
        else:
            debt_parts: List[Tuple[float, str]] = []
            for pat in [
                r"^short-term debt\b",
                r"^current portion of long-term debt\b",
                r"^long-term debt\b",
                r"^commercial paper\b",
                r"^term debt\b",
            ]:
                # Note Apple has Term debt twice (current and non-current)
                for ln in lines:
                    clean_ln = re.sub(r"\s+", " ", ln).strip()
                    low = clean_ln.lower()
                    if re.search(pat, low):
                        raw_nums = _NUM_TOKEN_RE.findall(clean_ln)
                        if len(raw_nums) >= max(1, num_cols) and col_idx < len(raw_nums):
                            val = _parse_financial_number(raw_nums[col_idx])
                            if val is not None:
                                debt_parts.append((val, clean_ln))
                        elif raw_nums:
                            # handle rows where prior year is "—" so only one number exists
                            m_pat = re.search(pat, low)
                            tail = clean_ln[m_pat.end():] if m_pat else clean_ln
                            tokens = _NUM_TOKEN_RE.findall(tail)
                            if col_idx < len(tokens):
                                val = _parse_financial_number(tokens[col_idx])
                                if val is not None:
                                    debt_parts.append((val, clean_ln))
            if debt_parts:
                # Deduplicate identical lines in case two regexes matched
                uniq_lines = {}
                for v, sl in debt_parts:
                    if sl not in uniq_lines:
                        uniq_lines[sl] = v
                total_debt_val = sum(uniq_lines.values())
                extracted.append(
                    {
                        "metric_name": "Total debt",
                        "value": total_debt_val,
                        "currency": currency,
                        "unit": unit,
                        "financial_year": target_fy,
                        "accounting_period": period,
                        "document_id": document_id,
                        "page_number": balance_page.page_number,
                        "source_text": " + ".join(uniq_lines.keys()),
                        "extraction_method": "deterministic",
                    }
                )
                seen_metrics.add("Total debt")

    cf_page = stmt_pages.get("cashflow")
    if cf_page is not None:
        lines = cf_page.text.splitlines()
        unit, currency = _detect_unit_and_currency(cf_page.text)
        col_years = _detect_year_columns(cf_page.text)
        col_idx = _choose_column_index(col_years, financial_year)
        num_cols = max(1, len(col_years))
        target_fy = col_years[col_idx] if col_years and col_idx < len(col_years) else financial_year
        period = _detect_accounting_period(cf_page.text, target_fy)

        cf_res = _extract_row_value(
            lines,
            [
                r"^net cash provided by (?:\(used in\) )?operating activities\b",
                r"^cash generated by operating activities\b",
                r"^net cash provided by operating activities\b",
                r"^net cash from operations\b",
            ],
            col_idx,
            num_cols,
        )
        if cf_res is not None:
            val, src_line = cf_res
            extracted.append(
                {
                    "metric_name": "Cash flow from operations",
                    "value": val,
                    "currency": currency,
                    "unit": unit,
                    "financial_year": target_fy,
                    "accounting_period": period,
                    "document_id": document_id,
                    "page_number": cf_page.page_number,
                    "source_text": src_line,
                    "extraction_method": "deterministic",
                }
            )
            seen_metrics.add("Cash flow from operations")

    return extracted


def _extract_with_gemini_fallback(
    pages: List[ExtractedPage],
    document_id: str,
    company: str,
    financial_year: str,
    existing_metric_names: set,
    settings: Settings,
) -> List[Dict[str, object]]:
    """Use Gemini structured extraction only for missing metrics on documents when API key is configured."""
    if not settings.gemini_api_key:
        return []
    missing = [m for m in STANDARD_METRICS if m not in existing_metric_names]
    if not missing:
        return []

    # Rank candidate pages likely to contain financial statements
    scored = []
    for p in pages:
        low = p.text.lower()
        hits = sum(
            1
            for kw in ["revenue", "net sales", "net income", "operating income", "total assets", "liabilities", "equity", "cash flow", "earnings per share"]
            if kw in low
        )
        if hits >= 2:
            scored.append((hits, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_pages = [p for _, p in scored[:5]]
    if not top_pages:
        return []

    context = "\n\n".join(
        f"[PAGE {p.page_number}]\n{p.text[:3500]}" for p in top_pages
    )
    prompt = f"""Extract ONLY explicitly stated financial metrics for company="{company}", reporting year="{financial_year}".
Missing metrics to look for: {missing}.
Preserve exact reported units (e.g. "million", "billion", "USD", "per_share") and exact page_number and verbatim source_text.
Do NOT guess or fabricate any missing figure. Omit any metric not explicitly present.

Return a JSON array of objects:
[
  {{
    "metric_name": "one of {missing}",
    "value": 12345.0,
    "currency": "USD",
    "unit": "million",
    "financial_year": "{financial_year}",
    "accounting_period": "FY {financial_year}",
    "page_number": 12,
    "source_text": "exact line from that page"
  }}
]

Pages:
{context}"""
    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        data = json.loads((resp.text or "[]").strip())
        valid_pages = {p.page_number: p.text for p in top_pages}
        out: List[Dict[str, object]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            name = str(item.get("metric_name", "")).strip()
            pg = item.get("page_number")
            val = item.get("value")
            if name not in missing or pg not in valid_pages or val is None:
                continue
            try:
                num_val = float(val)
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "metric_name": name,
                    "value": num_val,
                    "currency": str(item.get("currency", "USD")),
                    "unit": str(item.get("unit", "million")),
                    "financial_year": str(item.get("financial_year", financial_year)),
                    "accounting_period": str(item.get("accounting_period", f"FY {financial_year}")),
                    "document_id": document_id,
                    "page_number": int(pg),
                    "source_text": str(item.get("source_text", ""))[:400],
                    "extraction_method": "llm_structured",
                }
            )
        return out
    except Exception as exc:
        logger.warning("Gemini structured extraction fallback failed: %s", exc)
        return []


def extract_and_store_metrics(
    db: Session,
    doc: Document,
    pages: List[ExtractedPage],
    settings: Optional[Settings] = None,
    force: bool = False,
) -> List[FinancialMetric]:
    settings = settings or get_settings()
    if force:
        db.query(FinancialMetric).filter(FinancialMetric.document_id == doc.document_id).delete()
        db.flush()

    existing = db.query(FinancialMetric).filter(FinancialMetric.document_id == doc.document_id).all()
    if existing and not force:
        return existing

    items = _extract_deterministic_from_pages(
        pages=pages,
        document_id=doc.document_id,
        financial_year=doc.financial_year,
    )
    found_names = {item["metric_name"] for item in items}
    if len(found_names) < len(STANDARD_METRICS):
        llm_items = _extract_with_gemini_fallback(
            pages=pages,
            document_id=doc.document_id,
            company=doc.company,
            financial_year=doc.financial_year,
            existing_metric_names=found_names,
            settings=settings,
        )
        for li in llm_items:
            if li["metric_name"] not in found_names:
                items.append(li)
                found_names.add(li["metric_name"])

    stored: List[FinancialMetric] = []
    for item in items:
        row = FinancialMetric(
            document_id=doc.document_id,
            workspace_id=doc.workspace_id,
            company=doc.company,
            financial_year=str(item["financial_year"]),
            metric_name=str(item["metric_name"]),
            metric_value=float(item["value"]) if item["value"] is not None else None,
            unit=str(item["unit"]),
            currency=str(item["currency"]),
            accounting_period=str(item["accounting_period"]),
            page_number=int(item["page_number"]),
            source_text=str(item["source_text"]),
            extraction_method=str(item["extraction_method"]),
        )
        db.add(row)
        stored.append(row)
    db.commit()
    return stored


def _unit_multiplier(unit: str) -> float:
    u = (unit or "").lower()
    if u == "billion":
        return 1000.0
    if u == "thousand":
        return 0.001
    if u in ("usd", "raw", "exact"):
        return 1e-6
    return 1.0  # normalize to millions for ratio math


def compute_ratios_for_workspace(
    metrics: List[FinancialMetric],
    docs_by_id: Dict[str, Document],
) -> List[Dict[str, object]]:
    """
    Deterministically compute:
    - Revenue Growth = ((Current Revenue - Previous Revenue) / Previous Revenue) * 100
    - Net Profit Margin = (Net Income / Revenue) * 100
    - Operating Margin = (Operating Income / Revenue) * 100
    - Debt-to-Equity = Total Debt / Shareholders' Equity
    - Shareholders' Equity % = (Shareholders' Equity / Total Assets) * 100
    Handles missing values, zero denominators, and incompatible units.
    """
    grouped: Dict[Tuple[str, str], Dict[str, FinancialMetric]] = {}
    for m in metrics:
        key = (m.company, m.financial_year)
        bucket = grouped.setdefault(key, {})
        # Prefer deterministic over llm_structured if duplicated
        if m.metric_name not in bucket or m.extraction_method == "deterministic":
            bucket[m.metric_name] = m

    ratios: List[Dict[str, object]] = []
    companies = sorted({k[0] for k in grouped})

    for comp in companies:
        years = sorted(yr for c, yr in grouped if c == comp)
        for yr in years:
            bucket = grouped[(comp, yr)]
            rev = bucket.get("Revenue")
            net_inc = bucket.get("Net income")
            op_inc = bucket.get("Operating income")
            debt = bucket.get("Total debt")
            eq = bucket.get("Shareholders' equity")
            assets = bucket.get("Total assets")

            # Net Profit Margin
            if rev and net_inc and rev.metric_value is not None and net_inc.metric_value is not None:
                if rev.metric_value == 0:
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Net Profit Margin",
                        "value": None, "unit": "%", "formula": "(Net Income / Revenue) * 100",
                        "inputs": {"net_income": net_inc.metric_value, "revenue": rev.metric_value},
                        "source_documents": _src_docs([rev, net_inc], docs_by_id),
                        "warning": "Zero Revenue denominator.",
                    })
                else:
                    r_val = rev.metric_value * _unit_multiplier(rev.unit)
                    n_val = net_inc.metric_value * _unit_multiplier(net_inc.unit)
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Net Profit Margin",
                        "value": round((n_val / r_val) * 100.0, 2),
                        "unit": "%", "formula": "(Net Income / Revenue) * 100",
                        "inputs": {"net_income": net_inc.metric_value, "revenue": rev.metric_value, "unit": rev.unit},
                        "source_documents": _src_docs([rev, net_inc], docs_by_id),
                        "warning": None,
                    })

            # Operating Margin
            if rev and op_inc and rev.metric_value is not None and op_inc.metric_value is not None:
                if rev.metric_value == 0:
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Operating Margin",
                        "value": None, "unit": "%", "formula": "(Operating Income / Revenue) * 100",
                        "inputs": {"operating_income": op_inc.metric_value, "revenue": rev.metric_value},
                        "source_documents": _src_docs([rev, op_inc], docs_by_id),
                        "warning": "Zero Revenue denominator.",
                    })
                else:
                    r_val = rev.metric_value * _unit_multiplier(rev.unit)
                    o_val = op_inc.metric_value * _unit_multiplier(op_inc.unit)
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Operating Margin",
                        "value": round((o_val / r_val) * 100.0, 2),
                        "unit": "%", "formula": "(Operating Income / Revenue) * 100",
                        "inputs": {"operating_income": op_inc.metric_value, "revenue": rev.metric_value, "unit": rev.unit},
                        "source_documents": _src_docs([rev, op_inc], docs_by_id),
                        "warning": None,
                    })

            # Debt-to-Equity
            if debt and eq and debt.metric_value is not None and eq.metric_value is not None:
                if eq.metric_value == 0:
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Debt-to-Equity",
                        "value": None, "unit": "x", "formula": "Total Debt / Shareholders' Equity",
                        "inputs": {"total_debt": debt.metric_value, "shareholders_equity": eq.metric_value},
                        "source_documents": _src_docs([debt, eq], docs_by_id),
                        "warning": "Zero Shareholders' Equity denominator.",
                    })
                else:
                    d_val = debt.metric_value * _unit_multiplier(debt.unit)
                    e_val = eq.metric_value * _unit_multiplier(eq.unit)
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Debt-to-Equity",
                        "value": round(d_val / e_val, 3),
                        "unit": "x", "formula": "Total Debt / Shareholders' Equity",
                        "inputs": {"total_debt": debt.metric_value, "shareholders_equity": eq.metric_value, "unit": eq.unit},
                        "source_documents": _src_docs([debt, eq], docs_by_id),
                        "warning": None,
                    })

            # Shareholders' Equity % (Shareholders' Equity / Total Assets * 100)
            if eq and assets and eq.metric_value is not None and assets.metric_value is not None:
                if assets.metric_value == 0:
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Shareholders' Equity %",
                        "value": None, "unit": "%", "formula": "(Shareholders' Equity / Total Assets) * 100",
                        "inputs": {"shareholders_equity": eq.metric_value, "total_assets": assets.metric_value},
                        "source_documents": _src_docs([eq, assets], docs_by_id),
                        "warning": "Zero Total Assets denominator.",
                    })
                else:
                    e_val = eq.metric_value * _unit_multiplier(eq.unit)
                    a_val = assets.metric_value * _unit_multiplier(assets.unit)
                    ratios.append({
                        "company": comp, "financial_year": yr, "ratio_name": "Shareholders' Equity %",
                        "value": round((e_val / a_val) * 100.0, 2),
                        "unit": "%", "formula": "(Shareholders' Equity / Total Assets) * 100",
                        "inputs": {"shareholders_equity": eq.metric_value, "total_assets": assets.metric_value, "unit": assets.unit},
                        "source_documents": _src_docs([eq, assets], docs_by_id),
                        "warning": None,
                    })

        # Revenue Growth YoY across consecutive indexed years
        for idx in range(1, len(years)):
            prev_yr = years[idx - 1]
            curr_yr = years[idx]
            prev_rev = grouped[(comp, prev_yr)].get("Revenue")
            curr_rev = grouped[(comp, curr_yr)].get("Revenue")
            if prev_rev and curr_rev and prev_rev.metric_value and curr_rev.metric_value is not None:
                try:
                    gap = int(curr_yr) - int(prev_yr)
                except ValueError:
                    gap = 1
                warning = None
                if gap != 1:
                    warning = f"Non-consecutive years compared ({prev_yr} to {curr_yr})."
                if prev_rev.currency != curr_rev.currency:
                    warning = f"Currency mismatch ({prev_rev.currency} vs {curr_rev.currency})."
                p_val = prev_rev.metric_value * _unit_multiplier(prev_rev.unit)
                c_val = curr_rev.metric_value * _unit_multiplier(curr_rev.unit)
                growth = round(((c_val - p_val) / p_val) * 100.0, 2)
                ratios.append({
                    "company": comp,
                    "financial_year": curr_yr,
                    "ratio_name": "Revenue Growth",
                    "value": growth,
                    "unit": "%",
                    "formula": "((Current Revenue - Previous Revenue) / Previous Revenue) * 100",
                    "inputs": {
                        "previous_year": prev_yr,
                        "previous_revenue": prev_rev.metric_value,
                        "current_year": curr_yr,
                        "current_revenue": curr_rev.metric_value,
                        "unit": curr_rev.unit,
                    },
                    "source_documents": _src_docs([prev_rev, curr_rev], docs_by_id),
                    "warning": warning,
                })

    return ratios


def _src_docs(items: List[FinancialMetric], docs_by_id: Dict[str, Document]) -> List[str]:
    names = []
    for item in items:
        d = docs_by_id.get(item.document_id)
        label = f"{d.filename} (p.{item.page_number})" if d else f"{item.document_id} (p.{item.page_number})"
        if label not in names:
            names.append(label)
    return names

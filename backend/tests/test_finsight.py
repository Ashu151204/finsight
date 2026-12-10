import os
import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

# Add backend/ to sys.path
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.db.database import Base, engine
from app.main import app
from app.services.chunker import chunk_pages
from app.services.financial_extractor import compute_ratios_for_workspace
from app.services.pdf_parser import ExtractedPage, PDFValidationError, ScannedPDFError, extract_pdf_pages
from app.services.rag_pipeline import (
    _validate_and_ground_citations,
    reciprocal_rank_fusion,
)
from app.services.reranker import RerankCandidate
from app.services.sparse_retriever import SparseHit
from app.services.vector_store import DenseHit


def _make_sample_financial_pdf(company: str, year: str, revenue: str, net_income: str) -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        f"{company} Annual Report {year}\nOverview of Operations and Strategic Growth Initiatives.\n"
        f"{company} achieved record cloud and AI infrastructure demand across global enterprise customers during fiscal year {year}.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 60),
        f"{company} Consolidated Statements of Income\n(In millions, except per share data)\n"
        f"Year Ended December 31, {year}\n"
        f"Revenue                      $ {revenue}\n"
        f"Operating expenses              12,000\n"
        f"Operating income                38,000\n"
        f"Net income                   $ {net_income}\n"
        f"Earnings per share:\n"
        f"Diluted                      $ 3.50\n",
    )
    p3 = doc.new_page()
    p3.insert_text(
        (50, 60),
        f"{company} Consolidated Balance Sheets\n(In millions)\n"
        f"December 31, {year}\n"
        f"Total assets                 $ 150,000\n"
        f"Short-term debt                  2,000\n"
        f"Long-term debt                   8,000\n"
        f"Total liabilities               45,000\n"
        f"Total shareholders' equity     105,000\n",
    )
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf() -> bytes:
    """Create a 2-page PDF with blank pages (zero extractable text) to simulate scanned PDF."""
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def test_chunker_preserves_page_boundaries():
    pages = [
        ExtractedPage(page_number=1, text="word " * 800, raw_char_count=4000),
        ExtractedPage(page_number=2, text="alpha " * 300, raw_char_count=1800),
    ]
    chunks = chunk_pages(
        pages=pages,
        document_id="doc-1",
        company="TestCorp",
        financial_year="2025",
        document_type="annual_report",
        source_filename="test.pdf",
        chunk_size_tokens=300,
        chunk_overlap_tokens=60,
    )
    assert len(chunks) >= 3
    # Every chunk stays on a single page
    assert all(c.page_number in (1, 2) for c in chunks)
    assert chunks[0].metadata["company"] == "TestCorp"
    assert chunks[0].metadata["financial_year"] == "2025"
    assert chunks[-1].page_number == 2


def test_scanned_pdf_raises_meaningful_error(tmp_path):
    scanned_path = tmp_path / "scanned.pdf"
    data = _make_scanned_pdf()
    scanned_path.write_bytes(data)
    with pytest.raises(ScannedPDFError):
        extract_pdf_pages(scanned_path, data=data)


def test_corrupted_pdf_raises_validation_error(tmp_path):
    bad = tmp_path / "corrupt.pdf"
    bad.write_bytes(b"%PDF-1.4\ncorrupted-garbage-stream")
    with pytest.raises(PDFValidationError):
        extract_pdf_pages(bad)


def test_reciprocal_rank_fusion_math_and_dedup():
    dense = [
        DenseHit(chunk_id="c1", score=0.9, rank=1, payload={"chunk_text": "a"}),
        DenseHit(chunk_id="c2", score=0.8, rank=2, payload={"chunk_text": "b"}),
    ]
    sparse = [
        SparseHit(chunk_id="c2", score=5.0, rank=1, payload={"chunk_text": "b"}),
        SparseHit(chunk_id="c3", score=4.0, rank=2, payload={"chunk_text": "c"}),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    assert len(fused) == 3
    # c2 appears in both lists (rank 2 + rank 1) so it must rank first
    assert fused[0].chunk_id == "c2"
    expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs(fused[0].rrf_score - expected_c2) < 1e-9


def test_citation_validator_blocks_hallucinated_pages():
    retrieved = [
        RerankCandidate(
            chunk_id="ch-1",
            text="NVIDIA revenue in FY2025 was $130,497 million.",
            rrf_score=0.03,
            dense_score=0.82,
            sparse_score=6.0,
            dense_rank=1,
            sparse_rank=1,
            payload={
                "document_id": "doc-nvda",
                "source_filename": "NVIDIA_2025.pdf",
                "company": "NVIDIA",
                "financial_year": "2025",
                "page_number": 144,
            },
            rerank_score=2.5,
        )
    ]
    llm_citations = [
        {
            "document_name": "NVIDIA_2025.pdf",
            "company": "NVIDIA",
            "financial_year": "2025",
            "page_number": 144,
            "supporting_text": "NVIDIA revenue in FY2025 was $130,497 million.",
        },
        {
            "document_name": "NVIDIA_2025.pdf",
            "company": "NVIDIA",
            "financial_year": "2025",
            "page_number": 999,  # Hallucinated page
            "supporting_text": "Invented revenue",
        },
    ]
    validated = _validate_and_ground_citations(llm_citations, retrieved)
    assert len(validated) == 1
    assert validated[0]["page_number"] == 144


def test_deterministic_financial_ratios():
    from app.db.models import Document, FinancialMetric

    d24 = Document(document_id="d24", filename="c24.pdf", storage_path="x", company="Acme", financial_year="2024", content_hash="h1")
    d25 = Document(document_id="d25", filename="c25.pdf", storage_path="y", company="Acme", financial_year="2025", content_hash="h2")
    metrics = [
        FinancialMetric(document_id="d24", company="Acme", financial_year="2024", metric_name="Revenue", metric_value=100.0, unit="million", currency="USD", page_number=1),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Revenue", metric_value=150.0, unit="million", currency="USD", page_number=2),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Net income", metric_value=30.0, unit="million", currency="USD", page_number=2),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Operating income", metric_value=45.0, unit="million", currency="USD", page_number=2),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Total debt", metric_value=20.0, unit="million", currency="USD", page_number=3),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Shareholders' equity", metric_value=80.0, unit="million", currency="USD", page_number=3),
        FinancialMetric(document_id="d25", company="Acme", financial_year="2025", metric_name="Total assets", metric_value=200.0, unit="million", currency="USD", page_number=3),
    ]
    ratios = compute_ratios_for_workspace(metrics, {"d24": d24, "d25": d25})
    by_name = {(r["financial_year"], r["ratio_name"]): r["value"] for r in ratios}
    assert by_name[("2025", "Revenue Growth")] == 50.0
    assert by_name[("2025", "Net Profit Margin")] == 20.0
    assert by_name[("2025", "Operating Margin")] == 30.0
    assert by_name[("2025", "Debt-to-Equity")] == 0.25
    assert by_name[("2025", "Shareholders' Equity %")] == 40.0


def test_api_upload_duplicate_isolation_metrics_and_delete():
    with TestClient(app) as client:
        pdf_bytes = _make_sample_financial_pdf("TestNova", "2025", "100,000", "25,000")
        headers_a = {"X-Workspace-Id": "test_ws_a"}
        headers_b = {"X-Workspace-Id": "test_ws_b"}

        # Upload in workspace A
        resp = client.post(
            "/api/documents/upload",
            headers=headers_a,
            files={"file": ("testnova_2025.pdf", pdf_bytes, "application/pdf")},
            data={"company": "TestNova", "financial_year": "2025", "document_type": "annual_report"},
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        doc_id = body["document"]["document_id"]
        assert body["document"]["page_count"] == 3
        assert body["metrics_extracted"] >= 7

        # Duplicate upload in workspace A must fail with 409
        dup_resp = client.post(
            "/api/documents/upload",
            headers=headers_a,
            files={"file": ("dup.pdf", pdf_bytes, "application/pdf")},
            data={"company": "TestNova", "financial_year": "2025", "document_type": "annual_report"},
        )
        assert dup_resp.status_code == 409

        # Workspace isolation: workspace B must NOT see workspace A's document
        list_b = client.get("/api/documents", headers=headers_b).json()
        assert all(d["document_id"] != doc_id for d in list_b)

        # Verify extracted metrics & deterministic ratios in workspace A
        metrics_resp = client.get("/api/analytics/metrics", headers=headers_a).json()
        rev = [m for m in metrics_resp["metrics"] if m["metric_name"] == "Revenue"]
        assert len(rev) == 1
        assert rev[0]["metric_value"] == 100000.0
        assert rev[0]["page_number"] == 2

        # Out-of-scope question returns explicit insufficient_evidence without needing Gemini
        oosc = client.post(
            "/api/chat/query",
            headers=headers_a,
            json={"question": "What was SpaceX Starship launch cost in 2040?", "company": "SpaceX"},
        )
        assert oosc.status_code == 200
        assert oosc.json()["insufficient_evidence"] is True

        # Delete document cleanly
        del_resp = client.delete(f"/api/documents/{doc_id}", headers=headers_a)
        assert del_resp.status_code == 200
        assert client.get(f"/api/documents/{doc_id}", headers=headers_a).status_code == 404


def test_microsoft_style_statement_extraction():
    from app.services.financial_extractor import _extract_deterministic_from_pages

    pages = [
        ExtractedPage(
            page_number=52,
            text=(
                "INCOME STATEMENTS\n(In millions, except per share amounts)\n"
                "Year Ended June 30, 2026 2025 2024\n"
                "Total revenue 331,839 281,724 245,122\n"
                "Research and development 35,562 32,488 29,510\n"
                "Sales and marketing 26,710 25,654 24,456\n"
                "General and administrative 7,956 7,223 7,609\n"
                "Operating income 155,237 128,528 109,433\n"
                "Net income $ 133,749 $ 101,832 $ 88,136\n"
                "Earnings per share:\n"
                "Basic $ 18.00 $ 13.70 $ 11.86\n"
                "Diluted $ 17.95 $ 13.64 $ 11.80\n"
            ),
            raw_char_count=450,
        ),
        ExtractedPage(
            page_number=54,
            text=(
                "BALANCE SHEETS\n(In millions)\nJune 30, 2026 2025\n"
                "Total assets $ 758,376 $ 619,003\n"
                "Current portion of long-term debt 9,227 2,999\n"
                "Long-term debt 31,067 40,152\n"
                "Total liabilities 315,989 275,524\n"
                "Total stockholders’ equity 442,387 343,479\n"
            ),
            raw_char_count=300,
        ),
        ExtractedPage(
            page_number=55,
            text=(
                "CASH FLOWS STATEMENTS\n(In millions)\nYear Ended June 30, 2026 2025 2024\n"
                "Net cash from operations 182,935 136,162 118,548\n"
            ),
            raw_char_count=150,
        ),
    ]
    extracted = _extract_deterministic_from_pages(pages, "doc-msft-26", "2026")
    by_name = {m["metric_name"]: m for m in extracted}
    assert by_name["Revenue"]["value"] == 331839.0
    assert by_name["Operating expenses"]["value"] == 70228.0
    assert by_name["Operating income"]["value"] == 155237.0
    assert by_name["Net income"]["value"] == 133749.0
    assert by_name["Earnings per share"]["value"] == 17.95
    assert by_name["Total assets"]["value"] == 758376.0
    assert by_name["Total debt"]["value"] == 40294.0
    assert by_name["Shareholders' equity"]["value"] == 442387.0
    assert by_name["Cash flow from operations"]["value"] == 182935.0
    assert by_name["Revenue"]["accounting_period"] == "FY ended June 30, 2026"


def test_auto_pdf_metadata_detection_and_upload():
    from app.services.pdf_parser import detect_pdf_metadata

    sec_pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "UNITED STATES SECURITIES AND EXCHANGE COMMISSION\n"
                "FORM 10-K\n"
                "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d)\n"
                "For the fiscal year ended December 31, 2024\n"
                "Alphabet Inc.\n"
                "(Exact name of registrant as specified in its charter)\n"
            ),
            raw_char_count=240,
        )
    ]
    company, year, doc_type = detect_pdf_metadata(sec_pages, "filing.pdf")
    assert company == "Alphabet"
    assert year == "2024"
    assert doc_type == "annual_report"

    q_pages = [
        ExtractedPage(
            page_number=1,
            text=(
                "FORM 10-Q\nQUARTERLY REPORT\n"
                "For the quarterly period ended March 31, 2025\n"
                "Acme Robotics, Inc.\n"
                "(Exact name of registrant as specified in its charter)\n"
            ),
            raw_char_count=160,
        )
    ]
    q_comp, q_yr, q_type = detect_pdf_metadata(q_pages, "report.pdf")
    assert q_comp == "Acme Robotics"
    assert q_yr == "2025"
    assert q_type == "quarterly_report"

    # End-to-end upload without company / year / document_type form fields
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "FORM 10-K\nANNUAL REPORT PURSUANT TO SECTION 13\n"
        "For the fiscal year ended December 31, 2024\n"
        "Orbit Dynamics Corporation\n"
        "(Exact name of registrant as specified in its charter)\n",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 60),
        "Orbit Dynamics Consolidated Statements of Income\n(In millions)\n"
        "Year Ended December 31, 2024\n"
        "Revenue $ 50,000\n"
        "Operating income 12,500\n"
        "Net income $ 9,000\n",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    with TestClient(app) as client:
        headers = {"X-Workspace-Id": "test_ws_auto"}
        resp = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"file": ("uploaded_filing.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["document"]["company"] == "Orbit Dynamics"
        assert body["document"]["financial_year"] == "2024"
        assert body["document"]["document_type"] == "annual_report"
        doc_id = body["document"]["document_id"]
        assert client.delete(f"/api/documents/{doc_id}", headers=headers).status_code == 200

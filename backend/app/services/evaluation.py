import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document, EvaluationResult, EvaluationRun
from app.services.rag_pipeline import generate_grounded_answer, retrieve_evidence

logger = logging.getLogger(__name__)

BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "data" / "benchmark_qa.json"


def load_benchmark_dataset() -> List[Dict[str, object]]:
    if not BENCHMARK_PATH.exists():
        return []
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def _compute_deterministic_retrieval_metrics(
    item: Dict[str, object], chunks: list
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute real deterministic Context Precision and Context Recall against the ground-truth
    expected company, expected pages, and expected facts present in retrieved chunks.
    """
    if item.get("expect_insufficient"):
        return None, None
    if not chunks:
        return 0.0, 0.0

    exp_company = (item.get("expected_company") or "").lower()
    exp_facts = [str(f).lower() for f in item.get("expected_facts", [])]
    exp_pages = set(int(p) for p in item.get("expected_pages", []))

    relevant_flags: List[bool] = []
    covered_facts = set()

    for c in chunks:
        p = c.payload
        c_comp = str(p.get("company", "")).lower()
        c_page = int(p.get("page_number", 0))
        c_text = c.text.lower()

        fact_hits = {f for f in exp_facts if f in c_text}
        covered_facts.update(fact_hits)

        company_ok = (not exp_company) or (c_comp == exp_company)
        page_ok = bool(exp_pages and any(abs(c_page - ep) <= 1 for ep in exp_pages))
        is_rel = company_ok and (bool(fact_hits) or page_ok)
        relevant_flags.append(is_rel)

    # Context Precision@K: weighted precision emphasizing relevant chunks ranked near top
    if not any(relevant_flags):
        precision = 0.0
    else:
        rel_so_far = 0
        prec_sum = 0.0
        for idx, rel in enumerate(relevant_flags, start=1):
            if rel:
                rel_so_far += 1
                prec_sum += rel_so_far / idx
        precision = round(prec_sum / rel_so_far, 4)

    if exp_facts:
        recall = round(len(covered_facts) / len(exp_facts), 4)
    else:
        recall = 1.0 if any(relevant_flags) else 0.0

    return precision, recall


def _judge_with_gemini_ragas(
    question: str,
    expected_answer: str,
    generated_answer: str,
    chunks: list,
    expect_insufficient: bool,
    insufficient_flag: bool,
    settings: Settings,
) -> Dict[str, Optional[float]]:
    """
    RAGAS-aligned LLM evaluation via Gemini computing:
    - faithfulness (claims supported by retrieved context)
    - answer_relevancy (how directly and completely the answer addresses the question)
    - context_precision & context_recall
    """
    if not settings.gemini_api_key:
        return {"faithfulness": None, "answer_relevancy": None}

    if expect_insufficient:
        # Correctly abstaining when evidence is missing achieves 1.0 faithfulness & relevancy
        score = 1.0 if insufficient_flag else 0.0
        return {"faithfulness": score, "answer_relevancy": score}

    context_text = "\n\n".join(
        f"[{c.payload.get('source_filename')} p.{c.payload.get('page_number')}]: {c.text[:1500]}"
        for c in chunks
    )
    judge_prompt = f"""You are a strict RAGAS evaluation judge for financial QA.
Score the following outputs strictly between 0.0 and 1.0:
1. faithfulness: Fraction of factual claims in Generated Answer that are strictly verifiable from Retrieved Context alone (no hallucinated numbers/facts).
2. answer_relevancy: How accurately and directly Generated Answer answers the Question relative to Expected Answer.
3. context_precision: Proportion of Retrieved Context passages useful for answering the Question.
4. context_recall: Fraction of key facts in Expected Answer present in Retrieved Context.

Question: {question}
Expected Answer: {expected_answer}
Generated Answer: {generated_answer}
Retrieved Context:
{context_text}

Return JSON only:
{{
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "context_precision": 0.0,
  "context_recall": 0.0
}}"""
    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=judge_prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        parsed = json.loads((resp.text or "{}").strip())
        out = {}
        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            v = parsed.get(k)
            out[k] = round(max(0.0, min(1.0, float(v))), 4) if v is not None else None
        return out
    except Exception as exc:
        logger.warning("Gemini RAGAS judge failed: %s", exc)
        return {"faithfulness": None, "answer_relevancy": None}


def _avg(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def run_benchmark_evaluation(
    db: Session,
    workspace_id: str = "default",
    config_name: str = "hybrid_rerank",
    retrieval_mode: str = "hybrid_rerank",
    max_questions: Optional[int] = None,
    use_llm_judge: bool = True,
    settings: Optional[Settings] = None,
) -> EvaluationRun:
    settings = settings or get_settings()
    dataset = load_benchmark_dataset()
    if max_questions:
        dataset = dataset[:max_questions]

    indexed_count = (
        db.query(Document)
        .filter(Document.workspace_id == workspace_id, Document.processing_status == "indexed")
        .count()
    )
    if indexed_count == 0:
        raise RuntimeError(
            "No indexed documents found in this workspace. Upload or load documents before running evaluation."
        )

    llm_available = bool(settings.gemini_api_key) and use_llm_judge

    run = EvaluationRun(
        workspace_id=workspace_id,
        config_name=config_name,
        retrieval_mode=retrieval_mode,
        total_questions=len(dataset),
        llm_judge_available=llm_available,
        notes=(
            "Full RAGAS + retrieval benchmark executed with Gemini LLM."
            if llm_available
            else "GEMINI_API_KEY not configured: retrieval latency, Context Precision, and Context Recall are measured deterministically; Faithfulness, Answer Relevancy, and Generation Latency are marked unavailable."
        ),
    )
    db.add(run)
    db.flush()

    faith_list: List[Optional[float]] = []
    rel_list: List[Optional[float]] = []
    prec_list: List[Optional[float]] = []
    rec_list: List[Optional[float]] = []
    ret_lat_list: List[Optional[float]] = []
    rerank_lat_list: List[Optional[float]] = []
    gen_lat_list: List[Optional[float]] = []
    tot_lat_list: List[Optional[float]] = []

    for item in dataset:
        trace = retrieve_evidence(
            db=db,
            question=str(item["question"]),
            workspace_id=workspace_id,
            retrieval_mode=retrieval_mode,
            settings=settings,
        )
        det_precision, det_recall = _compute_deterministic_retrieval_metrics(item, trace.chunks)

        gen_latency: Optional[float] = None
        faithfulness: Optional[float] = None
        answer_relevancy: Optional[float] = None
        insufficient_flag = len(trace.chunks) == 0

        if llm_available:
            try:
                rag_resp, gen_latency = generate_grounded_answer(
                    question=str(item["question"]),
                    trace=trace,
                    settings=settings,
                )
                generated_answer = str(rag_resp["answer"])
                insufficient_flag = bool(rag_resp["insufficient_evidence"])
                judge_scores = _judge_with_gemini_ragas(
                    question=str(item["question"]),
                    expected_answer=str(item["expected_answer"]),
                    generated_answer=generated_answer,
                    chunks=trace.chunks,
                    expect_insufficient=bool(item.get("expect_insufficient")),
                    insufficient_flag=insufficient_flag,
                    settings=settings,
                )
                faithfulness = judge_scores.get("faithfulness")
                answer_relevancy = judge_scores.get("answer_relevancy")
                if judge_scores.get("context_precision") is not None and det_precision is not None:
                    det_precision = round(0.5 * det_precision + 0.5 * judge_scores["context_precision"], 4)
                if judge_scores.get("context_recall") is not None and det_recall is not None:
                    det_recall = round(0.5 * det_recall + 0.5 * judge_scores["context_recall"], 4)
            except Exception as exc:
                generated_answer = f"Generation error: {exc}"
        else:
            generated_answer = (
                "Unavailable (GEMINI_API_KEY not configured — retrieval-only run). "
                f"Top retrieved chunk: {trace.chunks[0].payload.get('source_filename')} p.{trace.chunks[0].payload.get('page_number')}"
                if trace.chunks
                else "Unavailable (GEMINI_API_KEY not configured; no matching chunks retrieved)."
            )

        total_latency = round(
            trace.retrieval_latency_ms + trace.reranking_latency_ms + (gen_latency or 0.0), 2
        )

        sources = [
            {
                "document_name": c.payload.get("source_filename"),
                "company": c.payload.get("company"),
                "financial_year": c.payload.get("financial_year"),
                "page_number": c.payload.get("page_number"),
                "score": round(float(c.rerank_score), 4),
            }
            for c in trace.chunks
        ]

        row = EvaluationResult(
            run_id=run.run_id,
            question_id=str(item["question_id"]),
            question=str(item["question"]),
            expected_answer=str(item["expected_answer"]),
            expected_source=str(item["expected_source"]),
            generated_answer=generated_answer,
            retrieved_sources_json=sources,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=det_precision,
            context_recall=det_recall,
            retrieval_latency_ms=trace.retrieval_latency_ms,
            reranking_latency_ms=trace.reranking_latency_ms,
            generation_latency_ms=gen_latency,
            total_latency_ms=total_latency,
            retrieved_chunks_count=len(trace.chunks),
            insufficient_evidence=insufficient_flag,
        )
        db.add(row)

        faith_list.append(faithfulness)
        rel_list.append(answer_relevancy)
        prec_list.append(det_precision)
        rec_list.append(det_recall)
        ret_lat_list.append(trace.retrieval_latency_ms)
        rerank_lat_list.append(trace.reranking_latency_ms)
        gen_lat_list.append(gen_latency)
        tot_lat_list.append(total_latency)

    run.avg_faithfulness = _avg(faith_list)
    run.avg_answer_relevancy = _avg(rel_list)
    run.avg_context_precision = _avg(prec_list)
    run.avg_context_recall = _avg(rec_list)
    run.avg_retrieval_latency_ms = _avg(ret_lat_list)
    run.avg_reranking_latency_ms = _avg(rerank_lat_list)
    run.avg_generation_latency_ms = _avg(gen_lat_list)
    run.avg_total_latency_ms = _avg(tot_lat_list)

    db.commit()
    db.refresh(run)
    return run

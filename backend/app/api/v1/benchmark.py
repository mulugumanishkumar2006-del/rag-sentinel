import logging
import time
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional

from app.database.session import get_db
from app.api.v1.chat import verify_api_key
from app.models.benchmark import BenchmarkRun, BenchmarkTestCase
from app.schemas.api_schemas import BenchmarkCreateRequest, BenchmarkTestCaseResponse, BenchmarkRunSummary
from app.services.rag_pipeline import run_rag_pipeline
from app.services.evaluator import evaluator_engine
from app.api.v1.metrics import calculate_percentile

logger = logging.getLogger(__name__)

router = APIRouter()

# Simple seed dataset helper (10 standard samples to demonstrate seeding, 
# we'll build a script to fully generate 100 cases in Phase 5).
DEFAULT_SEED_CASES = [
    {
        "question": "What is RAG Sentinel?",
        "ground_truth": "RAG Sentinel is an enterprise-grade AI observability, evaluation, cost monitoring, and regression testing platform.",
        "reference_docs": ["docs/architecture.md", "README.md"]
    },
    {
        "question": "Which database is used by RAG Sentinel for tracing storage?",
        "ground_truth": "RAG Sentinel uses PostgreSQL database with SQLAlchemy ORM for trace history and evaluations storage.",
        "reference_docs": ["docs/architecture.md"]
    },
    {
        "question": "What metrics are supported by the evaluation engine?",
        "ground_truth": "Supported metrics include Faithfulness, Answer Relevance, Context Precision, Context Recall, Groundedness, Hallucination Score, and Answer Completeness.",
        "reference_docs": ["docs/evaluations.md"]
    }
]

@router.post("/seed", response_model=Dict[str, Any], dependencies=[Depends(verify_api_key)])
async def seed_benchmark_cases(db: Session = Depends(get_db)):
    """
    Seeds initial benchmark cases if the database is empty.
    """
    try:
        count = db.query(BenchmarkTestCase).count()
        if count > 0:
            return {"status": "skipped", "message": f"Database already has {count} cases.", "inserted": 0}
            
        seeded = 0
        for item in DEFAULT_SEED_CASES:
            case = BenchmarkTestCase(
                question=item["question"],
                ground_truth=item["ground_truth"],
                reference_docs=item["reference_docs"]
            )
            db.add(case)
            seeded += 1
        db.commit()
        return {"status": "success", "message": f"Successfully seeded {seeded} benchmark test cases.", "inserted": seeded}
    except Exception as e:
        db.rollback()
        logger.error(f"Seeding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/cases", response_model=List[BenchmarkTestCaseResponse], dependencies=[Depends(verify_api_key)])
async def get_test_cases(db: Session = Depends(get_db)):
    """
    Returns all registered benchmark test cases.
    """
    try:
        return db.query(BenchmarkTestCase).all()
    except Exception as e:
        logger.error(f"Failed to fetch test cases: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cases", response_model=BenchmarkTestCaseResponse, dependencies=[Depends(verify_api_key)])
async def create_test_case(payload: BenchmarkCreateRequest, db: Session = Depends(get_db)):
    """
    Adds a new test case to the regression benchmark dataset.
    """
    try:
        case = BenchmarkTestCase(
            question=payload.question,
            ground_truth=payload.ground_truth,
            expected_answer=payload.expected_answer,
            reference_docs=payload.reference_docs
        )
        db.add(case)
        db.commit()
        db.refresh(case)
        return case
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to create test case: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/runs", response_model=List[BenchmarkRunSummary], dependencies=[Depends(verify_api_key)])
async def list_benchmark_runs(db: Session = Depends(get_db)):
    """
    Lists historical quality gate benchmark runs.
    """
    try:
        return db.query(BenchmarkRun).order_by(BenchmarkRun.run_timestamp.desc()).all()
    except Exception as e:
        logger.error(f"Failed to list benchmark runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/run", response_model=BenchmarkRunSummary, dependencies=[Depends(verify_api_key)])
async def trigger_benchmark_run(
    commit_sha: Optional[str] = None,
    branch: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Executes the regression benchmark suite over all registered test cases.
    Evaluates faithfulness, relevance, hallucinations, and latencies.
    Verifies quality gate conditions and records the results.
    """
    try:
        cases = db.query(BenchmarkTestCase).all()
        if not cases:
            # Try to auto-seed if empty
            await seed_benchmark_cases(db)
            cases = db.query(BenchmarkTestCase).all()
            if not cases:
                raise HTTPException(status_code=400, detail="No benchmark cases found in database. Seed cases first.")

        total_cases = len(cases)
        latencies = []
        faithfulness_scores = []
        relevance_scores = []
        hallucination_scores = []
        retrieval_success_count = 0
        
        detail_results = []
        
        for case in cases:
            # 1. Run Pipeline
            state = run_rag_pipeline(
                query=case.question,
                session_id="benchmark-runner",
                prompt_version="v1.0"
            )
            
            # Record metrics
            latency = state.get("total_time_ms", 0.0)
            latencies.append(latency)
            
            # Retrieval success check (non-empty documents)
            retrieved = state.get("retrieved_documents", [])
            has_docs = len(retrieved) > 0
            if has_docs:
                retrieval_success_count += 1
                
            # 2. Run Evaluations with Ground Truth
            evals = evaluator_engine.run_all_evals(
                query=case.question,
                context_docs=retrieved,
                response=state.get("response", ""),
                ground_truth=case.ground_truth
            )
            
            # Extract scores
            scores = {e["metric_name"]: e["score"] for e in evals}
            
            faithfulness_scores.append(scores.get("faithfulness", 0.0))
            relevance_scores.append(scores.get("relevance", 0.0))
            hallucination_scores.append(scores.get("hallucination", 0.0))
            
            detail_results.append({
                "case_id": case.id,
                "question": case.question,
                "response": state.get("response", ""),
                "ground_truth": case.ground_truth,
                "latency_ms": latency,
                "retrieved_count": len(retrieved),
                "scores": scores
            })
            
        # 3. Aggregate Performance Metrics
        avg_faithfulness = sum(faithfulness_scores) / total_cases if total_cases else 0.0
        avg_relevance = sum(relevance_scores) / total_cases if total_cases else 0.0
        
        # Hallucination rate = percentage of cases where hallucination score > 0.1
        hallucinations_detected = sum(1 for h in hallucination_scores if h > 0.1)
        hallucination_rate = hallucinations_detected / total_cases if total_cases else 0.0
        
        p95_latency = calculate_percentile(latencies, 0.95)
        retrieval_success_rate = (retrieval_success_count / total_cases) * 100 if total_cases else 0.0
        
        # 4. Check CI/CD Quality Gate Thresholds
        # Gate: Faithfulness >= 0.85, Hallucination Rate <= 0.10 (10%), p95 Latency <= 4s (4000ms), Retrieval Success >= 90%
        passed_gate = (
            avg_faithfulness >= 0.85 and
            hallucination_rate <= 0.10 and
            p95_latency <= 4000.0 and
            retrieval_success_rate >= 90.0
        )
        
        # 5. Persist run report
        run_record = BenchmarkRun(
            commit_sha=commit_sha,
            branch=branch,
            total_cases=total_cases,
            avg_faithfulness=round(avg_faithfulness, 3),
            avg_relevance=round(avg_relevance, 3),
            hallucination_rate=round(hallucination_rate, 3),
            p95_latency_ms=round(p95_latency, 2),
            retrieval_success_rate=round(retrieval_success_rate, 2),
            passed_gate=passed_gate,
            report_data={"cases": detail_results}
        )
        db.add(run_record)
        db.commit()
        db.refresh(run_record)
        
        return run_record
        
    except Exception as e:
        db.rollback()
        logger.error(f"Regression benchmark run failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark execution failed: {str(e)}"
        )

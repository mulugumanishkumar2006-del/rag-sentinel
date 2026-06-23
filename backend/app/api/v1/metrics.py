import logging
import math
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Dict, Any, List

from app.database.session import get_db
from app.api.v1.chat import verify_api_key
from app.models.trace import Trace, RetrievedChunk

logger = logging.getLogger(__name__)

router = APIRouter()

def calculate_percentile(values: List[float], pct: float) -> float:
    """
    Computes a percentile value for a list of floats.
    pct is a float between 0.0 and 1.0 (e.g., 0.95 for p95).
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * pct
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    d0 = sorted_vals[int(f)] * (c - k)
    d1 = sorted_vals[int(c)] * (k - f)
    return float(d0 + d1)


@router.get("/summary", dependencies=[Depends(verify_api_key)])
async def get_kpi_summary(days: int = 30, db: Session = Depends(get_db)):
    """
    Returns high-level Executive KPI metrics.
    """
    try:
        since_date = datetime.now(timezone.utc) - timedelta(days=days)
        traces = db.query(Trace).filter(Trace.timestamp >= since_date).all()
        
        if not traces:
            return {
                "total_requests": 0,
                "total_cost": 0.0,
                "avg_latency_ms": 0.0,
                "success_rate": 0.0
            }
            
        total_requests = len(traces)
        total_cost = sum(t.total_cost for t in traces)
        avg_latency = sum(t.total_time_ms for t in traces) / total_requests
        success_rate = sum(1 for t in traces if t.success) / total_requests
        
        return {
            "total_requests": total_requests,
            "total_cost": round(total_cost, 6),
            "avg_latency_ms": round(avg_latency, 2),
            "success_rate": round(success_rate * 100, 2)
        }
    except Exception as e:
        logger.error(f"KPI summary calculation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/latency", dependencies=[Depends(verify_api_key)])
async def get_latency_metrics(days: int = 30, db: Session = Depends(get_db)):
    """
    Calculates latency metrics including averages, p50, p95, p99,
    and historical latency buckets.
    """
    try:
        since_date = datetime.now(timezone.utc) - timedelta(days=days)
        traces = db.query(Trace).filter(Trace.timestamp >= since_date, Trace.success == True).all()
        
        total_latencies = [t.total_time_ms for t in traces]
        retrieval_latencies = [t.retrieval_time_ms for t in traces]
        generation_latencies = [t.generation_time_ms for t in traces]
        
        # Calculate historical timeline data (daily)
        timeline_data = {}
        for t in traces:
            date_str = t.timestamp.strftime("%Y-%m-%d")
            if date_str not in timeline_data:
                timeline_data[date_str] = []
            timeline_data[date_str].append(t.total_time_ms)
            
        history = []
        for date, lats in sorted(timeline_data.items()):
            history.append({
                "date": date,
                "avg": round(sum(lats) / len(lats), 2),
                "p50": round(calculate_percentile(lats, 0.50), 2),
                "p95": round(calculate_percentile(lats, 0.95), 2)
            })

        return {
            "overall": {
                "avg": round(sum(total_latencies) / len(total_latencies), 2) if total_latencies else 0.0,
                "p50": round(calculate_percentile(total_latencies, 0.50), 2),
                "p95": round(calculate_percentile(total_latencies, 0.95), 2),
                "p99": round(calculate_percentile(total_latencies, 0.99), 2),
            },
            "retrieval": {
                "avg": round(sum(retrieval_latencies) / len(retrieval_latencies), 2) if retrieval_latencies else 0.0,
                "p50": round(calculate_percentile(retrieval_latencies, 0.50), 2),
                "p95": round(calculate_percentile(retrieval_latencies, 0.95), 2)
            },
            "generation": {
                "avg": round(sum(generation_latencies) / len(generation_latencies), 2) if generation_latencies else 0.0,
                "p50": round(calculate_percentile(generation_latencies, 0.50), 2),
                "p95": round(calculate_percentile(generation_latencies, 0.95), 2)
            },
            "history": history
        }
    except Exception as e:
        logger.error(f"Latency metrics execution failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/cost", dependencies=[Depends(verify_api_key)])
async def get_cost_metrics(days: int = 30, db: Session = Depends(get_db)):
    """
    Computes cost statistics (cost per request, user, model, spend trend timeline, token consumption).
    """
    try:
        since_date = datetime.now(timezone.utc) - timedelta(days=days)
        traces = db.query(Trace).filter(Trace.timestamp >= since_date).all()
        
        # Aggregations
        total_cost = sum(t.total_cost for t in traces)
        total_tokens = sum(t.input_tokens + t.output_tokens for t in traces)
        input_tokens = sum(t.input_tokens for t in traces)
        output_tokens = sum(t.output_tokens for t in traces)
        
        # Group by Model
        model_breakdown = {}
        for t in traces:
            model = t.model_name or "unknown"
            if model not in model_breakdown:
                model_breakdown[model] = {"cost": 0.0, "tokens": 0, "requests": 0}
            model_breakdown[model]["cost"] += t.total_cost
            model_breakdown[model]["tokens"] += (t.input_tokens + t.output_tokens)
            model_breakdown[model]["requests"] += 1
            
        # Group by Date
        spend_trend = {}
        for t in traces:
            date_str = t.timestamp.strftime("%Y-%m-%d")
            if date_str not in spend_trend:
                spend_trend[date_str] = {"cost": 0.0, "tokens": 0}
            spend_trend[date_str]["cost"] += t.total_cost
            spend_trend[date_str]["tokens"] += (t.input_tokens + t.output_tokens)
            
        sorted_trend = []
        for date, val in sorted(spend_trend.items()):
            sorted_trend.append({
                "date": date,
                "cost": round(val["cost"], 6),
                "tokens": val["tokens"]
            })
            
        # Simple linear regression forecasting for the next 7 days
        forecast = []
        if len(sorted_trend) >= 3:
            # Simple average growth rate forecast
            costs = [x["cost"] for x in sorted_trend]
            avg_daily = sum(costs) / len(costs)
            last_date = datetime.strptime(sorted_trend[-1]["date"], "%Y-%m-%d")
            
            for i in range(1, 8):
                f_date = (last_date + timedelta(days=i)).strftime("%Y-%m-%d")
                forecast.append({
                    "date": f_date,
                    "cost": round(avg_daily * (1.0 + (i * 0.02)), 6)  # Add minor 2% compounding growth
                })

        return {
            "total_cost": round(total_cost, 6),
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "avg_cost_per_request": round(total_cost / len(traces), 6) if traces else 0.0,
            "model_breakdown": [
                {
                    "model": m,
                    "cost": round(v["cost"], 6),
                    "tokens": v["tokens"],
                    "requests": v["requests"]
                }
                for m, v in model_breakdown.items()
            ],
            "spend_trend": sorted_trend,
            "forecast": forecast
        }
    except Exception as e:
        logger.error(f"Cost metrics aggregation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retrieval", dependencies=[Depends(verify_api_key)])
async def get_retrieval_metrics(days: int = 30, db: Session = Depends(get_db)):
    """
    Computes retrieval success rates, empty retrievals, top failed queries,
    and similarity distributions.
    """
    try:
        since_date = datetime.now(timezone.utc) - timedelta(days=days)
        traces = db.query(Trace).filter(Trace.timestamp >= since_date).all()
        
        # Calculate retrieval success (any trace with retrieved chunks and retrieval_time > 0)
        total_requests = len(traces)
        if total_requests == 0:
            return {
                "success_rate": 100.0,
                "empty_retrievals": 0,
                "failed_queries": [],
                "most_retrieved_documents": [],
                "similarity_scores": []
            }
            
        empty_retrievals = 0
        similarity_scores = []
        failed_queries = []
        
        for t in traces:
            # Query chunks retrieved for this trace
            chunks = db.query(RetrievedChunk).filter(RetrievedChunk.trace_id == t.id).all()
            if not chunks:
                empty_retrievals += 1
                failed_queries.append({
                    "trace_id": t.id,
                    "query": t.query,
                    "reason": "Zero chunks retrieved",
                    "timestamp": t.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                })
            else:
                for c in chunks:
                    similarity_scores.append(c.similarity_score)
                # If similarity score is very low (e.g. avg score < 0.25)
                avg_score = sum(c.similarity_score for c in chunks) / len(chunks)
                if avg_score < 0.25:
                    failed_queries.append({
                        "trace_id": t.id,
                        "query": t.query,
                        "reason": f"Low relevance (avg: {round(avg_score, 2)})",
                        "timestamp": t.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
        # Group top retrieved documents
        top_docs_query = db.query(
            RetrievedChunk.document_id,
            RetrievedChunk.document_source,
            func.count(RetrievedChunk.id).label("cnt")
        ).filter(RetrievedChunk.trace_id.in_([t.id for t in traces])).group_by(
            RetrievedChunk.document_id,
            RetrievedChunk.document_source
        ).order_by(func.count(RetrievedChunk.id).desc()).limit(10).all()
        
        most_retrieved = [
            {"document_id": d[0], "source": d[1], "frequency": d[2]}
            for d in top_docs_query
        ]
        
        success_rate = ((total_requests - empty_retrievals) / total_requests) * 100
        
        return {
            "success_rate": round(success_rate, 2),
            "empty_retrievals": empty_retrievals,
            "failed_queries": failed_queries[:10],  # Return top 10 failed queries
            "most_retrieved_documents": most_retrieved,
            "similarity_scores": [round(s, 3) for s in similarity_scores]
        }
    except Exception as e:
        logger.error(f"Retrieval metrics generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

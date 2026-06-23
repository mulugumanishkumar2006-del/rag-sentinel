import logging
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import Dict, Any, List

from app.database.session import get_db
from app.api.v1.chat import verify_api_key
from app.models.evaluation import Evaluation

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/stats", dependencies=[Depends(verify_api_key)])
async def get_evaluation_stats(days: int = 30, db: Session = Depends(get_db)):
    """
    Computes average evaluation scores and tracks performance drift over time.
    """
    try:
        since_date = datetime.now(timezone.utc) - timedelta(days=days)
        evals = db.query(Evaluation).filter(Evaluation.timestamp >= since_date).all()
        
        if not evals:
            return {
                "overall_averages": {
                    "faithfulness": 0.0,
                    "relevance": 0.0,
                    "groundedness": 0.0,
                    "hallucination": 0.0,
                    "completeness": 0.0
                },
                "drift_timeline": []
            }
            
        # Calculate overall averages
        totals = {}
        counts = {}
        for e in evals:
            name = e.metric_name
            if name not in totals:
                totals[name] = 0.0
                counts[name] = 0
            totals[name] += e.score
            counts[name] += 1
            
        overall_averages = {
            name: round(totals[name] / counts[name], 2)
            for name in totals
        }
        
        # Calculate daily averages for timeline (drift detection)
        daily_buckets = {}
        for e in evals:
            date_str = e.timestamp.strftime("%Y-%m-%d")
            metric = e.metric_name
            
            if date_str not in daily_buckets:
                daily_buckets[date_str] = {}
            if metric not in daily_buckets[date_str]:
                daily_buckets[date_str][metric] = []
                
            daily_buckets[date_str][metric].append(e.score)
            
        drift_timeline = []
        for date_str, metrics in sorted(daily_buckets.items()):
            row = {"date": date_str}
            for metric, scores in metrics.items():
                row[metric] = round(sum(scores) / len(scores), 2)
            drift_timeline.append(row)
            
        return {
            "overall_averages": overall_averages,
            "drift_timeline": drift_timeline
        }
        
    except Exception as e:
        logger.error(f"Failed to fetch evaluation stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch evaluation stats: {str(e)}"
        )

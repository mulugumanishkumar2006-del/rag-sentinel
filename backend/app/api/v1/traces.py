import logging
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.database.session import get_db
from app.api.v1.chat import verify_api_key
from app.models.trace import Trace, Span, RetrievedChunk
from app.models.evaluation import Evaluation
from app.schemas.api_schemas import TraceSummaryResponse, TraceDetailResponse, SpanResponse, RetrievedDocumentSummary, EvaluationSummary

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/", response_model=List[TraceSummaryResponse], dependencies=[Depends(verify_api_key)])
async def list_traces(
    limit: int = 50,
    offset: int = 0,
    session_id: str = None,
    db: Session = Depends(get_db)
):
    """
    Retrieves a list of execution traces, with optional filtering and pagination.
    """
    try:
        query = db.query(Trace)
        if session_id:
            query = query.filter(Trace.session_id == session_id)
            
        traces = query.order_by(Trace.timestamp.desc()).offset(offset).limit(limit).all()
        return traces
    except Exception as e:
        logger.error(f"Failed to fetch traces: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch traces: {str(e)}"
        )


@router.get("/{trace_id}", response_model=TraceDetailResponse, dependencies=[Depends(verify_api_key)])
async def get_trace_details(trace_id: str, db: Session = Depends(get_db)):
    """
    Fetches comprehensive information for a single trace, including span trees,
    retrieved documents, and quality scores. Used for deep observability drill-down.
    """
    try:
        trace = db.query(Trace).filter(Trace.id == trace_id).first()
        if not trace:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Trace with ID {trace_id} not found."
            )
            
        spans = db.query(Span).filter(Span.trace_id == trace_id).order_by(Span.start_time.asc()).all()
        chunks = db.query(RetrievedChunk).filter(RetrievedChunk.trace_id == trace_id).order_by(RetrievedChunk.chunk_index.asc()).all()
        evals = db.query(Evaluation).filter(Evaluation.trace_id == trace_id).all()
        
        # Map objects to response
        formatted_chunks = [
            RetrievedDocumentSummary(
                id=c.document_id,
                content=c.content,
                score=c.similarity_score,
                chunk_index=c.chunk_index,
                document_source=c.document_source
            )
            for c in chunks
        ]
        
        formatted_evals = [
            EvaluationSummary(
                metric_name=e.metric_name,
                score=e.score,
                reasoning=e.reasoning,
                judge_name=e.judge_name
            )
            for e in evals
        ]
        
        formatted_spans = [
            SpanResponse(
                id=s.id,
                parent_span_id=s.parent_span_id,
                name=s.name,
                type=s.type,
                start_time=s.start_time,
                end_time=s.end_time,
                duration_ms=s.duration_ms,
                input_data=s.input_data,
                output_data=s.output_data
            )
            for s in spans
        ]
        
        return TraceDetailResponse(
            trace=TraceSummaryResponse.model_validate(trace),
            spans=formatted_spans,
            retrieved_chunks=formatted_chunks,
            evaluations=formatted_evals
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving trace details: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving trace details: {str(e)}"
        )

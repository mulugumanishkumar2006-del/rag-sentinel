import logging
from datetime import datetime, timezone
from typing import Dict, Any, List
from sqlalchemy.orm import Session
from app.models.trace import Trace, Span, RetrievedChunk
from app.models.evaluation import Evaluation
from app.config import settings

logger = logging.getLogger(__name__)

class TraceLogger:
    def __init__(self):
        # Configure Langfuse if keys are set
        self.langfuse = None
        if settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY:
            try:
                from langfuse import Langfuse
                logger.info("Initializing Langfuse tracing client")
                self.langfuse = Langfuse(
                    public_key=settings.LANGFUSE_PUBLIC_KEY,
                    secret_key=settings.LANGFUSE_SECRET_KEY,
                    host=settings.LANGFUSE_HOST
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Langfuse client: {e}")

    def log_external_trace(self, state: Dict[str, Any]):
        """
        Sends trace details to Langfuse if enabled.
        """
        if not self.langfuse:
            return
            
        try:
            # Create a Langfuse trace
            trace_id = state.get("trace_id")
            lf_trace = self.langfuse.trace(
                id=trace_id,
                name="rag_sentinel_pipeline",
                user_id=state.get("session_id"),
                metadata={
                    "prompt_version": state.get("prompt_version"),
                    "model_name": state.get("model_name"),
                },
                input=state.get("query"),
                output=state.get("response")
            )
            
            # Add spans to the trace
            for s in state.get("spans", []):
                lf_trace.span(
                    id=s.get("id"),
                    name=s.get("name"),
                    start_time=s.get("start_time"),
                    end_time=s.get("end_time"),
                    input=s.get("input_data"),
                    output=s.get("output_data"),
                    metadata={"span_type": s.get("type")}
                )
        except Exception as e:
            logger.error(f"Error logging to Langfuse: {e}")

    def save_trace_to_db(self, db: Session, state: Dict[str, Any]) -> Trace:
        """
        Saves the execution trace, inner spans, retrieved chunks, and evaluations
        to the PostgreSQL database.
        """
        try:
            # 1. Create and Save Trace
            trace_record = Trace(
                id=state.get("trace_id"),
                session_id=state.get("session_id"),
                query=state.get("query"),
                response=state.get("response"),
                prompt_version=state.get("prompt_version"),
                model_name=state.get("model_name"),
                input_tokens=state.get("input_tokens", 0),
                output_tokens=state.get("output_tokens", 0),
                total_cost=state.get("total_cost", 0.0),
                retrieval_time_ms=state.get("retrieval_time_ms", 0.0),
                generation_time_ms=state.get("generation_time_ms", 0.0),
                total_time_ms=state.get("total_time_ms", 0.0),
                success=state.get("success", True),
                error_message=state.get("error_message")
            )
            db.add(trace_record)
            
            # 2. Add Spans
            for span_data in state.get("spans", []):
                span_record = Span(
                    id=span_data.get("id"),
                    trace_id=trace_record.id,
                    parent_span_id=span_data.get("parent_span_id"),
                    name=span_data.get("name"),
                    type=span_data.get("type"),
                    start_time=span_data.get("start_time"),
                    end_time=span_data.get("end_time"),
                    duration_ms=span_data.get("duration_ms", 0.0),
                    input_data=span_data.get("input_data"),
                    output_data=span_data.get("output_data")
                )
                db.add(span_record)

            # 3. Add Retrieved Chunks
            for chunk_data in state.get("retrieved_documents", []):
                chunk_record = RetrievedChunk(
                    trace_id=trace_record.id,
                    document_id=chunk_data.get("id", "unknown"),
                    content=chunk_data.get("content", ""),
                    similarity_score=chunk_data.get("score", 0.0),
                    chunk_index=chunk_data.get("chunk_index", 0),
                    document_source=chunk_data.get("metadata", {}).get("source", "unknown")
                )
                db.add(chunk_record)

            # 4. Add Evaluations (if already run during pipeline)
            for eval_data in state.get("evaluations", []):
                eval_record = Evaluation(
                    trace_id=trace_record.id,
                    metric_name=eval_data.get("metric_name"),
                    score=eval_data.get("score"),
                    reasoning=eval_data.get("reasoning"),
                    judge_name=eval_data.get("judge_name")
                )
                db.add(eval_record)

            # Commit everything in a single transaction
            db.commit()
            db.refresh(trace_record)
            
            # Log externally to Langfuse asynchronously if enabled
            self.log_external_trace(state)
            
            return trace_record
            
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to save trace to Postgres: {e}")
            raise e

# Singleton instance
trace_logger = TraceLogger()

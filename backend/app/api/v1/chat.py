import logging
import uuid
from fastapi import APIRouter, Depends, HTTPException, Header, status
from sqlalchemy.orm import Session
from typing import List, Dict, Any

from app.database.session import get_db
from app.config import settings
from app.schemas.api_schemas import DocumentIngestRequest, IngestResponse, ChatRequest, ChatResponse
from app.retrieval.vector_store import vector_store
from app.services.rag_pipeline import run_rag_pipeline
from app.services.evaluator import evaluator_engine
from app.services.trace_logger import trace_logger

logger = logging.getLogger(__name__)

router = APIRouter()

# API Key dependency
def verify_api_key(x_api_key: str = Header(..., description="API Key for Authorization")):
    if x_api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid API Key"
        )
    return x_api_key


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_documents(payload: DocumentIngestRequest):
    """
    Ingests and embeds document chunks into the ChromaDB vector database.
    """
    try:
        if len(payload.texts) != len(payload.metadatas) or len(payload.texts) != len(payload.ids):
            raise HTTPException(
                status_code=400,
                detail="Mismatched lengths of texts, metadatas, or ids lists."
            )
            
        vector_store.add_documents(
            texts=payload.texts,
            metadatas=payload.metadatas,
            ids=payload.ids
        )
        return IngestResponse(
            success=True,
            count=len(payload.texts),
            message=f"Successfully ingested {len(payload.texts)} documents into the vector store."
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
async def chat_query(payload: ChatRequest, db: Session = Depends(get_db)):
    """
    Main RAG endpoint. Executes retrieval, reranking, prompt construction, LLM generation,
    then evaluates response quality and stores the complete execution trace in PostgreSQL.
    """
    try:
        # 1. Run RAG Pipeline Graph
        state = run_rag_pipeline(
            query=payload.query,
            session_id=payload.session_id,
            prompt_version=payload.prompt_version
        )
        
        # If pipeline failed early, skip evaluation
        if not state.get("success", False):
            # Write failed trace to DB
            trace_logger.save_trace_to_db(db, state)
            raise HTTPException(
                status_code=500,
                detail=f"RAG Pipeline execution failed: {state.get('error_message')}"
            )
            
        # 2. Run Evaluations
        # In production, this can run asynchronously via background tasks or Celery,
        # but running synchronously ensures the API response includes quality evaluations.
        try:
            eval_metrics = evaluator_engine.run_all_evals(
                query=state["query"],
                context_docs=state["retrieved_documents"],
                response=state["response"]
            )
            state["evaluations"] = eval_metrics
        except Exception as eval_err:
            logger.error(f"Response evaluation failed: {eval_err}")
            state["evaluations"] = []

        # 3. Save Trace to PostgreSQL & Langfuse
        trace_logger.save_trace_to_db(db, state)
        
        # 4. Map output to schema
        retrieved_docs_formatted = [
            {
                "id": doc.get("id"),
                "content": doc.get("content"),
                "score": doc.get("score"),
                "chunk_index": doc.get("chunk_index"),
                "document_source": doc.get("metadata", {}).get("source", "unknown")
            }
            for doc in state.get("retrieved_documents", [])
        ]
        
        return ChatResponse(
            trace_id=state["trace_id"],
            session_id=state["session_id"],
            query=state["query"],
            response=state["response"],
            model_name=state["model_name"],
            prompt_version=state["prompt_version"],
            total_cost=state["total_cost"],
            retrieval_time_ms=state["retrieval_time_ms"],
            generation_time_ms=state["generation_time_ms"],
            total_time_ms=state["total_time_ms"],
            success=state["success"],
            retrieved_documents=retrieved_docs_formatted,
            evaluations=state["evaluations"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat request processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred in RAG pipeline: {str(e)}"
        )

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

# --- Ingestion Schemas ---
class DocumentIngestRequest(BaseModel):
    texts: List[str] = Field(..., description="List of document text contents to insert.")
    metadatas: List[Dict[str, Any]] = Field(..., description="List of metadata dictionaries corresponding to each document.")
    ids: List[str] = Field(..., description="List of unique identifiers for the documents.")

class IngestResponse(BaseModel):
    success: bool
    count: int
    message: str

# --- Chat & RAG Schemas ---
class ChatRequest(BaseModel):
    query: str = Field(..., description="The user question to run through the RAG pipeline.")
    session_id: Optional[str] = Field(None, description="Optional conversation session ID to group requests.")
    prompt_version: str = Field("v1.0", description="The prompt template version to execute (e.g. v1.0 or v2.0).")

class EvaluationSummary(BaseModel):
    metric_name: str
    score: float
    reasoning: Optional[str] = None
    judge_name: Optional[str] = None

class RetrievedDocumentSummary(BaseModel):
    id: str
    content: str
    score: float
    chunk_index: int
    document_source: Optional[str] = None

class ChatResponse(BaseModel):
    trace_id: str
    session_id: str
    query: str
    response: str
    model_name: str
    prompt_version: str
    total_cost: float
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    success: bool
    retrieved_documents: List[RetrievedDocumentSummary]
    evaluations: List[EvaluationSummary]

# --- Traces & Spans Schemas ---
class TraceSummaryResponse(BaseModel):
    id: str
    session_id: Optional[str] = None
    query: str
    response: Optional[str] = None
    prompt_version: Optional[str] = None
    model_name: Optional[str] = None
    input_tokens: int
    output_tokens: int
    total_cost: float
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    success: bool
    timestamp: datetime

    class Config:
        from_attributes = True

class SpanResponse(BaseModel):
    id: str
    parent_span_id: Optional[str] = None
    name: str
    type: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    input_data: Optional[Any] = None
    output_data: Optional[Any] = None

    class Config:
        from_attributes = True

class TraceDetailResponse(BaseModel):
    trace: TraceSummaryResponse
    spans: List[SpanResponse]
    retrieved_chunks: List[RetrievedDocumentSummary]
    evaluations: List[EvaluationSummary]

# --- Benchmarking Schemas ---
class BenchmarkCreateRequest(BaseModel):
    question: str
    ground_truth: str
    expected_answer: Optional[str] = None
    reference_docs: List[str]

class BenchmarkTestCaseResponse(BaseModel):
    id: str
    question: str
    ground_truth: str
    expected_answer: Optional[str] = None
    reference_docs: List[str]

    class Config:
        from_attributes = True

class BenchmarkRunSummary(BaseModel):
    id: str
    commit_sha: Optional[str] = None
    branch: Optional[str] = None
    run_timestamp: datetime
    total_cases: int
    avg_faithfulness: float
    avg_relevance: float
    hallucination_rate: float
    p95_latency_ms: float
    retrieval_success_rate: float
    passed_gate: bool
    report_data: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True

import uuid
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, Text, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database.session import Base

class Trace(Base):
    __tablename__ = "traces"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String(100), index=True, nullable=True)
    query = Column(Text, nullable=False)
    response = Column(Text, nullable=True)
    prompt_version = Column(String(50), nullable=True)
    model_name = Column(String(100), nullable=True)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    total_cost = Column(Float, default=0.0)
    retrieval_time_ms = Column(Float, default=0.0)
    generation_time_ms = Column(Float, default=0.0)
    total_time_ms = Column(Float, default=0.0)
    success = Column(Boolean, default=True)
    error_message = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    spans = relationship("Span", back_populates="trace", cascade="all, delete-orphan")
    retrieved_chunks = relationship("RetrievedChunk", back_populates="trace", cascade="all, delete-orphan")
    evaluations = relationship("Evaluation", back_populates="trace", cascade="all, delete-orphan")

class Span(Base):
    __tablename__ = "spans"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    trace_id = Column(String(36), ForeignKey("traces.id", ondelete="CASCADE"), nullable=False)
    parent_span_id = Column(String(36), nullable=True)
    name = Column(String(100), nullable=False)  # e.g., "vector_search", "prompt_rendering", "llm_generate"
    type = Column(String(50), nullable=False)  # e.g., "retrieval", "llm", "rerank", "chain"
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=False)
    duration_ms = Column(Float, nullable=False)
    input_data = Column(JSON, nullable=True)
    output_data = Column(JSON, nullable=True)

    # Relationships
    trace = relationship("Trace", back_populates="spans")

class RetrievedChunk(Base):
    __tablename__ = "retrieved_chunks"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    trace_id = Column(String(36), ForeignKey("traces.id", ondelete="CASCADE"), nullable=False)
    document_id = Column(String(100), nullable=False)
    content = Column(Text, nullable=False)
    similarity_score = Column(Float, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    document_source = Column(String(255), nullable=True)

    # Relationships
    trace = relationship("Trace", back_populates="retrieved_chunks")

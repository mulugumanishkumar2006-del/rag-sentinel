import uuid
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, Text, JSON
from datetime import datetime, timezone
from app.database.session import Base

class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    commit_sha = Column(String(100), nullable=True)
    branch = Column(String(100), nullable=True)
    run_timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    total_cases = Column(Integer, nullable=False)
    avg_faithfulness = Column(Float, nullable=False)
    avg_relevance = Column(Float, nullable=False)
    hallucination_rate = Column(Float, nullable=False)
    p95_latency_ms = Column(Float, nullable=False)
    retrieval_success_rate = Column(Float, nullable=False)
    passed_gate = Column(Boolean, default=True)
    report_data = Column(JSON, nullable=True)  # Store detail test cases breakdown as JSON

class BenchmarkTestCase(Base):
    __tablename__ = "benchmark_test_cases"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    question = Column(Text, nullable=False)
    ground_truth = Column(Text, nullable=False)
    expected_answer = Column(Text, nullable=True)
    reference_docs = Column(JSON, nullable=False)  # List of dicts or list of strings

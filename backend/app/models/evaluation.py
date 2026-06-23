import uuid
from sqlalchemy import Column, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database.session import Base

class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    trace_id = Column(String(36), ForeignKey("traces.id", ondelete="CASCADE"), nullable=False)
    metric_name = Column(String(100), nullable=False)  # e.g., "faithfulness", "answer_relevance", "hallucination"
    score = Column(Float, nullable=False)
    reasoning = Column(Text, nullable=True)
    judge_name = Column(String(100), nullable=True)  # e.g., "gpt-4o-mini-judge"
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    trace = relationship("Trace", back_populates="evaluations")

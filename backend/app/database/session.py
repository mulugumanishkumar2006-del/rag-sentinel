import logging
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.exc import OperationalError
from app.config import settings

logger = logging.getLogger(__name__)

# Try to connect to PostgreSQL. If it fails, fallback to local SQLite.
db_url = settings.DATABASE_URL
engine = None

try:
    # Use a short timeout of 2 seconds to check if PostgreSQL is reachable
    temp_args = {"connect_timeout": 2} if "postgresql" in db_url else {}
    temp_engine = create_engine(db_url, connect_args=temp_args)
    conn = temp_engine.connect()
    conn.close()
    temp_engine.dispose()
    
    logger.info("Successfully connected to PostgreSQL database.")
    engine = create_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20
    )
except (OperationalError, Exception) as e:
    logger.warning(
        f"PostgreSQL connection to {db_url} failed: {e}. "
        "RAG Sentinel is falling back to a local SQLite database (sqlite:///./sentinel.db) for development."
    )
    fallback_url = "sqlite:///./sentinel.db"
    engine = create_engine(
        fallback_url,
        connect_args={"check_same_thread": False}  # Needed for SQLite in multi-threaded FastAPI
    )

# Create sessionmaker
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Declarative base class for models
Base = declarative_base()

def get_db():
    """
    FastAPI dependency that provides a transactional database session.
    Automatically closes the session after the request is finished.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """
    Creates all database tables defined in the SQLAlchemy models.
    """
    # Import models here to register them with Base
    import app.models.trace
    import app.models.evaluation
    import app.models.benchmark
    Base.metadata.create_all(bind=engine)

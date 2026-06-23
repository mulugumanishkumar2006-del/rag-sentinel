import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, Counter, Histogram
# pyrefly: ignore [missing-import]
import redis

from app.config import settings
from app.database.session import init_db
from app.api.v1 import chat, traces, metrics, evaluations, benchmark

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Prometheus metrics setup
REQUEST_COUNT = Counter(
    "http_requests_total", 
    "Total HTTP Requests", 
    ["method", "endpoint", "http_status"]
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds", 
    "HTTP Request Duration Seconds", 
    ["endpoint"]
)

# Connect to Redis for Rate Limiting
try:
    logger.info(f"Connecting to Redis at {settings.REDIS_HOST}:{settings.REDIS_PORT}")
    redis_client = redis.Redis(
        host=settings.REDIS_HOST, 
        port=settings.REDIS_PORT, 
        db=0,
        socket_timeout=1.0,
        socket_connect_timeout=1.0
    )
    redis_client.ping()
    logger.info("Successfully connected to Redis.")
except Exception as e:
    logger.warning(f"Could not connect to Redis: {e}. Falling back to in-memory rate limiting.")
    redis_client = None

# Simple in-memory rate limiter fallback
local_rate_limit_db = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions
    logger.info("Initializing RAG Sentinel databases and connections...")
    try:
        init_db()
        logger.info("PostgreSQL database tables initialized successfully.")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}. Ensure PostgreSQL is running.")
    
    yield
    
    # Shutdown actions
    logger.info("Shutting down RAG Sentinel...")

app = FastAPI(
    title="RAG Sentinel Backend",
    description="Enterprise API for RAG Observability, Cost tracking, Latency profiling, and Regression testing.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate Limiting Middleware
@app.middleware("http")
async def rate_limiting_middleware(request: Request, call_next):
    # Exclude documentation or healthchecks from rate limits
    path = request.url.path
    if path in ["/docs", "/openapi.json", "/metrics", "/health"]:
        return await call_next(request)
        
    client_ip = request.client.host if request.client else "unknown"
    limit = settings.RATE_LIMIT_PER_MINUTE
    current_time = int(time.time())
    
    if redis_client:
        try:
            # Redis slide-window rate limiter
            key = f"rate_limit:{client_ip}:{current_time // 60}"
            pipe = redis_client.pipeline()
            pipe.incr(key)
            pipe.expire(key, 60)
            res = pipe.execute()
            request_count = res[0]
            
            if request_count > limit:
                return Response(
                    content="Rate limit exceeded. Try again in a minute.",
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS
                )
        except Exception as e:
            logger.warning(f"Redis rate limiting failed: {e}. Skipping check.")
    else:
        # In-memory simple bucket fallback
        bucket_key = f"{client_ip}:{current_time // 60}"
        local_rate_limit_db[bucket_key] = local_rate_limit_db.get(bucket_key, 0) + 1
        if local_rate_limit_db[bucket_key] > limit:
            return Response(
                content="Rate limit exceeded. Try again in a minute.",
                status_code=status.HTTP_429_TOO_MANY_REQUESTS
            )
            
    return await call_next(request)

# Prometheus Metrics Middleware
@app.middleware("http")
async def prometheus_metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    
    endpoint = request.url.path
    # Capture metrics
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        http_status=response.status_code
    ).inc()
    
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
    
    return response


# --- Prometheus scraping endpoint ---
@app.get("/metrics", tags=["Monitoring"])
def get_metrics():
    """
    Exposes metrics collected by prometheus client.
    """
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- Basic healthcheck endpoint ---
@app.get("/health", tags=["Health"])
@app.get("/api/v1/health", tags=["Health"])
def healthcheck():
    return {"status": "healthy", "timestamp": time.time()}


# --- API Routes Registrations ---
app.include_router(chat.router, prefix="/api/v1/chat", tags=["Chat & RAG Pipeline"])
app.include_router(traces.router, prefix="/api/v1/traces", tags=["Span-Level Tracing"])
app.include_router(metrics.router, prefix="/api/v1/metrics", tags=["Performance Metrics"])
app.include_router(evaluations.router, prefix="/api/v1/evaluations", tags=["Automated Evaluations"])
app.include_router(benchmark.router, prefix="/api/v1/benchmark", tags=["CI/CD Regression Gates"])

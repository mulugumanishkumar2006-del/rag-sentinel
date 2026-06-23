import os

# API Configurations
# Docker network resolves 'backend' internally, local runs resolve to 'localhost'
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "sentinel-secure-secret-key-12345")

# Page Customizations
PAGE_TITLE = "RAG Sentinel"
PAGE_ICON = "🛡️"
LAYOUT = "wide"

import os
import sys
import requests
import json
import logging

logger = logging.getLogger(__name__)

# Load configuration from env
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY", "sentinel-secure-secret-key-12345")
COMMIT_SHA = os.getenv("GITHUB_SHA", "local-dev-commit")
BRANCH_NAME = os.getenv("GITHUB_REF_NAME", "local-dev-branch")

def run_regression_suite():
    url = f"{BACKEND_URL}/api/v1/benchmark/run"
    headers = {
        "X-API-KEY": API_KEY,
        "Content-Type": "application/json"
    }
    params = {
        "commit_sha": COMMIT_SHA,
        "branch": BRANCH_NAME
    }
    
    print("=" * 70)
    print("🚀 Starting RAG Sentinel Regression Testing Suite...")
    print(f"Backend Endpoint: {url}")
    print(f"Commit SHA:       {COMMIT_SHA}")
    print(f"Branch:           {BRANCH_NAME}")
    print("=" * 70)
    
    try:
        response = requests.post(url, headers=headers, params=params, timeout=300) # long timeout for 100 cases
        
        if response.status_code == 401:
            print("❌ Authentication Error: Invalid or missing API Key (X-API-KEY).")
            sys.exit(1)
        elif response.status_code != 200:
            print(f"❌ Server Error: Received HTTP status code {response.status_code}")
            print(response.text)
            sys.exit(1)
            
        result = response.json()
        
        # 1. Print Summary Report
        print("\n" + "=" * 30 + " REGRESSION REPORT " + "=" * 30)
        print(f"Run ID:                  {result['id']}")
        print(f"Timestamp:               {result['run_timestamp']}")
        print(f"Total Evaluated Cases:   {result['total_cases']}")
        print("-" * 70)
        
        # Helper prints with thresholds check status
        f_score = result["avg_faithfulness"]
        r_score = result["avg_relevance"]
        h_rate = result["hallucination_rate"]
        p95_lat = result["p95_latency_ms"]
        ret_rate = result["retrieval_success_rate"]
        
        # Check components
        f_pass = f_score >= 0.85
        h_pass = h_rate <= 0.10
        l_pass = p95_lat <= 4000.0
        r_pass = ret_rate >= 90.0
        
        print(f"Faithfulness Score:      {f_score:.3f}  (Target >= 0.85)  {'[ PASS ]' if f_pass else '[ FAIL ]'}")
        print(f"Answer Relevance Score:  {r_score:.3f}  (Informational)")
        print(f"Hallucination Rate:      {h_rate:.3f}  (Target <= 0.10)  {'[ PASS ]' if h_pass else '[ FAIL ]'}")
        print(f"p95 Latency:             {p95_lat:.2f} ms (Target <= 4000ms) {'[ PASS ]' if l_pass else '[ FAIL ]'}")
        print(f"Retrieval Success Rate:  {ret_rate:.2f}% (Target >= 90.0%)  {'[ PASS ]' if r_pass else '[ FAIL ]'}")
        print("-" * 70)
        
        # 2. Assert Quality Gate Status
        passed_gate = result["passed_gate"]
        if passed_gate:
            print("\n✅ SUCCESS: RAG Sentinel quality gates satisfied. Build PASSED.")
            print("=" * 70 + "\n")
            sys.exit(0)
        else:
            print("\n❌ FAILURE: RAG Sentinel quality gate conditions violated. Build FAILED.")
            print("Review the failing thresholds listed above.")
            print("=" * 70 + "\n")
            sys.exit(1)
            
    except requests.exceptions.Timeout:
        print("❌ Error: Connection timed out. Make sure the database is seeded and the server has resources.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Connection Error: Could not connect to RAG Sentinel Backend. Details: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_regression_suite()

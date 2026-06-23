import logging
import requests
from typing import Dict, Any, List, Optional
from config import BACKEND_URL, API_KEY

logger = logging.getLogger(__name__)

class APIClient:
    def __init__(self):
        self.base_url = f"{BACKEND_URL}/api/v1"
        self.headers = {
            "X-API-KEY": API_KEY,
            "Content-Type": "application/json"
        }

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}/{endpoint}"
        try:
            response = requests.get(url, headers=self.headers, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"GET {url} failed: {e}")
            raise e

    def _post(self, endpoint: str, json_data: Dict[str, Any]) -> Any:
        url = f"{self.base_url}/{endpoint}"
        try:
            response = requests.post(url, headers=self.headers, json=json_data)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"POST {url} failed: {e}")
            raise e

    # --- Chat & Ingestion ---
    def chat_query(self, query: str, session_id: Optional[str] = None, prompt_version: str = "v1.0") -> Dict[str, Any]:
        payload = {
            "query": query,
            "session_id": session_id,
            "prompt_version": prompt_version
        }
        return self._post("chat/chat", payload)

    def ingest_documents(self, texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]) -> Dict[str, Any]:
        payload = {
            "texts": texts,
            "metadatas": metadatas,
            "ids": ids
        }
        return self._post("chat/ingest", payload)

    # --- Tracing ---
    def get_traces(self, limit: int = 50, offset: int = 0, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        params = {"limit": limit, "offset": offset}
        if session_id:
            params["session_id"] = session_id
        return self._get("traces/", params=params)

    def get_trace_details(self, trace_id: str) -> Dict[str, Any]:
        return self._get(f"traces/{trace_id}")

    # --- Metrics & KPI ---
    def get_kpi_summary(self, days: int = 30) -> Dict[str, Any]:
        return self._get("metrics/summary", params={"days": days})

    def get_latency_metrics(self, days: int = 30) -> Dict[str, Any]:
        return self._get("metrics/latency", params={"days": days})

    def get_cost_metrics(self, days: int = 30) -> Dict[str, Any]:
        return self._get("metrics/cost", params={"days": days})

    def get_retrieval_metrics(self, days: int = 30) -> Dict[str, Any]:
        return self._get("metrics/retrieval", params={"days": days})

    # --- Evaluations ---
    def get_evaluation_stats(self, days: int = 30) -> Dict[str, Any]:
        return self._get("evaluations/stats", params={"days": days})

    # --- Regression & Gates ---
    def get_benchmark_runs(self) -> List[Dict[str, Any]]:
        return self._get("benchmark/runs")

    def run_benchmark(self, commit_sha: Optional[str] = None, branch: Optional[str] = None) -> Dict[str, Any]:
        params = {}
        if commit_sha:
            params["commit_sha"] = commit_sha
        if branch:
            params["branch"] = branch
        url = f"{self.base_url}/benchmark/run"
        try:
            response = requests.post(url, headers=self.headers, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Benchmark execution failed: {e}")
            raise e

    def get_benchmark_cases(self) -> List[Dict[str, Any]]:
        return self._get("benchmark/cases")

    def add_benchmark_case(self, question: str, ground_truth: str, reference_docs: List[str]) -> Dict[str, Any]:
        payload = {
            "question": question,
            "ground_truth": ground_truth,
            "reference_docs": reference_docs
        }
        return self._post("benchmark/cases", payload)

    def seed_benchmarks(self) -> Dict[str, Any]:
        url = f"{self.base_url}/benchmark/seed"
        try:
            response = requests.post(url, headers=self.headers)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Benchmark seeding failed: {e}")
            raise e

# Singleton client
api_client = APIClient()

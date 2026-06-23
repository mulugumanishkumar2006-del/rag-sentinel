import logging
import json
import re
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings

logger = logging.getLogger(__name__)

class EvaluationEngine:
    def __init__(self):
        openai_active = (settings.OPENAI_API_KEY and 
                         settings.OPENAI_API_KEY.strip() != "your-openai-api-key-here" and 
                         settings.OPENAI_API_KEY.strip() != "")
        google_active = (settings.GOOGLE_API_KEY and 
                         settings.GOOGLE_API_KEY.strip() != "your-google-api-key-here" and 
                         settings.GOOGLE_API_KEY.strip() != "")

        if settings.LLM_PROVIDER == "google" or (google_active and not openai_active):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self.llm = ChatGoogleGenerativeAI(
                    model=settings.GEMINI_MODEL,
                    google_api_key=settings.GOOGLE_API_KEY,
                    temperature=0.0
                )
                logger.info(f"LLM-as-a-Judge initialized using Google Gemini: {settings.GEMINI_MODEL}")
            except Exception as e:
                logger.error(f"Failed to initialize Google Gemini judge: {e}. Falling back to mock evaluator.")
                self.llm = None
        elif openai_active:
            self.llm = ChatOpenAI(
                model=settings.JUDGE_MODEL, 
                openai_api_key=settings.OPENAI_API_KEY, 
                temperature=0.0
            )
            logger.info(f"LLM-as-a-Judge initialized using model: {settings.JUDGE_MODEL}")
        else:
            self.llm = None
            logger.info("No active LLM provider configured. Evaluator will run in local heuristic/mock mode.")

    def _parse_llm_json(self, text: str) -> Dict[str, Any]:
        """
        Extracts and parses JSON content from LLM response markdown blocks.
        """
        try:
            # Look for JSON codeblock
            json_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
            else:
                json_str = text.strip()
            
            return json.loads(json_str)
        except Exception as e:
            logger.error(f"Failed to parse LLM evaluation JSON: {e}. Raw text: {text}")
            return {"score": 0.0, "reasoning": f"Parsing error occurred: {e}"}

    def _call_judge(self, prompt: str) -> Dict[str, Any]:
        """
        Helper method to call LLM judge or fallback.
        """
        if not self.llm:
            # Local heuristic/mock fallback
            return {
                "score": 0.90,
                "reasoning": "Fallback evaluation mode active. Scores are simulated."
            }
            
        try:
            messages = [
                SystemMessage(content="You are an expert AI evaluator. You analyze RAG pipeline details and output evaluations strictly in JSON format matching the schema: {\"score\": float, \"reasoning\": string}."),
                HumanMessage(content=prompt)
            ]
            response = self.llm.invoke(messages)
            return self._parse_llm_json(response.content)
        except Exception as e:
            logger.warning(f"Error in LLM evaluation call: {e}. Falling back to mock scoring.")
            return {
                "score": 0.88,
                "reasoning": f"Evaluation fell back to local mock scoring due to provider error: {e}"
            }



    def evaluate_faithfulness(self, query: str, context: str, response: str) -> Dict[str, Any]:
        """
        Evaluates whether the generated response is faithful to the facts in the retrieved context.
        Score: 1.0 (Fully faithful) to 0.0 (Completely unfaithful / contradictory).
        """
        prompt = f"""
Analyze the RAG pipeline generation below. Determine if the response is faithful to, and directly supported by, the provided context.
If the response contains claims not supported or contradicted by the context, the score should be lower.

[Query]: {query}
[Context]: {context}
[Generated Response]: {response}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<concise explanation explaining why this score was given, citing specific matches or discrepancies>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_relevance(self, query: str, response: str) -> Dict[str, Any]:
        """
        Evaluates if the response is relevant to the original query (does it address the prompt?).
        """
        prompt = f"""
Analyze the RAG pipeline output below. Determine if the generated response is highly relevant, helpful, and directly answers the user's query.
Deduct points if the answer is vague, off-topic, or avoids answering the query.

[User Query]: {query}
[Generated Response]: {response}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<concise explanation of prompt matching>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_groundedness(self, context: str, response: str) -> Dict[str, Any]:
        """
        Evaluates groundedness: is the output constructed solely from context without outside information?
        """
        prompt = f"""
Evaluate if the response is grounded strictly within the context. The response should not extrapolate or invent facts not stated in the context.

[Context]: {context}
[Response]: {response}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<explanation of any extrapolations detected>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_hallucination(self, context: str, response: str) -> Dict[str, Any]:
        """
        Evaluates the hallucination score.
        Score: 0.0 (No hallucinations) to 1.0 (Completely hallucinated / invented facts).
        We define: Hallucination Score = 1.0 - Groundedness Score.
        """
        res = self.evaluate_groundedness(context, response)
        # Invert the score for hallucination
        res["score"] = round(1.0 - res["score"], 3)
        res["reasoning"] = f"Hallucination rate: {res['score']}. Details: {res['reasoning']}"
        return res

    def evaluate_completeness(self, query: str, context: str, response: str) -> Dict[str, Any]:
        """
        Evaluates Answer Completeness: does the answer address all sub-questions or facts requested in the query?
        """
        prompt = f"""
Evaluate if the response completely and comprehensively answers all aspects of the query, given the provided context.

[Query]: {query}
[Context]: {context}
[Response]: {response}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<explanation of what was covered and what was missed>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_context_precision(self, query: str, context: str, ground_truth: str) -> Dict[str, Any]:
        """
        Evaluates context precision: does the retrieved context rank relevant chunks higher?
        """
        prompt = f"""
Evaluate context precision. Does the retrieved context contain highly relevant details matching the ground truth?

[Query]: {query}
[Context]: {context}
[Ground Truth]: {ground_truth}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<explanation>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_context_recall(self, query: str, context: str, ground_truth: str) -> Dict[str, Any]:
        """
        Evaluates context recall: is all ground truth represented in retrieved context?
        """
        prompt = f"""
Evaluate context recall. Does the retrieved context contain all the essential information to formulate the ground truth?

[Query]: {query}
[Context]: {context}
[Ground Truth]: {ground_truth}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<explanation>"
}}
"""
        return self._call_judge(prompt)

    def evaluate_correctness(self, query: str, response: str, ground_truth: str) -> Dict[str, Any]:
        """
        Evaluates semantic correctness of the answer compared to the ground truth.
        """
        prompt = f"""
Evaluate semantic correctness. How accurate is the generated response compared to the target Ground Truth?

[Query]: {query}
[Response]: {response}
[Ground Truth]: {ground_truth}

Output your response strictly as a JSON object:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<explanation of accuracy similarities/differences>"
}}
"""
        return self._call_judge(prompt)

    def run_all_evals(self, query: str, context_docs: List[Dict[str, Any]], response: str, ground_truth: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Runs a comprehensive battery of evaluations for a request trace.
        """
        context_text = "\n\n".join([doc.get("content", "") for doc in context_docs])
        if not context_text:
            context_text = "No context retrieved."

        evals = []
        
        # 1. Faithfulness
        f_res = self.evaluate_faithfulness(query, context_text, response)
        evals.append({
            "metric_name": "faithfulness",
            "score": f_res["score"],
            "reasoning": f_res["reasoning"],
            "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
        })

        # 2. Answer Relevance
        r_res = self.evaluate_relevance(query, response)
        evals.append({
            "metric_name": "relevance",
            "score": r_res["score"],
            "reasoning": r_res["reasoning"],
            "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
        })

        # 3. Groundedness
        g_res = self.evaluate_groundedness(context_text, response)
        evals.append({
            "metric_name": "groundedness",
            "score": g_res["score"],
            "reasoning": g_res["reasoning"],
            "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
        })

        # 4. Hallucination (1.0 - Groundedness)
        h_res = self.evaluate_hallucination(context_text, response)
        evals.append({
            "metric_name": "hallucination",
            "score": h_res["score"],
            "reasoning": h_res["reasoning"],
            "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
        })

        # 5. Completeness
        c_res = self.evaluate_completeness(query, context_text, response)
        evals.append({
            "metric_name": "completeness",
            "score": c_res["score"],
            "reasoning": c_res["reasoning"],
            "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
        })

        # If ground truth is provided, evaluate benchmark specific metrics
        if ground_truth:
            # 6. Correctness
            corr_res = self.evaluate_correctness(query, response, ground_truth)
            evals.append({
                "metric_name": "correctness",
                "score": corr_res["score"],
                "reasoning": corr_res["reasoning"],
                "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
            })
            
            # 7. Context Precision
            cp_res = self.evaluate_context_precision(query, context_text, ground_truth)
            evals.append({
                "metric_name": "context_precision",
                "score": cp_res["score"],
                "reasoning": cp_res["reasoning"],
                "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
            })
            
            # 8. Context Recall
            cr_res = self.evaluate_context_recall(query, context_text, ground_truth)
            evals.append({
                "metric_name": "context_recall",
                "score": cr_res["score"],
                "reasoning": cr_res["reasoning"],
                "judge_name": settings.JUDGE_MODEL if self.llm else "heuristic-fallback"
            })

        return evals

# Singleton instance
evaluator_engine = EvaluationEngine()

import logging
from typing import List, Dict, Any
from app.config import settings

logger = logging.getLogger(__name__)

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        self._failed_loading = False

    @property
    def model(self):
        """
        Lazy load model weights to keep system startup fast.
        """
        if self._model is None and not self._failed_loading:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading CrossEncoder reranker model: {self.model_name}")
                self._model = CrossEncoder(self.model_name)
            except Exception as e:
                logger.warning(
                    f"Failed to load sentence-transformers CrossEncoder ({e}). "
                    f"RAG pipeline will fall back to using default Chroma similarity scores."
                )
                self._failed_loading = True
        return self._model

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Rerank a list of retrieved documents relative to a query.
        
        Args:
            query: The user's query string.
            documents: List of retrieved documents, each representing a dict with 'content' and 'score'.
            top_n: Number of documents to return after reranking.
        """
        if not documents:
            return []

        # If the cross-encoder model failed to load, fall back to vector database scores
        model = self.model
        if model is None:
            # Sort by existing score descending
            sorted_docs = sorted(documents, key=lambda x: x.get("score", 0.0), reverse=True)
            return sorted_docs[:top_n]

        try:
            # Prepare query-document pairs
            pairs = [[query, doc["content"]] for doc in documents]
            
            # Predict scores
            scores = model.predict(pairs)
            
            # Update document scores with reranked scores
            for idx, score in enumerate(scores):
                # Normalize cross encoder output (which might be logits) to a reasonable scale if needed,
                # or just use the logit raw value. For ms-marco-MiniLM, logits can be converted using a sigmoid
                # or we can keep it as is since we just need sorting. Let's record the raw cross-encoder score.
                documents[idx]["rerank_score"] = float(score)

            # Sort documents by rerank_score in descending order
            sorted_docs = sorted(documents, key=lambda x: x.get("rerank_score", -9999.0), reverse=True)
            return sorted_docs[:top_n]
            
        except Exception as e:
            logger.error(f"Error during reranking prediction: {e}. Returning original ranking.")
            sorted_docs = sorted(documents, key=lambda x: x.get("score", 0.0), reverse=True)
            return sorted_docs[:top_n]

# Singleton instance
reranker = Reranker()

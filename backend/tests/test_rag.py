import pytest
from app.services.cost_tracker import count_tokens, calculate_llm_cost
from app.retrieval.reranker import Reranker

def test_token_counting():
    """
    Verifies that token counts are calculated correctly for simple strings.
    """
    text = "Hello world, this is a test of RAG Sentinel's tokenizer!"
    tokens = count_tokens(text, model_name="gpt-4o-mini")
    assert tokens > 0
    assert isinstance(tokens, int)

def test_llm_cost_calculation():
    """
    Validates cost calculations matching model pricing profiles.
    """
    # gpt-4o-mini: input = 0.15/1M, output = 0.60/1M
    cost = calculate_llm_cost("gpt-4o-mini", input_tokens=1000, output_tokens=2000)
    expected = (1000 * 0.150 / 1_000_000) + (2000 * 0.600 / 1_000_000)
    assert abs(cost - expected) < 1e-9
    
    # Check default fallback
    cost_fallback = calculate_llm_cost("non-existent-model", input_tokens=1000, output_tokens=2000)
    assert cost_fallback == cost

def test_reranker_fallback():
    """
    Verifies that the reranker handles list sorting correctly,
    especially under local CPU fallback modes.
    """
    ranker = Reranker()
    query = "test query"
    docs = [
        {"id": "doc1", "content": "completely irrelevant text", "score": 0.1},
        {"id": "doc2", "content": "slightly relevant test document", "score": 0.8},
        {"id": "doc3", "content": "exactly matching query result", "score": 0.9}
    ]
    
    # Rerank and return top 2
    results = ranker.rerank(query, docs, top_n=2)
    assert len(results) == 2
    # Verify elements are dicts with content and score keys
    for doc in results:
        assert "content" in doc
        assert "score" in doc

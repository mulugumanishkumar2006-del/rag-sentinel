import logging
import tiktoken
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Costs per token (USD)
# Format: {model_name: (input_cost_per_token, output_cost_per_token)}
MODEL_PRICING: Dict[str, tuple] = {
    "gpt-4o-mini": (0.150 / 1_000_000, 0.600 / 1_000_000),
    "gpt-4o": (5.000 / 1_000_000, 15.000 / 1_000_000),
    "gpt-3.5-turbo": (0.500 / 1_000_000, 1.500 / 1_000_000),
    "text-embedding-3-small": (0.020 / 1_000_000, 0.0),
}

DEFAULT_PRICING = (0.150 / 1_000_000, 0.600 / 1_000_000)  # Default to gpt-4o-mini rates

def count_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    """
    Count tokens in a text string using the appropriate tokenizer for the model.
    """
    if not text:
        return 0
    try:
        # Use tiktoken's model encoding or fallback to cl100k_base (used by gpt-4, gpt-3.5)
        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception as e:
        logger.warning(f"Error counting tokens with tiktoken: {e}. Falling back to character-based estimation.")
        # Rough estimation fallback: ~4 characters per token
        return len(text) // 4

def calculate_llm_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate the total cost in USD for a given LLM model invocation.
    """
    # Clean up model name in case it has version prefix/suffixes (e.g. gpt-4o-mini-2024-07-18)
    clean_model_name = model_name.lower()
    pricing = DEFAULT_PRICING
    
    for key in MODEL_PRICING:
        if key in clean_model_name:
            pricing = MODEL_PRICING[key]
            break
            
    input_cost_per_token, output_cost_per_token = pricing
    total_cost = (input_tokens * input_cost_per_token) + (output_tokens * output_cost_per_token)
    return float(total_cost)

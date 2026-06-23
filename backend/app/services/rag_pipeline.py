import uuid
import time
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.retrieval.vector_store import vector_store
from app.retrieval.reranker import reranker
from app.services.cost_tracker import count_tokens, calculate_llm_cost

logger = logging.getLogger(__name__)

# Default prompt templates for version comparisons
PROMPT_TEMPLATES = {
    "v1.0": (
        "You are RAG Sentinel, an enterprise AI assistant. Use the following retrieved context "
        "to answer the question. If you do not know the answer, say that you do not know.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    ),
    "v2.0": (
        "You are a helpful, professional AI agent. Review the background facts below and write a detailed, "
        "comprehensive response addressing the query. Cite sources if available.\n\n"
        "Background Facts:\n{context}\n\n"
        "Query: {question}\n"
        "Detailed Answer:"
    )
}

class PipelineState(TypedDict):
    # Inputs
    query: str
    session_id: str
    prompt_version: str
    
    # Processed states
    trace_id: str
    retrieved_documents: List[Dict[str, Any]]
    prompt: str
    response: str
    
    # Metadata & Metrics
    model_name: str
    input_tokens: int
    output_tokens: int
    total_cost: float
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    success: bool
    error_message: str
    
    # Trace instrumentation
    spans: List[Dict[str, Any]]
    evaluations: List[Dict[str, Any]]

class MockLLM:
    """
    Mock LLM generator used when OPENAI_API_KEY is not provided.
    Generates deterministic answers based on retrieved context.
    """
    def invoke(self, messages: List[Any]) -> Any:
        # Extract the user message and try to locate context
        user_message = messages[-1].content
        context_part = ""
        for msg in messages:
            if "Context:" in msg.content:
                context_part = msg.content.split("Context:\n")[-1].split("\n\nQuestion:")[0]
            elif "Background Facts:" in msg.content:
                context_part = msg.content.split("Background Facts:\n")[-1].split("\n\nQuery:")[0]
                
        # Build answer
        if context_part and "do not know" not in context_part:
            content_preview = context_part[:200] + "..." if len(context_part) > 200 else context_part
            answer = f"[Simulated Response] Based on the context: '{content_preview}', the answer to your question '{user_message}' is verified. (Running in mock mode)."
        else:
            answer = f"[Simulated Response] I searched the available documents but could not find information to answer: '{user_message}'."
            
        class MockResult:
            content = answer
            response_metadata = {
                "token_usage": {
                    "prompt_tokens": len(user_message) // 4 + 20,
                    "completion_tokens": len(answer) // 4,
                    "total_tokens": (len(user_message) // 4 + 20) + (len(answer) // 4)
                }
            }
        return MockResult()


def node_retrieve(state: PipelineState) -> Dict[str, Any]:
    start_time = datetime.now(timezone.utc)
    span_id = str(uuid.uuid4())
    query = state["query"]
    
    logger.info(f"[{state['trace_id']}] Node: Retrieval started.")
    
    try:
        # Retrieve docs
        docs = vector_store.query(query, top_k=5)
        
        # Add index numbers
        for idx, doc in enumerate(docs):
            doc["chunk_index"] = idx
            
        success = True
        error_msg = None
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        docs = []
        success = False
        error_msg = str(e)
        
    end_time = datetime.now(timezone.utc)
    duration_ms = (end_time - start_time).total_seconds() * 1000
    
    span = {
        "id": span_id,
        "parent_span_id": None,
        "name": "retrieve_chunks",
        "type": "retrieval",
        "start_time": start_time,
        "end_time": end_time,
        "duration_ms": duration_ms,
        "input_data": {"query": query},
        "output_data": {"chunks_retrieved": len(docs), "docs": docs}
    }
    
    return {
        "retrieved_documents": docs,
        "retrieval_time_ms": duration_ms,
        "spans": state.get("spans", []) + [span],
        "success": success if not success else state.get("success", True),
        "error_message": error_msg if error_msg else state.get("error_message")
    }

def node_rerank(state: PipelineState) -> Dict[str, Any]:
    start_time = datetime.now(timezone.utc)
    span_id = str(uuid.uuid4())
    query = state["query"]
    docs = state.get("retrieved_documents", [])
    
    logger.info(f"[{state['trace_id']}] Node: Reranking started.")
    
    try:
        # Rerank and pick top 3
        reranked_docs = reranker.rerank(query, docs, top_n=3)
        success = True
        error_msg = None
    except Exception as e:
        logger.error(f"Reranking error: {e}")
        reranked_docs = docs[:3]
        success = False
        error_msg = str(e)
        
    end_time = datetime.now(timezone.utc)
    duration_ms = (end_time - start_time).total_seconds() * 1000
    
    # Retrieve the parent span id if exists
    parent_span_id = None
    spans = state.get("spans", [])
    if spans:
        parent_span_id = spans[-1]["id"]
        
    span = {
        "id": span_id,
        "parent_span_id": parent_span_id,
        "name": "rerank_chunks",
        "type": "rerank",
        "start_time": start_time,
        "end_time": end_time,
        "duration_ms": duration_ms,
        "input_data": {"chunks_count": len(docs)},
        "output_data": {"reranked_count": len(reranked_docs), "docs": reranked_docs}
    }
    
    return {
        "retrieved_documents": reranked_docs,  # Overwrite with reranked
        "spans": spans + [span],
        "success": success if not success else state.get("success", True),
        "error_message": error_msg if error_msg else state.get("error_message")
    }

def node_generate(state: PipelineState) -> Dict[str, Any]:
    start_time = datetime.now(timezone.utc)
    span_id = str(uuid.uuid4())
    
    query = state["query"]
    docs = state.get("retrieved_documents", [])
    prompt_version = state.get("prompt_version", "v1.0")
    
    logger.info(f"[{state['trace_id']}] Node: LLM Generation started.")
    
    # 1. Prompt Construction
    context_text = "\n\n".join([f"Source [{doc.get('metadata', {}).get('source', 'Doc')}] (Index: {doc.get('chunk_index', 0)}): {doc['content']}" for doc in docs])
    if not context_text:
        context_text = "No relevant context found."
        
    template = PROMPT_TEMPLATES.get(prompt_version, PROMPT_TEMPLATES["v1.0"])
    prompt = template.format(context=context_text, question=query)
    
    messages = [
        SystemMessage(content="You are a helpful assistant assisting with database querying."),
        HumanMessage(content=prompt)
    ]
    
    # Initialize generator
    openai_active = (settings.OPENAI_API_KEY and 
                     settings.OPENAI_API_KEY.strip() != "your-openai-api-key-here" and 
                     settings.OPENAI_API_KEY.strip() != "")
    google_active = (settings.GOOGLE_API_KEY and 
                     settings.GOOGLE_API_KEY.strip() != "your-google-api-key-here" and 
                     settings.GOOGLE_API_KEY.strip() != "")
                     
    if settings.LLM_PROVIDER == "google" or (google_active and not openai_active):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model=settings.GEMINI_MODEL,
                google_api_key=settings.GOOGLE_API_KEY,
                temperature=0.0
            )
            model_name = settings.GEMINI_MODEL
        except Exception as e:
            logger.error(f"Failed to load Google Gemini LLM: {e}. Falling back to mock.")
            llm = MockLLM()
            model_name = "mock-gpt-4o-mini"
    elif openai_active:
        llm = ChatOpenAI(
            model=settings.LLM_MODEL, 
            openai_api_key=settings.OPENAI_API_KEY, 
            temperature=0.0
        )
        model_name = settings.LLM_MODEL
    else:
        llm = MockLLM()
        model_name = "mock-gpt-4o-mini"
        
    try:
        response_obj = llm.invoke(messages)
        response_text = response_obj.content
        
        # Token extraction
        metadata = getattr(response_obj, "response_metadata", {})
        token_usage = metadata.get("token_usage", {})
        
        if token_usage:
            input_tokens = token_usage.get("prompt_tokens", 0)
            output_tokens = token_usage.get("completion_tokens", 0)
        else:
            input_tokens = count_tokens(prompt, model_name)
            output_tokens = count_tokens(response_text, model_name)
            
        cost = calculate_llm_cost(model_name, input_tokens, output_tokens)
        success = True
        error_msg = None
    except Exception as e:
        logger.warning(f"LLM Generation error: {e}. Falling back to local MockLLM.")
        try:
            # Fall back to MockLLM
            fallback_llm = MockLLM()
            response_obj = fallback_llm.invoke(messages)
            response_text = response_obj.content
            input_tokens = count_tokens(prompt, "mock-gpt-4o-mini")
            output_tokens = count_tokens(response_text, "mock-gpt-4o-mini")
            cost = 0.0
            success = True  # pipeline succeeded via mock fallback
            error_msg = None
        except Exception as fallback_err:
            logger.error(f"Fallback generator failed: {fallback_err}")
            response_text = f"An error occurred during response generation: {e}"
            input_tokens = 0
            output_tokens = 0
            cost = 0.0
            success = False
            error_msg = str(e)
            
    end_time = datetime.now(timezone.utc)
    duration_ms = (end_time - start_time).total_seconds() * 1000
    
    parent_span_id = None
    spans = state.get("spans", [])
    if spans:
        parent_span_id = spans[-1]["id"]
        
    span = {
        "id": span_id,
        "parent_span_id": parent_span_id,
        "name": "llm_generate",
        "type": "llm",
        "start_time": start_time,
        "end_time": end_time,
        "duration_ms": duration_ms,
        "input_data": {"prompt_version": prompt_version, "input_tokens": input_tokens},
        "output_data": {"response": response_text, "output_tokens": output_tokens}
    }
    
    return {
        "prompt": prompt,
        "response": response_text,
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_cost": cost,
        "generation_time_ms": duration_ms,
        "spans": spans + [span],
        "success": success if not success else state.get("success", True),
        "error_message": error_msg if error_msg else state.get("error_message")
    }

# Build StateGraph
workflow = StateGraph(PipelineState)

# Add Nodes
workflow.add_node("retrieve", node_retrieve)
workflow.add_node("rerank", node_rerank)
workflow.add_node("generate", node_generate)

# Set Entry Point
workflow.set_entry_point("retrieve")

# Add Edges
workflow.add_edge("retrieve", "rerank")
workflow.add_edge("rerank", "generate")
workflow.add_edge("generate", END)

# Compile Graph
rag_app = workflow.compile()


def run_rag_pipeline(query: str, session_id: Optional[str] = None, prompt_version: str = "v1.0") -> Dict[str, Any]:
    """
    Runner helper that initializes pipeline state, runs the LangGraph RAG application,
    calculates metrics, and returns the final PipelineState dictionary.
    """
    trace_id = str(uuid.uuid4())
    sess_id = session_id or str(uuid.uuid4())
    
    initial_state = {
        "query": query,
        "session_id": sess_id,
        "prompt_version": prompt_version,
        "trace_id": trace_id,
        "retrieved_documents": [],
        "prompt": "",
        "response": "",
        "model_name": "",
        "input_tokens": 0,
        "output_tokens": 0,
        "total_cost": 0.0,
        "retrieval_time_ms": 0.0,
        "generation_time_ms": 0.0,
        "total_time_ms": 0.0,
        "success": True,
        "error_message": "",
        "spans": [],
        "evaluations": []
    }
    
    start_time = time.time()
    
    try:
        final_state = rag_app.invoke(initial_state)
    except Exception as e:
        logger.error(f"Failed to execute RAG LangGraph: {e}")
        initial_state["success"] = False
        initial_state["error_message"] = f"LangGraph execution exception: {e}"
        final_state = initial_state
        
    total_time = (time.time() - start_time) * 1000
    final_state["total_time_ms"] = total_time
    
    return final_state

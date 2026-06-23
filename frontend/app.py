import streamlit as st
import uuid
import time
from utils.api_client import api_client
from config import PAGE_TITLE, PAGE_ICON, LAYOUT

# Set page configurations
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded"
)

# Apply premium CSS styles directly
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap" rel="stylesheet">
<style>
    /* Theme overrides */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        background: linear-gradient(135deg, #636EFA, #00CC96);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Premium Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 110, 250, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Application Logo / Sidebar
st.sidebar.markdown(f"## 🛡️ RAG Sentinel")
st.sidebar.markdown("*AI Observability & Regression Platform*")
st.sidebar.divider()

# Verify backend health status
try:
    health = api_client._get("health")
    st.sidebar.success("Backend: ONLINE 🟢")
except Exception:
    st.sidebar.error("Backend: OFFLINE 🔴")

# Conversation state manager
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Controls
st.sidebar.markdown("### Settings")
prompt_version = st.sidebar.selectbox("Prompt Template Version", ["v1.0", "v2.0"], index=0)
model_choice = st.sidebar.text_input("Active LLM Model", value="gpt-4o-mini", disabled=True)

# Document Ingestion Helper
st.sidebar.divider()
st.sidebar.markdown("### 📥 Index Data Chunk")
with st.sidebar.form("ingest_form", clear_on_submit=True):
    ingest_text = st.text_area("Paste text content")
    source_name = st.text_input("Document source name", placeholder="e.g. docs/architecture.md")
    submit_ingest = st.form_submit_button("Index Chunk")
    
    if submit_ingest:
        if ingest_text.strip() and source_name.strip():
            with st.spinner("Indexing document..."):
                try:
                    doc_id = str(uuid.uuid4())
                    res = api_client.ingest_documents(
                        texts=[ingest_text],
                        metadatas=[{"source": source_name}],
                        ids=[doc_id]
                    )
                    if res.get("success"):
                        st.sidebar.success(f"Indexed successfully!")
                    else:
                        st.sidebar.error("Failed to index doc.")
                except Exception as e:
                    st.sidebar.error(f"Error: {e}")
        else:
            st.sidebar.warning("Fill in all fields.")

# Seeding Benchmarks Helper
if st.sidebar.button("🌱 Seed Benchmark Questions"):
    with st.spinner("Seeding database..."):
        try:
            res = api_client.seed_benchmarks()
            st.sidebar.info(res.get("message", "Done"))
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

# Main playground layout
st.markdown("<h1 class='main-title'>🛡️ RAG Sentinel Playground</h1>", unsafe_allow_html=True)
st.markdown("Query the active RAG pipeline, observe span execution times, and watch evaluation scores update in real-time.")
st.divider()

# Input Query bar
query_input = st.text_input("Enter Query", placeholder="Ask anything about RAG Sentinel or the indexed data...")

if query_input:
    with st.spinner("Running RAG workflow pipeline & executing AI evaluations..."):
        try:
            start_time = time.time()
            response = api_client.chat_query(
                query=query_input,
                session_id=st.session_state.session_id,
                prompt_version=prompt_version
            )
            elapsed = (time.time() - start_time) * 1000
            
            # Display results
            st.markdown("### 🤖 Response")
            st.info(response["response"])
            
            # Display Key KPIs in 3 columns
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Latency", f"{response['total_time_ms']:.2f} ms")
            with col2:
                st.metric("Token Consumption", f"{response['total_cost'] > 0 and 'Calculated' or 'Estimated'}", f"${response['total_cost']:.6f}")
            with col3:
                st.metric("Model Utilized", response["model_name"])
                
            st.divider()
            
            # Tabized Layout for details
            tab1, tab2, tab3 = st.tabs(["📄 Retrieved Context", "⚖️ AI-as-a-Judge Scores", "📊 Trace Spans"])
            
            with tab1:
                st.markdown("#### Retrieved Source Chunks")
                if not response["retrieved_documents"]:
                    st.warning("No documents retrieved from ChromaDB.")
                for doc in response["retrieved_documents"]:
                    st.markdown(f"**Source**: `{doc['document_source']}` | **Similarity Score**: `{doc['score']:.4f}` | **Index**: `{doc['chunk_index']}`")
                    st.code(doc["content"], language="text")
                    st.divider()
                    
            with tab2:
                st.markdown("#### LLM-as-a-Judge Quality Metrics")
                if not response["evaluations"]:
                    st.warning("No evaluation metrics returned. Enable OpenAI key to execute LLM judges.")
                else:
                    for val in response["evaluations"]:
                        col_lbl, col_val = st.columns([1, 4])
                        with col_lbl:
                            st.markdown(f"**{val['metric_name'].capitalize()}**")
                            # Color coding scores
                            score = val['score']
                            if score >= 0.85:
                                st.success(f"{score:.2f}")
                            elif score >= 0.60:
                                st.warning(f"{score:.2f}")
                            else:
                                st.error(f"{score:.2f}")
                        with col_val:
                            st.caption(val["reasoning"] or "No reasoning provided.")
                        st.divider()
                        
            with tab3:
                st.markdown("#### Step-level Trace Metadata")
                st.markdown(f"**Trace ID**: `{response['trace_id']}`")
                st.markdown(f"**Retrieval Duration**: `{response['retrieval_time_ms']:.2f} ms`")
                st.markdown(f"**Generation Duration**: `{response['generation_time_ms']:.2f} ms`")
                
                # Fetch full spans details from API to visualize span trees
                try:
                    full_trace = api_client.get_trace_details(response["trace_id"])
                    st.dataframe(
                        full_trace["spans"],
                        column_order=["name", "type", "duration_ms", "start_time", "end_time"]
                    )
                except Exception as trace_err:
                    st.caption(f"Could not load detailed span tree from DB: {trace_err}")

        except Exception as e:
            st.error(f"RAG Pipeline Error: {e}")

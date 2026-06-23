import streamlit as st
import pandas as pd
from utils.api_client import api_client
from charts.visualization import plot_similarity_distribution

st.set_page_config(page_title="Retrieval Analytics", page_icon="🔍", layout="wide")

st.markdown("## 🔍 Retrieval Analytics & Vector Coverage")
st.markdown("Understand vector search health, similarity distributions, retrieval success rates, and identify missing knowledge gaps.")
st.divider()

days_range = st.selectbox("Select time window", [7, 30, 90], index=1)

try:
    # Fetch retrieval analytics
    retrieval_data = api_client.get_retrieval_metrics(days=days_range)
    
    # 1. Retrieval KPIs
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Retrieval Success Rate", f"{retrieval_data['success_rate']:.2f}%", delta="Target &ge; 90%")
    with col2:
        st.metric("Empty Retrievals Count", f"{retrieval_data['empty_retrievals']:,}", delta_color="inverse")
        
    st.divider()
    
    # 2. Score distributions chart and Top Retrieved Docs
    col_left, col_right = st.columns(2)
    with col_left:
        # Cosine similarity scores distribution histogram
        scores = retrieval_data.get("similarity_scores", [])
        if scores:
            fig_dist = plot_similarity_distribution(scores)
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("No query similarity score samples recorded for the chosen timeframe.")
            
    with col_right:
        # Most frequently retrieved document chunks
        st.markdown("### 📄 Most Retrieved Documents")
        most_retrieved = retrieval_data.get("most_retrieved_documents", [])
        if not most_retrieved:
            st.info("No documents retrieved yet.")
        else:
            df_docs = pd.DataFrame(most_retrieved)
            st.dataframe(
                df_docs,
                column_config={
                    "document_id": "Chunk ID",
                    "source": "Document Source",
                    "frequency": "Retrieval Count"
                },
                use_container_width=True
            )

    st.divider()
    
    # 3. Failed/Empty/Low-Relevance query log
    st.markdown("### ❌ Top Failed or Low-Relevance Queries")
    st.markdown("Queries that resulted in either zero chunks retrieved, or chunks with very low similarity scores.")
    
    failed_queries = retrieval_data.get("failed_queries", [])
    if not failed_queries:
        st.success("No failed or low-relevance queries found in this window! 🛡️")
    else:
        df_failures = pd.DataFrame(failed_queries)
        st.dataframe(
            df_failures,
            column_order=["query", "reason", "timestamp", "trace_id"],
            column_config={
                "query": "Failed Query",
                "reason": "Failure Classification",
                "timestamp": "Time (UTC)",
                "trace_id": "Trace Reference"
            },
            use_container_width=True
        )

except Exception as e:
    st.error(f"Failed to fetch retrieval statistics: {e}")

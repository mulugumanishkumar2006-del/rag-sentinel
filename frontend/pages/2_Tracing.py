import streamlit as st
import pandas as pd
from utils.api_client import api_client

st.set_page_config(page_title="Span-Level Tracing", page_icon="🕵️", layout="wide")

st.markdown("## 🕵️ Request Tracing & Span Drill-down")
st.markdown("Inspect trace graphs, input/output data payloads, prompts, and evaluation details for every RAG transaction.")
st.divider()

# Sidebar filter
st.sidebar.markdown("### Filters")
session_filter = st.sidebar.text_input("Filter by Session ID", value="")
limit_count = st.sidebar.slider("Max traces to load", 10, 100, 30)

try:
    # 1. Fetch recent traces list
    traces = api_client.get_traces(
        limit=limit_count, 
        session_id=session_filter if session_filter.strip() else None
    )
    
    if not traces:
        st.warning("No request traces recorded yet in PostgreSQL. Submit a question in the Playground first.")
    else:
        df_traces = pd.DataFrame(traces)
        # Format datetime column
        df_traces["timestamp"] = pd.to_datetime(df_traces["timestamp"])
        df_traces["timestamp"] = df_traces["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        
        # Display simplified data table
        st.markdown("### Recent Requests")
        st.dataframe(
            df_traces,
            column_order=["id", "timestamp", "query", "response", "total_time_ms", "total_cost", "success"],
            column_config={
                "id": "Trace ID",
                "timestamp": "Time (UTC)",
                "query": "User Query",
                "response": "Response Summary",
                "total_time_ms": "Latency (ms)",
                "total_cost": "Cost (USD)",
                "success": "Success Status"
            },
            use_container_width=True
        )
        
        st.divider()
        
        # Trace ID selection for deep drill-down
        st.markdown("### 🔎 Trace Inspection")
        selected_id = st.selectbox("Select a Trace ID to inspect", df_traces["id"].tolist())
        
        if selected_id:
            with st.spinner("Fetching trace detail payload..."):
                detail = api_client.get_trace_details(selected_id)
                
                # Metadata Summary cards
                trace_meta = detail["trace"]
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.caption("Prompt Version")
                    st.markdown(f"**{trace_meta['prompt_version'] or 'v1.0'}**")
                with col2:
                    st.caption("Tokens (In / Out)")
                    st.markdown(f"**{trace_meta['input_tokens']} / {trace_meta['output_tokens']}**")
                with col3:
                    st.caption("Total Latency")
                    st.markdown(f"**{trace_meta['total_time_ms']:.2f} ms**")
                with col4:
                    st.caption("RAG Cost")
                    st.markdown(f"**${trace_meta['total_cost']:.6f}**")
                    
                st.divider()
                
                # Show full Query & Response
                st.markdown(f"**User Query:**")
                st.info(trace_meta["query"])
                
                st.markdown(f"**LLM Generated Response:**")
                st.success(trace_meta["response"] or "NULL / Failed generation")
                
                st.divider()
                
                # Spans Tree & Details
                st.markdown("#### Spans Tree timeline")
                df_spans = pd.DataFrame(detail["spans"])
                if not df_spans.empty:
                    # Renders spans
                    st.dataframe(
                        df_spans,
                        column_order=["name", "type", "duration_ms", "id", "parent_span_id"],
                        column_config={
                            "name": "Span Name",
                            "type": "Span Type",
                            "duration_ms": "Duration (ms)",
                            "id": "Span ID",
                            "parent_span_id": "Parent ID"
                        },
                        use_container_width=True
                    )
                    
                    st.markdown("##### Span Input/Output Payload inspector")
                    selected_span_name = st.selectbox("Choose span to check details", df_spans["name"].tolist())
                    span_row = df_spans[df_spans["name"] == selected_span_name].iloc[0]
                    
                    col_in, col_out = st.columns(2)
                    with col_in:
                        st.markdown("**Span Input Data:**")
                        st.json(span_row["input_data"])
                    with col_out:
                        st.markdown("**Span Output Data:**")
                        st.json(span_row["output_data"])
                else:
                    st.info("No span telemetry records linked to this trace.")
                    
                # Evals table
                st.divider()
                st.markdown("#### AI Judge evaluations for request")
                if not detail["evaluations"]:
                    st.info("No automated evaluations recorded for this trace.")
                else:
                    for ev in detail["evaluations"]:
                        col_m, col_sc, col_r = st.columns([1, 1, 3])
                        with col_m:
                            st.markdown(f"**{ev['metric_name'].capitalize()}**")
                        with col_sc:
                            score = ev["score"]
                            if score >= 0.85:
                                st.success(f"Score: {score:.2f}")
                            elif score >= 0.60:
                                st.warning(f"Score: {score:.2f}")
                            else:
                                st.error(f"Score: {score:.2f}")
                        with col_r:
                            st.caption(ev["reasoning"] or "")
                        st.divider()

except Exception as e:
    st.error(f"Error fetching request traces details: {e}")

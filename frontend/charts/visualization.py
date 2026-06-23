import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import List, Dict, Any

# Brand layout details
TEMPLATE_DARK = "plotly_dark"
COLOR_PRIMARY = "#636EFA"    # Sentinel Blue
COLOR_SUCCESS = "#00CC96"    # Safe Green
COLOR_WARNING = "#FECB52"    # Alert Orange
COLOR_DANGER = "#EF553B"     # Error Red
COLOR_NEUTRAL = "#8C564B"    # Rerank brown

def get_layout_theme(fig):
    """
    Apply custom dark mode aesthetics to a Plotly figure.
    """
    fig.update_layout(
        template=TEMPLATE_DARK,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Outfit, Inter, sans-serif", size=12),
        margin=dict(l=30, r=20, t=40, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    return fig


def plot_latency_history(history_data: List[Dict[str, Any]]):
    """
    Generates a timeline line chart representing P50 and P95 latency history.
    """
    if not history_data:
        return None
        
    df = pd.DataFrame(history_data)
    df["date"] = pd.to_datetime(df["date"])
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["p95"],
        mode="lines+markers",
        name="p95 Latency",
        line=dict(color=COLOR_DANGER, width=2)
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["avg"],
        mode="lines",
        name="Average Latency",
        line=dict(color=COLOR_PRIMARY, width=2, dash="dash")
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["p50"],
        mode="lines+markers",
        name="p50 (Median) Latency",
        line=dict(color=COLOR_SUCCESS, width=2)
    ))
    
    fig.update_layout(
        title="Latency Profile Timeline (ms)",
        xaxis_title="Date",
        yaxis_title="Duration (ms)",
        hovermode="x unified"
    )
    return get_layout_theme(fig)


def plot_spend_trends(spend_data: List[Dict[str, Any]], forecast_data: List[Dict[str, Any]] = None):
    """
    Renders an area chart mapping historical costs and projection forecasting.
    """
    if not spend_data:
        return None
        
    df_hist = pd.DataFrame(spend_data)
    df_hist["type"] = "Historical"
    
    if forecast_data:
        df_fore = pd.DataFrame(forecast_data)
        df_fore["tokens"] = 0
        df_fore["type"] = "Forecast"
        df = pd.concat([df_hist, df_fore], ignore_index=True)
    else:
        df = df_hist
        
    df["date"] = pd.to_datetime(df["date"])
    
    fig = px.area(
        df, 
        x="date", 
        y="cost", 
        color="type",
        color_discrete_map={"Historical": COLOR_PRIMARY, "Forecast": COLOR_WARNING},
        title="Spend Trend and 7-Day Forecast (USD)"
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Spend (USD)",
        hovermode="x unified"
    )
    return get_layout_theme(fig)


def plot_token_consumption(spend_data: List[Dict[str, Any]]):
    """
    Plots stacked bar charts representing token consumption.
    """
    if not spend_data:
        return None
        
    df = pd.DataFrame(spend_data)
    df["date"] = pd.to_datetime(df["date"])
    
    fig = px.bar(
        df, 
        x="date", 
        y="tokens", 
        title="Daily Token Consumption Timeline",
        color_discrete_sequence=[COLOR_SUCCESS]
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Token Volume",
        hovermode="x"
    )
    return get_layout_theme(fig)


def plot_model_costs(model_breakdown: List[Dict[str, Any]]):
    """
    Generates a donut chart displaying cost breakdown across different models.
    """
    if not model_breakdown:
        return None
        
    df = pd.DataFrame(model_breakdown)
    
    fig = px.pie(
        df, 
        values="cost", 
        names="model", 
        hole=0.4,
        title="Cost Distribution by LLM Model",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    return get_layout_theme(fig)


def plot_similarity_distribution(scores: List[float]):
    """
    Plots a histogram representing the similarity score distributions.
    """
    if not scores:
        return None
        
    df = pd.DataFrame({"similarity": scores})
    
    fig = px.histogram(
        df, 
        x="similarity", 
        nbins=20,
        title="Retrieval Chunk Cosine Similarity Distribution",
        color_discrete_sequence=[COLOR_PRIMARY]
    )
    fig.update_layout(
        xaxis_title="Cosine Similarity Score",
        yaxis_title="Frequency Count",
        bargap=0.05
    )
    return get_layout_theme(fig)


def plot_evaluation_radar(averages: Dict[str, float]):
    """
    Plots a Radar/Spider chart representing average quality evaluation criteria.
    """
    if not averages:
        return None
        
    categories = list(averages.keys())
    values = list(averages.values())
    
    # Close the radar loop
    categories.append(categories[0])
    values.append(values[0])
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Averages',
        line=dict(color=COLOR_SUCCESS)
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0.0, 1.0]
            )
        ),
        showlegend=False,
        title="Average AI Quality Radar Profile"
    )
    return get_layout_theme(fig)


def plot_drift_timeline(timeline: List[Dict[str, Any]]):
    """
    Draws drift timelines for Faithfulness and Relevance.
    """
    if not timeline:
        return None
        
    df = pd.DataFrame(timeline)
    df["date"] = pd.to_datetime(df["date"])
    
    fig = go.Figure()
    
    available_metrics = ["faithfulness", "relevance", "groundedness", "hallucination", "completeness"]
    colors = [COLOR_PRIMARY, COLOR_SUCCESS, COLOR_WARNING, COLOR_DANGER, COLOR_NEUTRAL]
    
    for idx, metric in enumerate(available_metrics):
        if metric in df.columns:
            fig.add_trace(go.Scatter(
                x=df["date"], 
                y=df[metric],
                mode="lines+markers",
                name=metric.capitalize(),
                line=dict(width=2, color=colors[idx])
            ))
            
    fig.update_layout(
        title="Quality Performance & Drift Timeline",
        xaxis_title="Date",
        yaxis_title="Score (0.0 - 1.0)",
        yaxis=dict(range=[0.0, 1.05]),
        hovermode="x unified"
    )
    return get_layout_theme(fig)

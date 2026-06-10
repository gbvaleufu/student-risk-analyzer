import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


def _trendline(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute OLS trendline without external dependencies."""
    m, b = np.polyfit(x, y, 1)
    x_range = np.array([x.min(), x.max()])
    return x_range, m * x_range + b


def plot_scatter_correlations(
    df: pd.DataFrame,
    features: list[str],
    target: str,
) -> list[go.Figure]:
    figs = []
    for feat in features:
        x = df[feat].values
        y = df[target].values
        corr = np.corrcoef(x, y)[0, 1]

        tx, ty = _trendline(x, y)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode="markers",
            marker=dict(color="#4A90E2", size=7, opacity=0.65),
            name="Alunos",
        ))
        fig.add_trace(go.Scatter(
            x=tx, y=ty,
            mode="lines",
            line=dict(color="#E74C3C", width=2),
            name="Tendência",
        ))
        fig.update_layout(
            title=f"<b>{feat}</b><br><sup>Correlação de Pearson: {corr:+.3f}</sup>",
            xaxis_title=feat,
            yaxis_title=target,
            template="plotly_white",
            height=350,
            margin=dict(t=70),
            showlegend=False,
        )
        figs.append(fig)
    return figs


def plot_distributions(
    df: pd.DataFrame,
    columns: list[str],
) -> list[go.Figure]:
    palette = ["#4A90E2", "#2ECC71", "#F39C12", "#9B59B6"]
    figs = []
    for i, col in enumerate(columns):
        fig = px.histogram(
            df, x=col, nbins=20,
            title=f"<b>{col}</b>",
            template="plotly_white",
            color_discrete_sequence=[palette[i % len(palette)]],
        )
        fig.update_layout(height=280, showlegend=False, margin=dict(t=50))
        figs.append(fig)
    return figs


def plot_correlation_matrix(
    df: pd.DataFrame,
    columns: list[str],
) -> go.Figure:
    corr = df[columns].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        title="Matriz de Correlação",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        template="plotly_white",
    )
    fig.update_layout(height=420)
    return fig

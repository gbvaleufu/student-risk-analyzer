from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def _build_estimator(model_type: str):
    if model_type == "linear":
        return LinearRegression()
    return MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=600,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
    )


def run_pipeline(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    model_type: str,
    threshold: float,
) -> dict:
    """Train, evaluate and predict in a single call.

    Returns a dict with:
      - metrics        : dict with rmse, r2, mae
      - eval_fig       : predicted-vs-actual scatter (test set)
      - importance_fig : feature importance / coefficients
      - result_df      : full df with 'Nota Prevista' and 'Status' columns
      - at_risk_df     : subset of result_df where Nota Prevista < threshold
    """
    X = df[features].values
    y = df[target].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Evaluation on held-out 20 % ───────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    eval_model = _build_estimator(model_type)
    eval_model.fit(X_tr, y_tr)
    y_pred_te = eval_model.predict(X_te)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred_te))),
        "r2":   float(r2_score(y_te, y_pred_te)),
        "mae":  float(mean_absolute_error(y_te, y_pred_te)),
    }

    # ── Full-data model for student-level predictions ─────────────────────────
    full_model = _build_estimator(model_type)
    full_model.fit(X_scaled, y)
    y_pred_all = np.clip(full_model.predict(X_scaled), 0, 10)

    # ── Figures ───────────────────────────────────────────────────────────────
    eval_fig       = _build_eval_fig(y_te, y_pred_te)
    importance_fig = _build_importance_fig(full_model, features, model_type, X_scaled, y)

    # ── Risk table ────────────────────────────────────────────────────────────
    result_df = df.copy()
    result_df["Nota Prevista"] = np.round(y_pred_all, 2)
    result_df["Status"] = result_df["Nota Prevista"].apply(
        lambda v: "⚠️ Em Risco" if v < threshold else "✅ OK"
    )

    at_risk_df = (
        result_df[result_df["Nota Prevista"] < threshold]
        .copy()
        .sort_values("Nota Prevista")
    )

    return {
        "metrics":        metrics,
        "eval_fig":       eval_fig,
        "importance_fig": importance_fig,
        "result_df":      result_df,
        "at_risk_df":     at_risk_df,
    }


def _build_eval_fig(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    lo = min(y_true.min(), y_pred.min()) - 0.3
    hi = max(y_true.max(), y_pred.max()) + 0.3

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_true, y=y_pred,
        mode="markers",
        marker=dict(color="#4A90E2", size=9, opacity=0.7,
                    line=dict(color="white", width=1)),
        name="Predições",
    ))
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi],
        mode="lines",
        line=dict(color="#E74C3C", dash="dash", width=2),
        name="Predição perfeita",
    ))
    fig.update_layout(
        title="Nota Prevista vs Nota Real <sup>(conjunto de teste)</sup>",
        xaxis_title="Nota Real",
        yaxis_title="Nota Prevista",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _build_importance_fig(
    model,
    features: list[str],
    model_type: str,
    X: np.ndarray,
    y: np.ndarray,
) -> go.Figure:
    if model_type == "linear":
        values = model.coef_
        colors = ["#2ECC71" if v >= 0 else "#E74C3C" for v in values]
        title = "Coeficientes do Modelo Linear <sup>(features padronizadas)</sup>"
        y_label = "Coeficiente"
    else:
        perm = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        values = perm.importances_mean
        colors = ["#4A90E2"] * len(features)
        title = "Importância por Permutação <sup>(MLP)</sup>"
        y_label = "Redução média no RMSE"

    fig = go.Figure(go.Bar(
        x=features,
        y=values,
        marker_color=colors,
        text=[f"{v:.4f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Feature",
        yaxis_title=y_label,
        template="plotly_white",
        height=370,
    )
    return fig

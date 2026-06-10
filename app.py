"""Análise de Desempenho de Alunos — aplicação Streamlit principal."""

import pandas as pd
import streamlit as st

from modules.data_loader import (
    REQUIRED_COLUMNS,
    get_identifier_columns,
    load_and_validate_csv,
)
from modules.model import run_pipeline
from modules.statistics import compute_statistics
from modules.visualization import (
    plot_correlation_matrix,
    plot_distributions,
    plot_scatter_correlations,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Análise de Alunos",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.6rem; }
[data-testid="stMetricDelta"] { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

FEATURES = ["Hits no curso", "Dias com acesso", "Recursos com acesso"]
TARGET   = "Nota final"

# ── Cached pipeline wrapper ───────────────────────────────────────────────────
@st.cache_data(show_spinner="Treinando modelo…")
def _cached_pipeline(df: pd.DataFrame, model_type: str, threshold: float) -> dict:
    return run_pipeline(df, FEATURES, TARGET, model_type, threshold)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎓 Configurações")

    uploaded_file = st.file_uploader(
        "Carregar arquivo CSV",
        type=["csv"],
        help="O arquivo deve conter as colunas: " + ", ".join(f'"{c}"' for c in REQUIRED_COLUMNS),
    )

    separator = ","
    model_choice = "Regressão Linear"
    risk_threshold = 5.0

    if uploaded_file:
        sep_map = {",": "Vírgula  ( , )", ";": "Ponto-e-vírgula  ( ; )", "\t": "Tabulação  ( ⇥ )"}
        separator = st.selectbox(
            "Separador de colunas",
            options=list(sep_map.keys()),
            format_func=lambda k: sep_map[k],
        )

        st.divider()
        st.subheader("Modelo preditivo")
        model_choice = st.radio(
            "Algoritmo",
            ["Regressão Linear", "MLP (Rede Neural)"],
            help="Regressão Linear é mais interpretável; MLP pode capturar relações não-lineares.",
        )

        st.divider()
        st.subheader("Limiar de risco")
        risk_threshold = st.slider(
            "Nota mínima esperada",
            min_value=0.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
            help="Alunos com nota prevista abaixo deste valor serão sinalizados como 'em risco'.",
        )


# ── Landing page (no file) ────────────────────────────────────────────────────
if uploaded_file is None:
    st.title("🎓 Análise de Desempenho de Alunos")
    st.markdown(
        "Faça o upload de um arquivo CSV no painel lateral para começar a análise.\n\n"
        "A aplicação irá exibir estatísticas, gráficos, métricas do modelo preditivo e "
        "identificar automaticamente os alunos em risco de reprovação."
    )
    st.divider()

    st.subheader("Formato esperado do CSV")
    sample = pd.DataFrame({
        "Hits no curso":        [320, 85, 210, 40, 175],
        "Dias com acesso":      [45, 12, 30, 8, 25],
        "Recursos com acesso":  [18, 4, 12, 2, 9],
        "Nota final":           [8.7, 3.2, 7.1, 1.5, 6.0],
    })
    st.dataframe(sample, use_container_width=False)
    st.caption("Colunas adicionais (ex: ID, Nome do Aluno) são aceitas e preservadas na tabela de risco.")
    st.stop()


# ── Load & validate ───────────────────────────────────────────────────────────
df, error = load_and_validate_csv(uploaded_file, separator)

if error:
    st.error(f"❌ {error}")
    st.stop()

rows_dropped = df.attrs.get("rows_dropped", 0)


# ── Sidebar filters (after data is loaded) ────────────────────────────────────
with st.sidebar:
    st.divider()
    st.subheader("Filtros")

    filters: dict[str, tuple[float, float]] = {}
    for col in FEATURES:
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        if col_min < col_max:
            low, high = st.slider(
                col,
                min_value=col_min,
                max_value=col_max,
                value=(col_min, col_max),
                key=f"filter_{col}",
            )
            filters[col] = (low, high)

df_filtered = df.copy()
for col, (lo, hi) in filters.items():
    df_filtered = df_filtered[(df_filtered[col] >= lo) & (df_filtered[col] <= hi)]
df_filtered = df_filtered.reset_index(drop=True)

n_total    = len(df)
n_filtered = len(df_filtered)


# ── Header & status ───────────────────────────────────────────────────────────
st.title("🎓 Análise de Desempenho de Alunos")

info_parts = [f"**{n_filtered}** de **{n_total}** alunos exibidos"]
if rows_dropped:
    info_parts.append(f"⚠️ {rows_dropped} linha(s) ignorada(s) por valores inválidos")
st.caption("  ·  ".join(info_parts))

if n_filtered == 0:
    st.warning("Nenhum aluno corresponde aos filtros selecionados. Ajuste os sliders no painel lateral.")
    st.stop()


# ── Run model pipeline (cached) ───────────────────────────────────────────────
model_type = "linear" if model_choice == "Regressão Linear" else "mlp"
pipeline   = None
min_rows_for_model = 10

if n_filtered >= min_rows_for_model:
    pipeline = _cached_pipeline(df_filtered, model_type, risk_threshold)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_overview, tab_viz, tab_model, tab_risk = st.tabs([
    "📋 Visão Geral",
    "📊 Visualizações",
    "🤖 Modelo Preditivo",
    "⚠️ Alunos em Risco",
])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — Visão Geral
# ──────────────────────────────────────────────────────────────────────────────
with tab_overview:
    st.header("Visão Geral")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alunos", n_filtered)
    c2.metric("Nota Média",   f"{df_filtered[TARGET].mean():.2f}")
    c3.metric("Nota Mínima",  f"{df_filtered[TARGET].min():.2f}")
    c4.metric("Nota Máxima",  f"{df_filtered[TARGET].max():.2f}")

    st.divider()

    col_data, col_stats = st.columns([3, 2], gap="large")

    with col_data:
        st.subheader("Dados carregados")
        st.dataframe(df_filtered, use_container_width=True, height=420)

    with col_stats:
        st.subheader("Estatísticas descritivas")
        stats_df = compute_statistics(df_filtered[FEATURES + [TARGET]])
        st.dataframe(stats_df, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — Visualizações
# ──────────────────────────────────────────────────────────────────────────────
with tab_viz:
    st.header("Visualizações")

    st.subheader("Distribuições")
    dist_figs = plot_distributions(df_filtered, FEATURES + [TARGET])
    cols = st.columns(4)
    for fig, col in zip(dist_figs, cols):
        col.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Correlação de cada feature com a Nota Final")
    scatter_figs = plot_scatter_correlations(df_filtered, FEATURES, TARGET)
    cols = st.columns(3)
    for fig, col in zip(scatter_figs, cols):
        col.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Matriz de Correlação")
    corr_fig = plot_correlation_matrix(df_filtered, FEATURES + [TARGET])
    st.plotly_chart(corr_fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — Modelo Preditivo
# ──────────────────────────────────────────────────────────────────────────────
with tab_model:
    st.header("Modelo Preditivo")

    if pipeline is None:
        st.warning(
            f"São necessários pelo menos {min_rows_for_model} registros para treinar o modelo. "
            f"Conjunto atual: **{n_filtered}** aluno(s). Ajuste os filtros ou carregue mais dados."
        )
    else:
        m = pipeline["metrics"]

        c1, c2, c3 = st.columns(3)
        c1.metric("RMSE",  f"{m['rmse']:.4f}", help="Raiz do Erro Quadrático Médio — quanto menor, melhor")
        c2.metric("R²",    f"{m['r2']:.4f}",   help="Proporção da variância explicada — 1.0 é perfeito")
        c3.metric("MAE",   f"{m['mae']:.4f}",  help="Erro Absoluto Médio — quanto menor, melhor")

        st.divider()

        col_eval, col_imp = st.columns(2, gap="large")
        with col_eval:
            st.plotly_chart(pipeline["eval_fig"],       use_container_width=True)
        with col_imp:
            st.plotly_chart(pipeline["importance_fig"], use_container_width=True)

        with st.expander("ℹ️ Como interpretar as métricas"):
            st.markdown("""
| Métrica | Significado |
|---------|-------------|
| **RMSE** | Erro médio em unidades de nota; ex: RMSE = 1.2 → erro típico de ±1.2 pontos |
| **R²** | 1.0 = modelo perfeito; 0.0 = equivalente à média; valores negativos indicam modelo ruim |
| **MAE** | Média dos erros absolutos, menos sensível a outliers que o RMSE |

O gráfico de avaliação usa **20 % dos dados como conjunto de teste** (nunca vistos pelo modelo durante o treino).
            """)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 — Alunos em Risco
# ──────────────────────────────────────────────────────────────────────────────
with tab_risk:
    st.header("Alunos em Risco")

    if pipeline is None:
        st.warning(
            f"São necessários pelo menos {min_rows_for_model} registros. "
            f"Conjunto atual: **{n_filtered}** aluno(s)."
        )
    else:
        at_risk_df = pipeline["at_risk_df"]
        result_df  = pipeline["result_df"]
        n_risk     = len(at_risk_df)
        pct_risk   = n_risk / n_filtered * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Total de Alunos", n_filtered)
        c2.metric(
            "Em Risco",
            n_risk,
            delta=f"{pct_risk:.1f}% do total",
            delta_color="inverse",
        )
        c3.metric("Limiar de Risco", f"{risk_threshold:.1f} pts")

        st.divider()

        if n_risk == 0:
            st.success(
                f"✅ Nenhum aluno com nota prevista abaixo de **{risk_threshold:.1f}** "
                "com os filtros e limiar atuais."
            )
        else:
            st.warning(
                f"⚠️ **{n_risk} aluno(s)** com nota prevista abaixo de **{risk_threshold:.1f}**."
            )
            st.subheader("Alunos em Risco — ordenados por risco crescente")

            def _style_risk_row(row):
                color = "background-color: #ffe8e8; color: #c0392b; font-weight: 600"
                return [color] * len(row)

            st.dataframe(
                at_risk_df.style.apply(_style_risk_row, axis=1),
                use_container_width=True,
            )

            csv_export = at_risk_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Exportar alunos em risco (.csv)",
                data=csv_export,
                file_name="alunos_em_risco.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Todos os Alunos com Previsões")

        def _style_status(val: str) -> str:
            if "Em Risco" in str(val):
                return "background-color: #ffe8e8; color: #c0392b; font-weight: 600"
            return "background-color: #e8f8e8; color: #27ae60"

        st.dataframe(
            result_df.style.map(_style_status, subset=["Status"]),
            use_container_width=True,
            height=420,
        )

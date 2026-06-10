import pandas as pd


def compute_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a human-readable descriptive statistics table for numeric columns."""
    stats = df.describe().T
    stats.index.name = "Coluna"

    stats.columns = [
        "Contagem", "Média", "Desvio Padrão",
        "Mínimo", "Q1 (25%)", "Mediana (50%)", "Q3 (75%)", "Máximo",
    ]

    stats["Assimetria"] = df.skew(numeric_only=True)
    stats["Curtose"] = df.kurt(numeric_only=True)

    return stats.round(4)

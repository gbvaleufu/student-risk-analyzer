import io
import pandas as pd

REQUIRED_COLUMNS = [
    "Hits no curso",
    "Dias com acesso",
    "Recursos com acesso",
    "Nota final",
]


def load_and_validate_csv(file, separator: str = ",") -> tuple[pd.DataFrame | None, str | None]:
    """Load CSV, validate required columns and numeric types.

    Returns (DataFrame, None) on success or (None, error_message) on failure.
    Extra columns beyond the required ones are preserved.
    """
    try:
        content = file.read()
        df = pd.read_csv(io.BytesIO(content), sep=separator)

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            cols_str = ", ".join(f'"{c}"' for c in missing)
            return None, f"Colunas ausentes no arquivo: {cols_str}"

        for col in REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        before = len(df)
        df = df.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

        if len(df) == 0:
            return None, "Nenhum registro válido após remover linhas com valores ausentes."

        dropped = before - len(df)
        if dropped > 0:
            df.attrs["rows_dropped"] = dropped

        return df, None

    except Exception as exc:
        return None, f"Erro de leitura: {exc}"


def get_identifier_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that are not part of the required feature/target set."""
    return [c for c in df.columns if c not in REQUIRED_COLUMNS]

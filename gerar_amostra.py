"""Gera um CSV de exemplo com dados sintéticos para testar a aplicação."""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 120


def generate_students(n: int) -> pd.DataFrame:
    hits      = RNG.integers(10,  500, n).astype(float)
    days      = RNG.integers(1,   60,  n).astype(float)
    resources = RNG.integers(1,   30,  n).astype(float)

    # Nota correlacionada com as features + ruído
    grade = (
        0.008 * hits
        + 0.06  * days
        + 0.12  * resources
        + RNG.normal(0, 0.8, n)
    )
    grade = np.clip(grade, 0, 10).round(1)

    return pd.DataFrame({
        "ID do Aluno":          [f"A{i+1:03d}" for i in range(n)],
        "Hits no curso":        hits.astype(int),
        "Dias com acesso":      days.astype(int),
        "Recursos com acesso":  resources.astype(int),
        "Nota final":           grade,
    })


if __name__ == "__main__":
    df = generate_students(N)
    path = "dados_alunos.csv"
    df.to_csv(path, index=False)

    print(f"Arquivo '{path}' gerado com {N} alunos.")
    print(df.describe().to_string())

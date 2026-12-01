from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURE_COLS = [
    "pobreza_infantil_pct",
    "hogares_nbi_pct",
    "barrios_renabap",
    "abandono_secundaria_pct",
    "sobreedad_secundaria_pct",
    "bajo_desempeno_aprender_pct",
    "escuelas_sin_conectividad_pct",
]
TARGET_COL = "prioridad_alta"


def cargar_datos(filepath: str | Path = "data/zonas_argentina_ampliado.csv") -> tuple[pd.DataFrame, pd.Series]:
    """Carga el dataset y separa X (features) e y (target)."""
    df = pd.read_csv(filepath)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


def construir_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Define los tres pipelines de clasificación solicitados."""
    pipelines = {
        "Dummy (Baseline)": Pipeline([
            ("classifier", DummyClassifier(strategy="most_frequent", random_state=random_state))
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=random_state))
        ]),
        "Random Forest": Pipeline([
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=random_state))
        ]),
    }
    return pipelines


def entrenar_y_evaluar(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    pipelines: dict[str, Pipeline],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Pipeline]]:
    """Entrena cada modelo y calcula las métricas de evaluación en test para la clase 1."""
    metricas = []
    matrices_conf = {}
    modelos_entrenados = {}

    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        metricas.append({
            "Modelo": name,
            "Accuracy": round(acc, 4),
            "Precision (Clase 1)": round(prec, 4),
            "Recall (Clase 1)": round(rec, 4),
            "F1-Score (Clase 1)": round(f1, 4),
        })
        matrices_conf[name] = cm
        modelos_entrenados[name] = pipeline

    return pd.DataFrame(metricas), matrices_conf, modelos_entrenados


def guardar_matriz_confusion(
    y_test: pd.Series,
    y_pred: np.ndarray,
    modelo_nombre: str,
    output_path: str | Path = "outputs/matriz_confusion.png",
) -> None:
    """Genera y guarda el gráfico de la matriz de confusión del mejor modelo."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    _fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Prioridad Alta (1)"])
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d")
    ax.set_title(f"Matriz de Confusión - {modelo_nombre}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


def main() -> None:
    X, y = cargar_datos()

    # Split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipelines = construir_pipelines(random_state=RANDOM_STATE)
    df_metricas, matrices_conf, modelos_entrenados = entrenar_y_evaluar(
        X_train, X_test, y_train, y_test, pipelines
    )

    print("--- Tabla Comparativa de Métricas en Test (Clase 1 = Prioridad Alta) ---")
    print(df_metricas.to_string(index=False), "\n")

    print("--- Matrices de Confusión por Modelo ---")
    for name, cm in matrices_conf.items():
        print(f"\n{name}:")
        print(cm)

    # Identificar mejor modelo según F1-Score (Clase 1)
    mejor_modelo_nombre = df_metricas.loc[df_metricas["F1-Score (Clase 1)"].idxmax(), "Modelo"]
    mejor_pipeline = modelos_entrenados[mejor_modelo_nombre]
    y_pred_mejor = mejor_pipeline.predict(X_test)

    # Guardar matriz de confusión del mejor modelo
    output_png = "outputs/matriz_confusion.png"
    guardar_matriz_confusion(y_test, y_pred_mejor, mejor_modelo_nombre, output_path=output_png)
    print(f"\nMatriz de confusión del mejor modelo ({mejor_modelo_nombre}) guardada en: {Path(output_png).resolve()}")


if __name__ == "__main__":
    main()

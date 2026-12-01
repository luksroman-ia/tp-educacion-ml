from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.agrupamiento import asignar_clusters, cargar_y_preparar_datos, evaluar_kmeans
from src.clasificacion import construir_pipelines


@pytest.fixture
def sample_data() -> pd.DataFrame:
    filepath = Path("data/zonas_argentina_ampliado.csv")
    if not filepath.exists():
        pytest.skip("Dataset ampliado no encontrado.")
    return pd.read_csv(filepath)


def test_agrupamiento_output_shapes(sample_data: pd.DataFrame) -> None:
    """Verifica formas de salida y ausencia de NaN en el escalado y asignación de KMeans."""
    _, X, X_scaled, _ = cargar_y_preparar_datos()
    assert X_scaled.shape == X.shape
    assert not np.isnan(X_scaled).any()

    df_eval = evaluar_kmeans(X_scaled, k_values=range(2, 4))
    assert len(df_eval) == 2
    assert "inercia" in df_eval.columns
    assert "silhouette_score" in df_eval.columns

    df_clustered, _ = asignar_clusters(sample_data, X_scaled, k=3)
    assert "cluster" in df_clustered.columns
    assert df_clustered["cluster"].nunique() <= 3
    assert not df_clustered["cluster"].isna().any()


def test_clasificacion_pipelines_and_leakage(sample_data: pd.DataFrame) -> None:
    """Verifica que train/test split no tenga fuga, y que las predicciones sean válidas sin NaN."""
    feature_cols = [
        "pobreza_infantil_pct",
        "hogares_nbi_pct",
        "barrios_renabap",
        "abandono_secundaria_pct",
        "sobreedad_secundaria_pct",
        "bajo_desempeno_aprender_pct",
        "escuelas_sin_conectividad_pct",
    ]
    X = sample_data[feature_cols]
    y = sample_data["prioridad_alta"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Verificar que no hay solapamiento de índices (cero fuga en partición)
    train_indices = set(X_train.index)
    test_indices = set(X_test.index)
    assert train_indices.isdisjoint(test_indices)

    pipelines = construir_pipelines(random_state=42)
    for pipeline in pipelines.values():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        assert len(y_pred) == len(y_test)
        assert not np.isnan(y_pred).any()
        assert set(y_pred).issubset({0, 1})

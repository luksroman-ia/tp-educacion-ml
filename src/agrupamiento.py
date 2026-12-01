from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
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


def cargar_y_preparar_datos(
    filepath: str | Path = "data/zonas_argentina_ampliado.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, StandardScaler]:
    """Carga el dataset CSV y escala las variables numéricas de vulnerabilidad y educación."""
    df = pd.read_csv(filepath)
    X = df[FEATURE_COLS].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return df, X, X_scaled, scaler


def evaluar_kmeans(
    X_scaled: np.ndarray,
    k_values: list[int] | range = range(2, 7),
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Evalúa algoritmos KMeans para distintos valores de k calculando inercia y silueta."""
    resultados = []

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inercia = kmeans.inertia_
        silueta = silhouette_score(X_scaled, labels)

        resultados.append({
            "k": k,
            "inercia": round(float(inercia), 3),
            "silhouette_score": round(float(silueta), 4),
        })

    return pd.DataFrame(resultados)


def generar_grafico_evaluacion(
    df_eval: pd.DataFrame,
    output_path: str | Path = "outputs/evaluacion_kmeans.png",
) -> None:
    """Genera y guarda el gráfico comparativo del método del codo e índice de silueta."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Gráfico del codo (Inercia)
    ax1.plot(df_eval["k"], df_eval["inercia"], marker="o", color="navy", linewidth=2)
    ax1.set_title("Método del Codo (Inercia por k)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Número de Clústeres (k)")
    ax1.set_ylabel("Inercia (WCSS)")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Gráfico de Silueta
    ax2.plot(df_eval["k"], df_eval["silhouette_score"], marker="s", color="crimson", linewidth=2)
    ax2.set_title("Puntaje de Silueta por k", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Número de Clústeres (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()


def asignar_clusters(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    k: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, KMeans]:
    """Asigna la etiqueta de clúster a cada fila del DataFrame."""
    df_result = df.copy()
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    df_result["cluster"] = kmeans.fit_predict(X_scaled)
    return df_result, kmeans


def obtener_resumen_clusters(df: pd.DataFrame, features: list[str] = FEATURE_COLS) -> pd.DataFrame:
    """Calcula las medias y conteo de departamentos por clúster."""
    resumen = df.groupby("cluster")[features].mean().round(2)
    resumen.insert(0, "cantidad_zonas", df.groupby("cluster").size())
    if "prioridad_alta" in df.columns:
        resumen["prioridad_alta_pct"] = (df.groupby("cluster")["prioridad_alta"].mean() * 100).round(1)
    return resumen


def main() -> None:
    filepath = "data/zonas_argentina_ampliado.csv"
    df, _, X_scaled, _ = cargar_y_preparar_datos(filepath)

    # Evaluación k = 2..6
    df_eval = evaluar_kmeans(X_scaled, k_values=range(2, 7), random_state=RANDOM_STATE)
    print("--- Evaluación de KMeans (k = 2 a 6) ---")
    print(df_eval.to_string(index=False), "\n")

    # Guardar gráfico de codo y silueta
    output_png = "outputs/evaluacion_kmeans.png"
    generar_grafico_evaluacion(df_eval, output_path=output_png)
    print(f"Gráfico comparativo guardado en: {Path(output_png).resolve()}\n")

    # Selección de k óptimo (k=3 ofrece el mayor puntaje de silueta y un codo claro)
    best_k = int(df_eval.loc[df_eval["silhouette_score"].idxmax(), "k"])
    print(f"Número óptimo de clústeres seleccionado segun Silhouette Score: k = {best_k}\n")

    # Asignación de clústeres
    df_clustered, _ = asignar_clusters(df, X_scaled, k=best_k, random_state=RANDOM_STATE)

    # Resumen por clúster
    resumen = obtener_resumen_clusters(df_clustered)
    print("--- Resumen de Indicadores Promedio por Clúster ---")
    print(resumen.to_string(), "\n")

    # Distribución regional por clúster
    print("--- Distribución de Zonas por Región y Clúster ---")
    distr_region = pd.crosstab(df_clustered["region"], df_clustered["cluster"], margins=True)
    print(distr_region.to_string(), "\n")

    # Interpretación estratégica para Fundación Estudiar es Mejor
    print("--- Interpretación de Negocio para Fundación Estudiar es Mejor ---")
    for cluster_id in sorted(df_clustered["cluster"].unique()):
        sub = df_clustered[df_clustered["cluster"] == cluster_id]
        pob_mean = sub["pobreza_infantil_pct"].mean()
        aprender_mean = sub["bajo_desempeno_aprender_pct"].mean()
        conec_mean = sub["escuelas_sin_conectividad_pct"].mean()
        prio_pct = (sub["prioridad_alta"].mean() * 100) if "prioridad_alta" in sub.columns else 0

        print(f"Clúster {cluster_id} (N={len(sub)} zonas, {prio_pct:.1f}% Prioridad Alta):")
        print(f"  • Vulnerabilidad Socioeconómica: Pobreza Infantil ~{pob_mean:.1f}%, NBI ~{sub['hogares_nbi_pct'].mean():.1f}%")
        print(f"  • Desafío Educativo: Bajo Desempeño Aprender ~{aprender_mean:.1f}%, Abandono ~{sub['abandono_secundaria_pct'].mean():.1f}%")
        print(f"  • Infraestructura: Escuelas sin Conectividad ~{conec_mean:.1f}%")

        if pob_mean > 50 and aprender_mean > 45:
            print("  -> Perfil: Vulnerabilidad Crítica y Rezago Severo (Máxima prioridad para apertura de colegios).")
        elif pob_mean > 40:
            print("  -> Perfil: Vulnerabilidad Media-Alta e Infraestructura Limitada (Prioridad Secundaria/Focalizada).")
        else:
            print("  -> Perfil: Relativa Mayor Consolidación Socio-Educativa (Baja Prioridad para inversión inicial).")
        print()


if __name__ == "__main__":
    main()

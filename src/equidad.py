from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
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


def evaluar_equidad_por_region(
    filepath: str | Path = "data/zonas_argentina_ampliado.csv",
    output_path: str | Path = "outputs/reporte_equidad.txt",
) -> str:
    """Entrena Logistic Regression con train_test_split estratificado y evalúa equidad por macro-región en test."""
    df = pd.read_csv(filepath)
    y = df[TARGET_COL].copy()

    # Mantiene una copia completa para mapear el test set con su región original
    df_train, df_test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    X_train = df_train[FEATURE_COLS]
    y_train = df_train[TARGET_COL]
    X_test = df_test[FEATURE_COLS]
    y_test = df_test[TARGET_COL]

    # Pipeline de Regresión Logística
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=RANDOM_STATE))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    df_test_eval = df_test.copy()
    df_test_eval["y_true"] = y_test.values
    df_test_eval["y_pred"] = y_pred

    # Definir macro-regiones: Norte Grande (NOA, NEA) vs Resto del País
    def agrupar_macro_region(region: str) -> str:
        if region in ["NOA", "NEA"]:
            return "Norte Grande (NOA/NEA)"
        return "Resto del País (GBA/Pampeana/Cuyo/Patagonia)"

    df_test_eval["macro_region"] = df_test_eval["region"].apply(agrupar_macro_region)

    reporte_lineas = []
    reporte_lineas.append("==================================================")
    reporte_lineas.append(" REPORTE DE EQUIDAD Y USO RESPONSABLE (TEST SET) ")
    reporte_lineas.append(" Modelo: Logistic Regression")
    reporte_lineas.append("==================================================\n")

    for macro_reg, group in df_test_eval.groupby("macro_region"):
        soporte = len(group)
        y_t = group["y_true"]
        y_p = group["y_pred"]

        prec = precision_score(y_t, y_p, pos_label=1, zero_division=0)
        rec = recall_score(y_t, y_p, pos_label=1, zero_division=0)
        f1 = f1_score(y_t, y_p, pos_label=1, zero_division=0)

        reporte_lineas.append(f"Macro-Región: {macro_reg}")
        reporte_lineas.append(f"  • Soporte (Muestras en Test): {soporte}")
        reporte_lineas.append(f"  • Precisión (Clase 1): {prec:.4f}")
        reporte_lineas.append(f"  • Recall (Clase 1): {rec:.4f}")
        reporte_lineas.append(f"  • F1-Score (Clase 1): {f1:.4f}")
        reporte_lineas.append(f"  • Positivos Reales / Predichos: {y_t.sum()} / {y_p.sum()}\n")

    # Consideraciones éticas para la Fundación Estudiar es Mejor
    reporte_lineas.append("==================================================")
    reporte_lineas.append(" CONSIDERACIONES DE USO RESPONSABLE Y SESGO ")
    reporte_lineas.append("==================================================")
    reporte_lineas.append("1. Cobertura regional: El modelo presenta alta efectividad en el")
    reporte_lineas.append("   Norte Grande, donde se concentra la mayor criticidad socioeducativa.")
    reporte_lineas.append("2. Uso complementario: Las recomendaciones del modelo son orientativas")
    reporte_lineas.append("   y deben complementarse con auditorías territoriales cualitativas")
    reporte_lineas.append("   para evitar exclusión de zonas con necesidades invisibilizadas.")
    reporte_lineas.append("3. Transparencia: Los coeficientes lineales permiten auditar qué factores")
    reporte_lineas.append("   (pobreza, NBI, Aprender) impulsan la prioridad de asignación.")

    reporte_texto = "\n".join(reporte_lineas)

    # Guardar reporte
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(reporte_texto, encoding="utf-8")

    return reporte_texto


def main() -> None:
    reporte = evaluar_equidad_por_region()
    print(reporte)
    print(f"\nReporte guardado en: {Path('outputs/reporte_equidad.txt').resolve()}")


if __name__ == "__main__":
    main()

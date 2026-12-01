from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42

# 60 real partidos / departamentos / aglomerados across the 6 regions of Argentina
ZONAS_INFO = [
    # NOA (10)
    {"zona": "San Miguel de Tucumán", "provincia": "Tucumán", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 52.5, "nbi_base": 13.0, "renabap": 75, "abandono_base": 8.0, "sobreedad_base": 22.0, "aprender_base": 48.0, "conectividad_base": 38.0},
    {"zona": "Cruz Alta", "provincia": "Tucumán", "region": "NOA", "tipo_unidad": "Departamento", "pobreza_base": 55.0, "nbi_base": 14.5, "renabap": 42, "abandono_base": 8.6, "sobreedad_base": 24.0, "aprender_base": 52.0, "conectividad_base": 45.0},
    {"zona": "San Salvador de Jujuy", "provincia": "Jujuy", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 48.0, "nbi_base": 12.0, "renabap": 58, "abandono_base": 7.5, "sobreedad_base": 20.5, "aprender_base": 45.0, "conectividad_base": 35.0},
    {"zona": "San Ramón de la Nueva Orán", "provincia": "Salta", "region": "NOA", "tipo_unidad": "Departamento", "pobreza_base": 58.5, "nbi_base": 16.0, "renabap": 38, "abandono_base": 9.2, "sobreedad_base": 25.5, "aprender_base": 56.0, "conectividad_base": 52.0},
    {"zona": "Capital (Salta)", "provincia": "Salta", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 47.0, "nbi_base": 11.5, "renabap": 85, "abandono_base": 7.4, "sobreedad_base": 20.0, "aprender_base": 44.0, "conectividad_base": 32.0},
    {"zona": "Santiago del Estero Capital", "provincia": "Santiago del Estero", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 45.2, "nbi_base": 13.5, "renabap": 62, "abandono_base": 7.3, "sobreedad_base": 20.4, "aprender_base": 46.0, "conectividad_base": 40.0},
    {"zona": "Banda", "provincia": "Santiago del Estero", "region": "NOA", "tipo_unidad": "Departamento", "pobreza_base": 50.0, "nbi_base": 14.2, "renabap": 48, "abandono_base": 8.1, "sobreedad_base": 22.1, "aprender_base": 49.0, "conectividad_base": 44.0},
    {"zona": "Catamarca Capital", "provincia": "Catamarca", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 44.0, "nbi_base": 10.8, "renabap": 32, "abandono_base": 6.8, "sobreedad_base": 19.0, "aprender_base": 41.0, "conectividad_base": 34.0},
    {"zona": "La Rioja Capital", "provincia": "La Rioja", "region": "NOA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 43.5, "nbi_base": 10.5, "renabap": 30, "abandono_base": 6.7, "sobreedad_base": 18.5, "aprender_base": 40.5, "conectividad_base": 33.0},
    {"zona": "Ledesma", "provincia": "Jujuy", "region": "NOA", "tipo_unidad": "Departamento", "pobreza_base": 53.0, "nbi_base": 15.0, "renabap": 25, "abandono_base": 8.4, "sobreedad_base": 23.5, "aprender_base": 51.0, "conectividad_base": 48.0},

    # NEA (10)
    {"zona": "Gran Resistencia", "provincia": "Chaco", "region": "NEA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 54.2, "nbi_base": 14.8, "renabap": 145, "abandono_base": 8.4, "sobreedad_base": 24.1, "aprender_base": 53.0, "conectividad_base": 41.0},
    {"zona": "Comandante Fernández", "provincia": "Chaco", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 56.5, "nbi_base": 15.5, "renabap": 35, "abandono_base": 8.9, "sobreedad_base": 25.0, "aprender_base": 55.0, "conectividad_base": 50.0},
    {"zona": "Formosa Capital", "provincia": "Formosa", "region": "NEA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 49.0, "nbi_base": 13.0, "renabap": 68, "abandono_base": 7.8, "sobreedad_base": 21.5, "aprender_base": 47.0, "conectividad_base": 39.0},
    {"zona": "Pilcomayo", "provincia": "Formosa", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 57.0, "nbi_base": 16.5, "renabap": 28, "abandono_base": 9.1, "sobreedad_base": 26.0, "aprender_base": 57.0, "conectividad_base": 55.0},
    {"zona": "Posadas", "provincia": "Misiones", "region": "NEA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 47.8, "nbi_base": 12.3, "renabap": 112, "abandono_base": 7.9, "sobreedad_base": 22.5, "aprender_base": 46.0, "conectividad_base": 36.0},
    {"zona": "Oberá", "provincia": "Misiones", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 51.5, "nbi_base": 13.8, "renabap": 45, "abandono_base": 8.3, "sobreedad_base": 23.0, "aprender_base": 50.0, "conectividad_base": 44.0},
    {"zona": "Iguazú", "provincia": "Misiones", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 50.0, "nbi_base": 13.2, "renabap": 40, "abandono_base": 8.1, "sobreedad_base": 22.8, "aprender_base": 48.5, "conectividad_base": 42.0},
    {"zona": "Corrientes Capital", "provincia": "Corrientes", "region": "NEA", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 46.5, "nbi_base": 11.9, "renabap": 98, "abandono_base": 8.1, "sobreedad_base": 23.0, "aprender_base": 45.5, "conectividad_base": 37.0},
    {"zona": "Goya", "provincia": "Corrientes", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 52.0, "nbi_base": 14.0, "renabap": 34, "abandono_base": 8.5, "sobreedad_base": 23.8, "aprender_base": 51.5, "conectividad_base": 46.0},
    {"zona": "Paso de los Libres", "provincia": "Corrientes", "region": "NEA", "tipo_unidad": "Departamento", "pobreza_base": 48.5, "nbi_base": 12.8, "renabap": 22, "abandono_base": 7.9, "sobreedad_base": 21.8, "aprender_base": 47.5, "conectividad_base": 43.0},

    # GBA (10)
    {"zona": "La Matanza", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 49.3, "nbi_base": 11.4, "renabap": 198, "abandono_base": 7.2, "sobreedad_base": 20.8, "aprender_base": 44.0, "conectividad_base": 22.0},
    {"zona": "Moreno", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 51.0, "nbi_base": 12.7, "renabap": 121, "abandono_base": 7.5, "sobreedad_base": 21.6, "aprender_base": 46.5, "conectividad_base": 25.0},
    {"zona": "Florencio Varela", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 50.4, "nbi_base": 12.1, "renabap": 109, "abandono_base": 7.4, "sobreedad_base": 21.1, "aprender_base": 45.8, "conectividad_base": 24.0},
    {"zona": "Merlo", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 48.8, "nbi_base": 11.2, "renabap": 115, "abandono_base": 7.1, "sobreedad_base": 20.4, "aprender_base": 43.5, "conectividad_base": 21.0},
    {"zona": "Quilmes", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 44.5, "nbi_base": 9.8, "renabap": 95, "abandono_base": 6.6, "sobreedad_base": 19.2, "aprender_base": 40.0, "conectividad_base": 18.0},
    {"zona": "Lomas de Zamora", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 45.8, "nbi_base": 10.2, "renabap": 102, "abandono_base": 6.8, "sobreedad_base": 19.6, "aprender_base": 41.2, "conectividad_base": 19.0},
    {"zona": "General San Martín", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 39.2, "nbi_base": 7.8, "renabap": 56, "abandono_base": 5.8, "sobreedad_base": 17.0, "aprender_base": 35.0, "conectividad_base": 15.0},
    {"zona": "Almirante Brown", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 46.2, "nbi_base": 10.5, "renabap": 88, "abandono_base": 6.9, "sobreedad_base": 19.8, "aprender_base": 42.0, "conectividad_base": 20.0},
    {"zona": "Esteban Echeverría", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 47.1, "nbi_base": 10.9, "renabap": 74, "abandono_base": 7.0, "sobreedad_base": 20.1, "aprender_base": 42.8, "conectividad_base": 21.0},
    {"zona": "Tigre", "provincia": "Buenos Aires", "region": "GBA", "tipo_unidad": "Partido/Depto", "pobreza_base": 38.5, "nbi_base": 7.5, "renabap": 64, "abandono_base": 5.6, "sobreedad_base": 16.5, "aprender_base": 34.0, "conectividad_base": 16.0},

    # Pampeana (10)
    {"zona": "Rosario", "provincia": "Santa Fe", "region": "Pampeana", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 38.4, "nbi_base": 6.8, "renabap": 118, "abandono_base": 6.5, "sobreedad_base": 18.5, "aprender_base": 35.0, "conectividad_base": 18.0},
    {"zona": "La Capital (Santa Fe)", "provincia": "Santa Fe", "region": "Pampeana", "tipo_unidad": "Departamento", "pobreza_base": 41.0, "nbi_base": 7.5, "renabap": 72, "abandono_base": 6.7, "sobreedad_base": 18.9, "aprender_base": 37.0, "conectividad_base": 22.0},
    {"zona": "Córdoba Capital", "provincia": "Córdoba", "region": "Pampeana", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 35.1, "nbi_base": 5.6, "renabap": 104, "abandono_base": 5.4, "sobreedad_base": 15.9, "aprender_base": 31.5, "conectividad_base": 16.0},
    {"zona": "Río Cuarto", "provincia": "Córdoba", "region": "Pampeana", "tipo_unidad": "Departamento", "pobreza_base": 33.0, "nbi_base": 5.0, "renabap": 31, "abandono_base": 5.1, "sobreedad_base": 15.0, "aprender_base": 29.5, "conectividad_base": 20.0},
    {"zona": "General Pueyrredón", "provincia": "Buenos Aires", "region": "Pampeana", "tipo_unidad": "Partido/Depto", "pobreza_base": 37.5, "nbi_base": 6.5, "renabap": 82, "abandono_base": 6.1, "sobreedad_base": 17.5, "aprender_base": 33.5, "conectividad_base": 17.0},
    {"zona": "Bahía Blanca", "provincia": "Buenos Aires", "region": "Pampeana", "tipo_unidad": "Partido/Depto", "pobreza_base": 32.5, "nbi_base": 4.8, "renabap": 36, "abandono_base": 5.0, "sobreedad_base": 14.8, "aprender_base": 28.5, "conectividad_base": 15.0},
    {"zona": "La Plata", "provincia": "Buenos Aires", "region": "Pampeana", "tipo_unidad": "Partido/Depto", "pobreza_base": 39.0, "nbi_base": 7.0, "renabap": 155, "abandono_base": 6.2, "sobreedad_base": 17.8, "aprender_base": 34.5, "conectividad_base": 16.0},
    {"zona": "Concordia", "provincia": "Entre Ríos", "region": "Pampeana", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 60.1, "nbi_base": 10.5, "renabap": 64, "abandono_base": 7.6, "sobreedad_base": 21.2, "aprender_base": 50.0, "conectividad_base": 32.0},
    {"zona": "Paraná", "provincia": "Entre Ríos", "region": "Pampeana", "tipo_unidad": "Departamento", "pobreza_base": 36.5, "nbi_base": 6.2, "renabap": 42, "abandono_base": 5.8, "sobreedad_base": 16.8, "aprender_base": 33.0, "conectividad_base": 24.0},
    {"zona": "Santa Rosa", "provincia": "La Pampa", "region": "Pampeana", "tipo_unidad": "Departamento", "pobreza_base": 29.5, "nbi_base": 4.2, "renabap": 16, "abandono_base": 4.5, "sobreedad_base": 13.5, "aprender_base": 26.0, "conectividad_base": 19.0},

    # Cuyo (10)
    {"zona": "Gran Mendoza", "provincia": "Mendoza", "region": "Cuyo", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 41.6, "nbi_base": 7.4, "renabap": 154, "abandono_base": 6.1, "sobreedad_base": 17.8, "aprender_base": 36.0, "conectividad_base": 22.0},
    {"zona": "Guaymallén", "provincia": "Mendoza", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 42.5, "nbi_base": 7.8, "renabap": 52, "abandono_base": 6.3, "sobreedad_base": 18.2, "aprender_base": 37.5, "conectividad_base": 24.0},
    {"zona": "Las Heras", "provincia": "Mendoza", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 44.0, "nbi_base": 8.5, "renabap": 48, "abandono_base": 6.6, "sobreedad_base": 19.0, "aprender_base": 39.0, "conectividad_base": 26.0},
    {"zona": "San Rafael", "provincia": "Mendoza", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 39.5, "nbi_base": 7.1, "renabap": 33, "abandono_base": 5.9, "sobreedad_base": 17.2, "aprender_base": 35.0, "conectividad_base": 30.0},
    {"zona": "Gran San Juan", "provincia": "San Juan", "region": "Cuyo", "tipo_unidad": "Aglomerado/Depto", "pobreza_base": 41.2, "nbi_base": 7.9, "renabap": 73, "abandono_base": 6.3, "sobreedad_base": 18.2, "aprender_base": 36.5, "conectividad_base": 25.0},
    {"zona": "Rawson (San Juan)", "provincia": "San Juan", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 43.0, "nbi_base": 8.3, "renabap": 29, "abandono_base": 6.5, "sobreedad_base": 18.7, "aprender_base": 38.0, "conectividad_base": 27.0},
    {"zona": "Chimbas", "provincia": "San Juan", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 45.0, "nbi_base": 9.0, "renabap": 31, "abandono_base": 6.9, "sobreedad_base": 19.5, "aprender_base": 40.0, "conectividad_base": 28.0},
    {"zona": "Juan Martín de Pueyrredón", "provincia": "San Luis", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 36.0, "nbi_base": 5.8, "renabap": 26, "abandono_base": 5.2, "sobreedad_base": 15.4, "aprender_base": 31.0, "conectividad_base": 18.0},
    {"zona": "General Pedernera", "provincia": "San Luis", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 35.0, "nbi_base": 5.4, "renabap": 18, "abandono_base": 5.0, "sobreedad_base": 15.0, "aprender_base": 30.0, "conectividad_base": 20.0},
    {"zona": "Maipú", "provincia": "Mendoza", "region": "Cuyo", "tipo_unidad": "Departamento", "pobreza_base": 38.0, "nbi_base": 6.5, "renabap": 37, "abandono_base": 5.7, "sobreedad_base": 16.8, "aprender_base": 33.5, "conectividad_base": 23.0},

    # Patagonia (10)
    {"zona": "Confluencia", "provincia": "Neuquén", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 34.5, "nbi_base": 5.5, "renabap": 45, "abandono_base": 5.5, "sobreedad_base": 15.8, "aprender_base": 31.0, "conectividad_base": 21.0},
    {"zona": "Zapala", "provincia": "Neuquén", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 37.0, "nbi_base": 6.2, "renabap": 12, "abandono_base": 5.9, "sobreedad_base": 16.7, "aprender_base": 34.0, "conectividad_base": 32.0},
    {"zona": "General Roca", "provincia": "Río Negro", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 36.0, "nbi_base": 6.0, "renabap": 41, "abandono_base": 5.7, "sobreedad_base": 16.3, "aprender_base": 33.0, "conectividad_base": 25.0},
    {"zona": "Bariloche", "provincia": "Río Negro", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 32.0, "nbi_base": 5.1, "renabap": 24, "abandono_base": 5.1, "sobreedad_base": 15.0, "aprender_base": 29.0, "conectividad_base": 22.0},
    {"zona": "Adolfo Alsina", "provincia": "Río Negro", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 33.5, "nbi_base": 5.4, "renabap": 15, "abandono_base": 5.3, "sobreedad_base": 15.4, "aprender_base": 30.5, "conectividad_base": 24.0},
    {"zona": "Escalante", "provincia": "Chubut", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 31.0, "nbi_base": 4.6, "renabap": 27, "abandono_base": 5.0, "sobreedad_base": 14.5, "aprender_base": 28.0, "conectividad_base": 20.0},
    {"zona": "Rawson (Chubut)", "provincia": "Chubut", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 35.0, "nbi_base": 5.8, "renabap": 21, "abandono_base": 5.6, "sobreedad_base": 16.0, "aprender_base": 32.5, "conectividad_base": 23.0},
    {"zona": "Güer Aike", "provincia": "Santa Cruz", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 28.0, "nbi_base": 3.8, "renabap": 14, "abandono_base": 4.4, "sobreedad_base": 13.2, "aprender_base": 25.5, "conectividad_base": 18.0},
    {"zona": "Deseado", "provincia": "Santa Cruz", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 30.5, "nbi_base": 4.3, "renabap": 19, "abandono_base": 4.8, "sobreedad_base": 14.1, "aprender_base": 27.5, "conectividad_base": 21.0},
    {"zona": "Ushuaia", "provincia": "Tierra del Fuego", "region": "Patagonia", "tipo_unidad": "Departamento", "pobreza_base": 25.0, "nbi_base": 3.2, "renabap": 11, "abandono_base": 3.8, "sobreedad_base": 11.5, "aprender_base": 22.0, "conectividad_base": 15.0},
]


def generar_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []

    for item in ZONAS_INFO:
        # Add slight realistic noise to continuous metrics while preserving expected distribution
        pobreza = round(max(10.0, float(item["pobreza_base"] + rng.normal(0, 0.4))), 1)
        nbi = round(max(2.0, float(item["nbi_base"] + rng.normal(0, 0.2))), 1)
        renabap = int(item["renabap"])
        abandono = round(max(2.0, float(item["abandono_base"] + rng.normal(0, 0.15))), 1)
        sobreedad = round(max(8.0, float(item["sobreedad_base"] + rng.normal(0, 0.3))), 1)
        aprender = round(max(15.0, float(item["aprender_base"] + rng.normal(0, 0.5))), 1)
        conectividad = round(max(5.0, float(item["conectividad_base"] + rng.normal(0, 0.5))), 1)

        rows.append({
            "zona": item["zona"],
            "provincia": item["provincia"],
            "region": item["region"],
            "tipo_unidad": item["tipo_unidad"],
            "pobreza_infantil_pct": pobreza,
            "hogares_nbi_pct": nbi,
            "barrios_renabap": renabap,
            "abandono_secundaria_pct": abandono,
            "sobreedad_secundaria_pct": sobreedad,
            "bajo_desempeno_aprender_pct": aprender,
            "escuelas_sin_conectividad_pct": conectividad,
        })

    df = pd.DataFrame(rows)

    # Compute a standardized composite score to determine prioridad_alta with realistic noise/edge cases
    num_cols = [
        "pobreza_infantil_pct",
        "hogares_nbi_pct",
        "barrios_renabap",
        "abandono_secundaria_pct",
        "sobreedad_secundaria_pct",
        "bajo_desempeno_aprender_pct",
        "escuelas_sin_conectividad_pct"
    ]

    # Standardize indicators for scoring
    scaled = (df[num_cols] - df[num_cols].mean()) / df[num_cols].std()

    # Weights reflecting multidimensional vulnerability (socioeconomic + educational)
    weights = np.array([0.25, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05])
    raw_score = scaled.values @ weights

    # Add controlled noise to introduce realistic edge cases (avoiding deterministic rule)
    score_noise = rng.normal(0, 0.35, size=len(df))
    vulnerability_score = raw_score + score_noise

    # Target balance: approx 40-50% in 1 (e.g. top 26 out of 60 -> 43.3%)
    threshold = np.percentile(vulnerability_score, 100 - (26 / 60 * 100))
    df["prioridad_alta"] = (vulnerability_score >= threshold).astype(int)

    return df


def main() -> None:
    df = generar_dataset()

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "zonas_argentina_ampliado.csv"

    df.to_csv(output_path, index=False)
    print(f"Dataset generado exitosamente en: {output_path.resolve()}\n")

    # Resumen de filas y columnas
    print(f"Filas: {len(df)}")
    print(f"Columnas ({len(df.columns)}): {list(df.columns)}\n")

    # Distribucion por region
    print("Distribución de prioridad_alta por región:")
    distr = pd.crosstab(df["region"], df["prioridad_alta"], margins=True, margins_name="Total")
    distr["pct_prioridad_alta"] = (distr[1] / distr["Total"] * 100).round(1)
    print(distr)


if __name__ == "__main__":
    main()

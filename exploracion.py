#En esta carpeta estan los scripts de exploración de datos.

##Revisa valores nulos/vacíos (isna().sum()) y decide cómo tratarlos si existen.

##Agrupa por área y por polaridad (Positiva, Negativa, Neutra) y calcula el promedio de palabras 
#por comentario.

from pathlib import Path
import pandas as pd


def cargar_dataset(ruta_relativa: str = "Data/dataset_opiniones.csv") -> pd.DataFrame:
    """Carga el CSV usando una ruta relativa respecto a la raíz del proyecto."""
    base_dir = Path(__file__).resolve().parent
    ruta_csv = base_dir / ruta_relativa
    return pd.read_csv(ruta_csv)


def explorar_dataset(df: pd.DataFrame) -> dict:
    """Verifica nulos, calcula conteos por área y polaridad y el promedio de palabras."""
    nulos_por_columna = df.isna().sum()
    total_nulos = int(nulos_por_columna.sum())

    conteo_area = df["area"].value_counts()
    conteo_polaridad = df["polaridad_referencia"].value_counts()
    cruce_area_polaridad = pd.crosstab(df["area"], df["polaridad_referencia"])

    palabras_por_comentario = df["comentario"].fillna("").astype(str).str.split().str.len()
    promedio_palabras = float(palabras_por_comentario.mean())
    promedio_por_area = palabras_por_comentario.groupby(df["area"]).mean()

    print("=== 1. EXPLORACIÓN INICIAL ===")
    print(f"Total de registros: {len(df)}")
    print(f"Total de valores vacíos/nulos: {total_nulos}")
    if total_nulos > 0:
        print(nulos_por_columna[nulos_por_columna > 0])

    print("\n--- Comentarios por área ---")
    print(conteo_area.to_string())

    print("\n--- Comentarios por polaridad de referencia ---")
    print(conteo_polaridad.to_string())

    print("\n--- Cruce área x polaridad ---")
    print(cruce_area_polaridad.to_string())

    print(f"\nPromedio de palabras por comentario: {promedio_palabras:.2f}")
    print("\n--- Promedio de palabras por área ---")
    print(promedio_por_area.round(2).to_string())

    return {
        "total_nulos": total_nulos,
        "conteo_area": conteo_area,
        "conteo_polaridad": conteo_polaridad,
        "cruce_area_polaridad": cruce_area_polaridad,
        "promedio_palabras": promedio_palabras,
        "promedio_por_area": promedio_por_area,
    }


if __name__ == "__main__":
    datos = cargar_dataset()
    explorar_dataset(datos)
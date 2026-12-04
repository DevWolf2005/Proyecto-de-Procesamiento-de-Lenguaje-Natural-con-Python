#En este archivo estan los scripts de sentimiento de datos que luego seran llamados en el main

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from pysentimiento import create_analyzer

MAPA_ETIQUETAS = {
    "POS": "Positiva",
    "NEU": "Neutra",
    "NEG": "Negativa",
}


def _preparar_carpeta_salida(carpeta_salida: str = "salidas") -> Path:
    """Crea una carpeta relativa para guardar los gráficos generados."""
    base_dir = Path(__file__).resolve().parent
    ruta_salida = base_dir / carpeta_salida
    ruta_salida.mkdir(parents=True, exist_ok=True)
    return ruta_salida


def analizar_sentimientos_pysentimiento(
    df: pd.DataFrame,
    columna_texto: str = "comentario",
    columna_referencia: str = "polaridad_referencia",
    columna_area: str = "area",
    carpeta_salida: str = "salidas",
) -> pd.DataFrame:
    """Ejecuta el análisis de sentimiento con pysentimiento y genera resumen y gráficos."""
    df_res = df.copy()
    analizador = create_analyzer(task="sentiment", lang="es")

    textos = df_res[columna_texto].fillna("").astype(str).tolist()
    predicciones = analizador.predict(textos)

    etiquetas_raw = [p.output for p in predicciones]
    df_res["sentimiento_raw"] = etiquetas_raw
    df_res["sentimiento_predicho"] = [
        MAPA_ETIQUETAS.get(et, et) for et in etiquetas_raw
    ]
    df_res["prob_pos"] = [round(float(p.probas.get("POS", 0.0)), 4) for p in predicciones]
    df_res["prob_neu"] = [round(float(p.probas.get("NEU", 0.0)), 4) for p in predicciones]
    df_res["prob_neg"] = [round(float(p.probas.get("NEG", 0.0)), 4) for p in predicciones]

    print("\n=== 4A. DISTRIBUCIÓN DE SENTIMIENTOS (PYSENTIMIENTO) ===")
    print(df_res["sentimiento_predicho"].value_counts().to_string())

    if columna_referencia in df_res.columns:
        coincidencia = (
            df_res[columna_referencia] == df_res["sentimiento_predicho"]
        ).mean() * 100
        print(f"\nCoincidencia con '{columna_referencia}': {coincidencia:.2f}%")
        print("\n=== 4B. MATRIZ DE COMPARACIÓN (REFERENCIA VS. PYSENTIMIENTO) ===")
        tabla_comp = pd.crosstab(
            df_res[columna_referencia],
            df_res["sentimiento_predicho"],
            margins=True,
        )
        print(tabla_comp.to_string())

    if columna_area in df_res.columns:
        print("\n=== 4C. SENTIMIENTO PREDICHO POR ÁREA ===")
        tabla_area = pd.crosstab(df_res[columna_area], df_res["sentimiento_predicho"])
        print(tabla_area.to_string())

    ruta_salida = _preparar_carpeta_salida(carpeta_salida)

    # Gráfico 1: Conteo de sentimientos predichos
    ruta_grafico_conteo = ruta_salida / "sentimientos_pysentimiento.png"
    orden_etiquetas = ["Positiva", "Neutra", "Negativa"]
    colores = {
        "Positiva": "#27ae60",
        "Neutra": "#7f8c8d",
        "Negativa": "#c0392b",
    }
    conteo = (
        df_res["sentimiento_predicho"]
        .value_counts()
        .reindex(orden_etiquetas, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.bar(
        conteo.index,
        conteo.values,
        color=[colores[et] for et in conteo.index],
    )
    ax.set_ylim(0, max(int(conteo.max()), 1) * 1.15)
    ax.set_title("Distribución de sentimientos predichos (pysentimiento)")
    ax.set_xlabel("Sentimiento")
    ax.set_ylabel("Cantidad de comentarios")
    for idx, valor in enumerate(conteo.values):
        ax.text(idx, valor + 0.3, str(valor), ha="center", va="bottom", fontweight="bold")

    plt.savefig(ruta_grafico_conteo, dpi=150)
    plt.close(fig)
    print(f"\nGráfico guardado en: {ruta_grafico_conteo}")

    # Gráfico 2: Sentimiento por área si existe la columna
    if columna_area in df_res.columns:
        ruta_grafico_area = ruta_salida / "sentimientos_por_area.png"
        tabla_area = pd.crosstab(
            df_res[columna_area],
            df_res["sentimiento_predicho"],
        ).reindex(columns=orden_etiquetas, fill_value=0)

        fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
        tabla_area.plot(
            kind="bar",
            stacked=False,
            ax=ax,
            color=[colores[c] for c in tabla_area.columns],
        )
        ax.set_title("Sentimiento predicho por área académica/administrativa")
        ax.set_xlabel("Área")
        ax.set_ylabel("Cantidad de comentarios")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Sentimiento")

        plt.savefig(ruta_grafico_area, dpi=150)
        plt.close(fig)
        print(f"Gráfico guardado en: {ruta_grafico_area}")

    return df_res


if __name__ == "__main__":
    from exploracion import cargar_dataset
    from limpieza import limpiar_dataframe

    datos = cargar_dataset("Data/dataset_opiniones.csv")
    datos_limpios = limpiar_dataframe(datos)
    analizar_sentimientos_pysentimiento(datos_limpios)


#En esta carpeta van a estar los scripts de extracción de datos que luego seran llamados en el main
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def _preparar_carpeta_salida(carpeta_salida: str = "salidas") -> Path:
    """Crea una carpeta relativa para guardar los gráficos generados."""
    base_dir = Path(__file__).resolve().parent
    ruta_salida = base_dir / carpeta_salida
    ruta_salida.mkdir(parents=True, exist_ok=True)
    return ruta_salida


def graficar_top_negativos(
    df: pd.DataFrame,
    columna_texto: str = "comentario_limpio",
    columna_polaridad: str = "polaridad_referencia",
    top_n: int = 15,
    carpeta_salida: str = "salidas",
) -> pd.Series:
    """Calcula TF-IDF (1,2) en comentarios negativos y grafica los top N términos/frases."""
    textos_neg = (
        df[df[columna_polaridad] == "Negativa"][columna_texto]
        .fillna("")
        .astype(str)
    )
    textos_neg = textos_neg[textos_neg.str.strip() != ""]

    vectorizador = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matriz_tfidf = vectorizador.fit_transform(textos_neg)
    terminos = vectorizador.get_feature_names_out()

    puntajes = pd.Series(
            np.asarray(matriz_tfidf.mean(axis=0)).ravel(),
            index=terminos,
        )
    
    top_terminos = puntajes.sort_values(ascending=False).head(top_n)

    ruta_salida = _preparar_carpeta_salida(carpeta_salida)
    ruta_grafico = ruta_salida / "top_15_terminos_negativos.png"

    fig, ax = plt.subplots(figsize=(10, 6.5), constrained_layout=True)
    top_terminos.sort_values(ascending=True).plot(kind="barh", ax=ax, color="#c0392b")
    ax.set_xlim(left=0)
    ax.set_title(f"Top {top_n} términos y bigramas en comentarios negativos (TF-IDF promedio)")
    ax.set_xlabel("Peso TF-IDF promedio")
    ax.set_ylabel("Término / Bigrama")

    plt.savefig(ruta_grafico, dpi=150)
    plt.show()
    plt.close(fig)

    print("\n=== 3A. TOP 15 TÉRMINOS EN COMENTARIOS NEGATIVOS (TF-IDF 1-2) ===")
    print(top_terminos.round(4).to_string())
    print(f"Gráfico guardado en: {ruta_grafico}")


    return top_terminos


def graficar_terminos_por_area(
    df: pd.DataFrame,
    columna_texto: str = "comentario_limpio",
    columna_area: str = "area",
    top_por_area: int = 5,
    carpeta_salida: str = "salidas",
) -> pd.DataFrame:
    """Compara los términos/bigramas TF-IDF (1,2) más relevantes por área."""
    textos_limpios = df[columna_texto].fillna("").astype(str)

    vectorizador = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        token_pattern=r"(?u)\b[a-záéíóúüñ]{2,}\b",
    )
    matriz = vectorizador.fit_transform(textos_limpios)
    terminos = vectorizador.get_feature_names_out()

    # Promedio por área sin cruzar bigramas entre distintos comentarios
    df_tfidf = pd.DataFrame(matriz.toarray(), columns=terminos, index=df.index)
    df_tfidf[columna_area] = df[columna_area].values

    medias_por_area = df_tfidf.groupby(columna_area).mean(numeric_only=True)

    filas = []
    for area, pesos in medias_por_area.iterrows():
        mejores = pesos.sort_values(ascending=False, kind="mergesort").head(top_por_area)
        for termino, peso in mejores.items():
            filas.append({
                "area": area,
                "termino": termino,
                "tfidf": round(float(peso), 4),
            })

    df_areas = pd.DataFrame(filas)

    ruta_salida = _preparar_carpeta_salida(carpeta_salida)
    ruta_grafico = ruta_salida / "terminos_por_area_tfidf.png"

    areas_unicas = list(medias_por_area.index)
    n_areas = len(areas_unicas)
    fig, axes = plt.subplots(
        nrows=n_areas,
        ncols=1,
        figsize=(10, 3.8 * n_areas),
        constrained_layout=True,
    )
    if n_areas == 1:
        axes = [axes]

    for ax, area in zip(axes, areas_unicas):
        sub = df_areas[df_areas["area"] == area].sort_values(
            "tfidf", ascending=True, kind="mergesort"
        )
        ax.barh(sub["termino"], sub["tfidf"], color="#2980b9")
        max_val = float(sub["tfidf"].max()) if not sub.empty else 0.1
        ax.set_xlim(0, max_val * 1.08)
        ax.set_title(f"Área: {area}", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Peso TF-IDF promedio")

    fig.suptitle(
        "Términos y bigramas TF-IDF (1,2) más destacados por área",
        fontsize=13,
        fontweight="bold",
    )
    plt.savefig(ruta_grafico, dpi=150)
    plt.show()
    plt.close(fig)

    print("\n=== 3B. TÉRMINOS MÁS RELEVANTES POR ÁREA (TF-IDF 1-2) ===")
    print(df_areas.to_string(index=False))
    print(f"Gráfico guardado en: {ruta_grafico}")

    return df_areas

def ejecutar_extraccion_tfidf(df: pd.DataFrame) -> dict:
    """Ejecuta ambos análisis y gráficos TF-IDF para el Paso 3."""
    top_neg = graficar_top_negativos(df)
    top_area = graficar_terminos_por_area(df)
    return {
        "top_negativos": top_neg,
        "top_por_area": top_area,
    }


if __name__ == "__main__":
    from exploracion import cargar_dataset
    from limpieza import limpiar_dataframe

    datos = cargar_dataset("Data/dataset_opiniones.csv")
    datos_limpios = limpiar_dataframe(datos)
    ejecutar_extraccion_tfidf(datos_limpios)
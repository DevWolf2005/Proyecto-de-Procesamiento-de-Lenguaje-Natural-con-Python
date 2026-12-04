#En este archivo van a estar los scripts de limpieza de datos que luego seran llamados en el main
import re
import pandas as pd
import spacy

# Palabras que en español cambian el sentido negativo/ausencia y conviene conservar
PALABRAS_CONSERVAR = {"no", "sin", "poco", "pocos", "poca", "pocas", "nada", "nunca", "tampoco"}


def obtener_nlp(nombre_modelo: str = "es_core_news_sm"):
    """Carga el modelo de spaCy en español y ajusta stopwords."""
    try:
        nlp = spacy.load(nombre_modelo)
    except OSError:
        from spacy.cli import download

        download(nombre_modelo)
        nlp = spacy.load(nombre_modelo)

    for palabra in PALABRAS_CONSERVAR:
        nlp.Defaults.stop_words.discard(palabra)
        if palabra in nlp.vocab:
            nlp.vocab[palabra].is_stop = False

    return nlp


def limpiar_y_lematizar_texto(texto: str, nlp) -> str:
    """Limpia URLs, números, signos y stopwords, y lematiza en minúsculas."""
    if not isinstance(texto, str) or not texto.strip():
        return ""

    # 1. Minúsculas y eliminar URLs
    texto = texto.lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)

    # 2. Eliminar números (incluyendo dígitos pegados a letras o símbolos)
    texto = re.sub(r"\d+", " ", texto)

    # 3. Eliminar signos de puntuación / símbolos extraños dejando letras en español y espacios
    texto = re.sub(r"[^a-záéíóúüñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    # 4. Lematizar y filtrar stopwords y puntuación
    doc = nlp(texto)
    tokens_limpios = [
        token.lemma_.strip()
        for token in doc
        if not token.is_space
        and not token.is_punct
        and token.lemma_.strip()
        and (token.lemma_.lower() not in nlp.Defaults.stop_words or token.lemma_.lower() in PALABRAS_CONSERVAR)
    ]

    return " ".join(tokens_limpios)


def limpiar_dataframe(df: pd.DataFrame, columna_texto: str = "comentario", n_muestras: int = 5) -> pd.DataFrame:
    """Agrega la columna 'comentario_limpio' y muestra una tabla comparativa."""
    df_limpio = df.copy()
    nlp = obtener_nlp()

    df_limpio["comentario_limpio"] = [
        limpiar_y_lematizar_texto(texto, nlp) for texto in df_limpio[columna_texto]
    ]

    print("\n=== 2. LIMPIEZA Y LEMATIZACIÓN (MUESTRA COMPARATIVA) ===")
    for i, fila in df_limpio[["comentario", "comentario_limpio"]].head(5).iterrows():
        print(f"\n[{i}] Original : {fila['comentario']}")
        print(f"    Limpio   : {fila['comentario_limpio']}")

    return df_limpio


if __name__ == "__main__":
    from exploracion import cargar_dataset

    datos = cargar_dataset("Data/dataset_opiniones.csv")
    limpiar_dataframe(datos)
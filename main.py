##En este archivo se llamaran y ejecutaran las funciones de los otros archivos, para que el programa funcione correctamente.

from exploracion import cargar_dataset, explorar_dataset
from limpieza import limpiar_dataframe
from extraccion import ejecutar_extraccion_tfidf
from sentimiento import analizar_sentimientos_pysentimiento

def main():
    df = cargar_dataset("Data/dataset_opiniones.csv")
    explorar_dataset(df)
    df_limpio = limpiar_dataframe(df)
    ejecutar_extraccion_tfidf(df_limpio)
    df_final = analizar_sentimientos_pysentimiento(df_limpio)
    return df_final


if __name__ == "__main__":
    main()
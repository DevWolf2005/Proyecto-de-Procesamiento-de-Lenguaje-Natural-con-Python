##En este archivo se llamaran y ejecutaran las funciones de los otros archivos, para que el programa funcione correctamente.

import sklearn
import matplotlib
import spacy


from exploracion import cargar_dataset, explorar_dataset
def main():
    df = cargar_dataset("Data/dataset_opiniones.csv")
    explorar_dataset(df)

    # Siguientes pasos a ir conectando:
    # df_limpio = limpiar_y_lematizar_df(df)
    # analizar_tfidf(df_limpio)
    # analizar_sentimientos(df_limpio)


if __name__ == "__main__":
    main()
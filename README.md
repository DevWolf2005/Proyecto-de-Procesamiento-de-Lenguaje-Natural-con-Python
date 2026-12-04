# Proyecto de Procesamiento de Lenguaje Natural con Python

**Este proyecto fue realizado por:**

- Diego Jose Lobo C.I-30.911.344
- Christian Gabriel Quintero C.I-31.241.798

**Caso de estudio**: Una universidad necesita analizar los comentarios abiertos que dejan los estudiantes en sus encuestas sobre docencia, plataforma virtual, infraestructura, biblioteca y atención administrativa. Tu objetivo es desarrollar un programa en Python que procese el suministrado archivo dataset_opiniones.csv para limpiar los textos, extraer los términos y problemáticas más importantes y analizar el sentimiento de las opiniones sin entrenar modelos predictivos complejos.

## Estructura del proyecto

- `Data/dataset_opiniones.csv`: dataset con las opiniones estudiantiles, áreas evaluadas y polaridad de referencia.
- `exploracion.py`: carga del dataset, verificación de estructura, valores nulos y distribución inicial.
- `limpieza.py`: normalización de texto, eliminación de *stopwords* y lematización en español con `spaCy` (`es_core_news_sm`).
- `extraccion.py`: vectorización TF-IDF (`ngram_range=(1, 2)`), extracción de términos/bigramas clave en comentarios negativos y por área, y generación de gráficos.
- `sentimiento.py`: clasificación de sentimiento en español (`Positiva`, `Neutra`, `Negativa`) mediante `pysentimiento`, comparación contra `polaridad_referencia` y visualización de resultados.
- `main.py`: script principal que ejecuta de forma secuencial las 4 etapas del análisis.
- `salidas/`: carpeta generada automáticamente donde se almacenan los gráficos en formato `.png`.

## Como ejecutar el programa  

### 1. Instalación de dependencias

Desde la raíz del proyecto (en entorno local o en **GitHub Codespaces**), se instalan las librerías requeridas y se descarga el modelo en español de `spaCy`:

```bash
pip install pandas numpy matplotlib scikit-learn spacy pysentimiento
python -m spacy download es_core_news_sm
```

También se puede ejecutar:

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_sm
```

### 2. Ejecución del flujo completo

Por ultimo se ejecuta el programa completo desde la terminal raiz del proyecto

```bash
python main.py
```

### 3. Notas finales sobre la ejecucion y la visualizacion de las graficas

- En la primera ejecución pysentimiento descargará automáticamente los pesos del modelo en español desde Hugging Face, por lo que tardará unos minutos adicionales solo la primera vez.

- Los gráficos generados al finalizar, se crearán y guardarán automáticamente en la carpeta salidas/ las siguientes visualizaciones:

    top_15_terminos_negativos.png

    terminos_por_area_tfidf.png

    sentimientos_pysentimiento.png

    sentimientos_por_area.png

- Al ser GitHub Codespaces un entorno sin interfaz gráfica las ventanas emergentes de Matplotlib no se despliegan en pantalla, pero todos los gráficos se generan y guardan normalmente dentro de salidas/ para su visualización directa en el editor.

# Trabajo Práctico 2: Arquitectura Inteligente

*La ciudad está llena de edificios, recorridos, estilos, decisiones y datos. En este trabajo práctico vamos a usar herramientas de Inteligencia Artificial para recorrer Buenos Aires, analizar partidas de Hex, reconocer estilos arquitectónicos y explorar textos sobre arquitectura.*

En este trabajo práctico utilizaremos las herramientas estudiadas en clase para resolver problemas relacionados con aprendizaje reforzado, aprendizaje automático, visión artificial y procesamiento de lenguaje natural.

---

## Formato de entrega

Debe entregarse un Jupyter Notebook por cada ejercicio. Se entregará mediante un _pull request_ a este repositorio con todos los ejercicios.

El notebook debe estar ejecutado y guardado con los resultados visibles. Debe estar dentro de una carpeta con su apellido, por ejemplo `GARCÍA`, dentro de la carpeta `entregas`.

Los nombres de los notebooks deben ser:

- `TP2-RL.ipynb`
- `TP2-ML.ipynb`
- `TP2-CV.ipynb`
- `TP2-NLP.ipynb`

según corresponda.

---

## Librerías externas

Está permitido el uso de:

- Numpy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Xgboost
- TQDM
- Pytorch
- Pytorch-lightning
- Transformers
- Tensorflow
- Keras
- Gensim

Si desea utilizar alguna otra librería, consulte con los docentes.

---

## Checkpoint

Se debe entregar al menos **dos ejercicios funcionando**, aunque no estén terminados, para demostrar avance antes del:

**domingo 31 de mayo a las 23:59 hs**

Este _pull request_ debe tener como título:

`Checkpoint APELLIDO`

Si no se cumple con este requisito, se restará entre 0 y 1 punto de la nota final.

---

## Entrega final

La fecha de entrega final es el:

**domingo 21 de junio a las 23:59 hs**

---

# Parte 1 Aprendizaje Reforzado: Open House Buenos Aires

Durante el evento **Open House Buenos Aires**, el Gobierno de la Ciudad implementó una tarifa diferencial de transporte para visitar distintos edificios de interés arquitectónico.

Nuestro recorrido comienza en **El Rulero**, desde donde queremos visitar otros edificios emblemáticos de la ciudad. Además, existe una promoción especial: si logramos sacar 5 fotos en cada uno de los tres edificios principales del recorrido, podemos ir a la Legislatura y reclamar un premio.

El objetivo de este ejercicio es modelar el problema como un **Proceso de Decisión de Markov** y encontrar una política óptima mediante **Value Iteration**.


![Grafo de edificios conectados por tarifa especial](grafo.jpeg)

Grafo de edificios conectados por la tarifa especial. Ojo que algunas conexiones no están disponibles para todos los edificios.


---

## Edificios

Los nodos del grafo representan los siguientes puntos de interés:

- **Nodo 0:** El Rulero.
- **Nodo 1:** Biblioteca Nacional.
- **Nodo 2:** Banco Hipotecario.
- **Nodo 3:** Legislatura de la Ciudad de Buenos Aires.

---

## Promoción

La tarifa especial permite viajar entre edificios conectados por el grafo. Cada viaje cuesta **$500**.

Para acceder al premio del evento, se deben sacar:

- 5 fotos en El Rulero.
- 5 fotos en la Biblioteca Nacional.
- 5 fotos en el Banco Hipotecario.

Una vez reunidas las fotos necesarias, el premio se retira en la **Legislatura de la Ciudad de Buenos Aires**. Al llegar a la Legislatura con las 5 fotos de cada edificio, se recibe un premio de **$5000**.

Si se llega a la Legislatura sin haber completado las fotos requeridas, no se recibe el premio.

---

## Factor de descuento

Como todo ocurre la misma noche, use como factor de descuento:

```python
gamma = 1
````

---

## Instrucciones

1. Modele el problema como un **MDP**.
2. Defina explícitamente:

   * El espacio de estados.
   * El conjunto de acciones.
   * La función de transición.
   * La función de recompensa.
3. Implemente un ambiente que simule el problema.
4. Encuentre la política óptima usando **Value Iteration**. Para esto, lea el capítulo 4.4 del libro de Sutton y Barto e implemente el algoritmo.
5. Use una tolerancia:

```python
tol = 1
```

6. Grafique o imprima una tabla que muestre el valor óptimo para todos los estados dado que estamos en la Biblioteca Nacional con 5 fotos de la biblioteca.
7. Grafique o imprima una tabla que muestre la política óptima de todos los estados dado que estamos en el rulero con 5 fotos del rulero.
8. Responda brevemente:

   * ¿Cuál es la estrategia óptima si empezamos en El Rulero?

---

# Parte 2 Aprendizaje Automático: Predicción de winrate en Hex 3x3

En este ejercicio trabajaremos con una versión reducida de **Hex 3x3**.

La cátedra proporcionará dos datasets:

- Un dataset de desarrollo.
- Un dataset de test.

Cada ejemplo del dataset corresponde a un tablero de Hex 3x3 parcialmente jugado. El tablero está representado en ASCII usando los siguientes símbolos:

- `X`: celda ocupada por el jugador X.
- `O`: celda ocupada por el jugador O.
- `_`: celda vacía.

Además, cada tablero tiene asociado un número llamado `winrate`, obtenido mediante 1000 rollouts aleatorios desde esa posición. El `winrate` indica qué proporción de esas partidas fue ganada por uno de los jugadores.

El objetivo es entrenar modelos de Machine Learning capaces de predecir el `winrate` de un tablero.

Una parte importante de este ejercicio es respetar la separación entre **selección de modelo** y **evaluación final**. El dataset de test debe usarse una sola vez, al final, para evaluar el modelo elegido.

---

## Archivos de datos

Los archivos provistos tendrán la siguiente estructura:

- `hex_development.csv`
- `hex_test.csv`

Cada fila contiene:

- Una representación del tablero.
- Un valor numérico `winrate`.

La representación del tablero usará el siguiente orden de posiciones:

```text
00  01  02 
  03  04  05
    06  07  08
```

---

## Instrucciones

### 1. Análisis exploratorio de datos

1. Importe el dataset de desarrollo y el dataset de test.
2. Muestre algunos tableros de ejemplo.
3. Calcule y muestre, usando el dataset de desarrollo:

   * Cantidad total de tableros.
   * Distribución de valores de `winrate`.
   * Cantidad de fichas por tablero.
   * Cantidad de tableros con 0, 1, 2, ..., 9 fichas.

El dataset de test no debe usarse para tomar decisiones de modelado.

---

### 2. Representación base del tablero

Construya una representación numérica del tablero usando el estado ternario de cada celda.

Por ejemplo, cada celda puede codificarse como:

```python
X -> 1
O -> -1
_ -> 0
```
El tablero 3x3 debe transformarse en un vector de 9 características.

---

### 3. Tres representaciones del problema

Deberá comparar tres formas de representar los datos.

#### Modelo 1: Tablero

Use solamente las 9 características que representan el estado de las celdas del tablero.

---

#### Modelo 2: Tablero + cantidad de fichas

Agregue, además del tablero, una nueva variable:

```python
cantidad_de_fichas
```

Esta variable indica cuántas celdas del tablero están ocupadas por `X` o por `O`.

---

#### Modelo 3: Tablero + feature inventada

Agregue al tablero una feature diseñada por usted.

Debe explicar brevemente qué representa la feature elegida y por qué podría ayudar a predecir el `winrate`.

---

### 4. Selección de modelo usando cross-validation

Elija un algoritmo de regresión supervisada para predecir el `winrate`.

Puede utilizar, por ejemplo:

* Árbol de Decisión.
* Random Forest.
* XGBoost.
* KNN.
* Regresión lineal o Ridge.
* Otro modelo visto en clase.

Usando únicamente el dataset de desarrollo, compare las tres representaciones anteriores mediante **cross-validation**.

Para cada representación, debe entrenar y evaluar el modelo usando la misma estrategia de validación cruzada. Por ejemplo:

```python
KFold(n_splits=5, shuffle=True, random_state=42)
```

Debe informar métricas pertinentes para regresión, por ejemplo:

* MAE.
* MSE.
* RMSE.
* R².

Presente una tabla como la siguiente, reportando media y desvío estándar de las métricas obtenidas en cross-validation:

| Representación               | MAE CV | RMSE CV | R² CV |
| ---------------------------- | -----: | ------: | ----: |
| Tablero                      |        |         |       |
| Tablero + cantidad de fichas |        |         |       |
| Tablero + feature inventada  |        |         |       |

Puede agregar más columnas si lo considera necesario.

---

### 5. Elección del modelo final

A partir de los resultados de cross-validation, elija **una sola representación** y **un solo modelo final**.


---

### 6. Evaluación final en train y test

Una vez elegido el modelo final:

1. Entrene el modelo elegido usando todo el dataset de desarrollo.
2. Evalúe el modelo sobre el dataset de desarrollo.
3. Evalúe el modelo sobre el dataset de test.

Informe las métricas finales en una tabla:

| Dataset             | MAE | RMSE | R² |
| ------------------- | --: | ---: | -: |
| Train / development |     |      |    |
| Test                |     |      |    |

---

### 7. Gráfico de valor real vs valor predicho

Para el modelo final elegido, haga un gráfico de `true vs predicted` tanto para desarrollo como para test.

Debe realizar dos gráficos separados:

* Eje x: `winrate` real.
* Eje y: `winrate` predicho por el modelo.

Incluya una recta de referencia `y = x`, que representa la predicción perfecta.

---

### 8. Visualización por cantidad de fichas

Para el modelo final elegido, construya un gráfico de barras apiladas sobre el conjunto de test.

El gráfico debe permitir visualizar, para tableros con 0, 1, 2, ..., 9 fichas, cómo se distribuyen las predicciones del modelo en tres categorías:

* El winrate beneficia claramente al jugador X.
* El winrate está parejo.
* El winrate beneficia claramente al jugador O.

Debe definir explícitamente qué umbrales usa para separar estas tres categorías.

Por ejemplo:

```python
winrate < 0.3          -> beneficia a O
0.3 <= winrate <= 0.7  -> parejo
winrate > 0.7          -> beneficia a X
```

Haga un gráfico de barras apiladas donde:

* El eje x sea la cantidad de fichas en el tablero.
* El eje y sea la cantidad de tableros.
* Los colores indiquen las tres categorías anteriores.

---

# Parte 3 Visión Artificial: Art Nouveau vs Art Déco

Buenos Aires tiene una gran riqueza arquitectónica. En sus calles conviven edificios de distintos estilos, épocas y movimientos. En este ejercicio entrenaremos un modelo de visión artificial para clasificar fragmentos de imágenes de edificios en dos estilos arquitectónicos:

* **Art Nouveau**
* **Art Déco**

El objetivo es entrenar una red neuronal convolucional que, a partir de pequeños parches de imágenes, pueda identificar a cuál de estos dos estilos pertenece un fragmento arquitectónico.

---

## Archivos de datos

La cátedra proporcionará el dataset ya fragmentado en parches, disponible en:

* `data/patches/Art Deco/`
* `data/patches/Art Nouveau/`

La carpeta con imágenes fuente (`data/architecure/`) no se distribuirá a estudiantes.

El dataset tendrá dos clases:

* `Art Nouveau`
* `Art Deco`

Cada imagen corresponderá a un fragmento de un edificio.

---

## Instrucciones

### 1. Carga del dataset

1. Importe el dataset de imágenes provisto por la cátedra.
2. Separe los datos en conjuntos de entrenamiento y validación, usando una proporción 80%/20%.
3. Muestre algunos parches de ejemplo de cada clase.

---

### 2. Modelo

Entrene un modelo de clasificación binaria. Puede utilizar la arquitectura sugerida o una similar:

```python
Conv2D 16 3x3 ReLU
MaxPool2D 2x2
Conv2D 32 3x3 ReLU
MaxPool2D 2x2
Conv2D 64 3x3 ReLU
MaxPool2D 2x2
Dropout 0.5
Flatten
Linear 64 ReLU
Dropout 0.5
Linear 1 Sigmoid
```

También puede utilizar una arquitectura alternativa, siempre que sea razonable para el problema y esté justificada.

---

### 3. Entrenamiento

Durante el entrenamiento debe registrar:

* Loss de entrenamiento.
* Loss de validación.
* Accuracy de entrenamiento.
* Accuracy de validación.

Grafique las curvas de loss y accuracy mostrando el valor para train y validación.

Se espera que se llegue a un accuracy de validación superior al 70%. Si no se alcanza ese valor, revise su modelo, sus hiperparámetros o su proceso de entrenamiento.

---

### 4. Ejemplos correctamente e incorrectamente clasificados

Usando solamente imágenes del conjunto de validación, muestre:

* 5 parches correctamente clasificados como Art Nouveau.
* 5 parches correctamente clasificados como Art Déco.
* 5 parches de Art Nouveau clasificados incorrectamente.
* 5 parches de Art Déco clasificados incorrectamente.

En cada imagen indique:

* Clase verdadera.
* Clase predicha.
* Probabilidad asignada por el modelo.

---

### 5. Parches más representativos según el modelo

Muestre:

* Los 5 parches más Art Nouveau según el modelo.
* Los 5 parches más Art Déco según el modelo.

Es decir, los parches del conjunto de validación para los cuales el modelo asigna mayor confianza a cada clase.

Explique de manera específica qué característica de cada uno de los parches cree que hacen que el modelo lo clasifique de esa manera.

---

### 6. Test con edificios nuevos

Construya un conjunto de test a partir de imágenes de edificios que no pertenecen al conjunto de entrenamiento.

Consiga imágenes de los siguientes edificios:

* Casa de los Lirios.
* Hotel Chile.
* Edificio del Yacht Club Argentino.
* Edificio Kavanagh.
* Torre del Club Huracán.
* Dos obras de Francisco Salamone que no estén en el dataset de entrenamiento.
* Una fotografía adicional a elección.

Para cada imagen:

1. Divida la imagen en parches del mismo tamaño que los usados durante el entrenamiento. Puede usar el script provisto por la cátedra para esto.
2. Corra el modelo sobre cada parche.
3. Muestre la predicción del modelo sobre cada parche.
4. Informe qué proporción de parches fue clasificada como Art Nouveau y qué proporción como Art Déco.
5. Muestre una visualización clara de los resultados.

---

# Parte 4 Procesamiento de Lenguaje Natural: Arquitectura de las palabras

Una plataforma de alquileres recibió reseñas de clientes sobre los departamentos que visitaron o alquilaron. Algunas son muy buenas, otras no tanto. El objetivo de este ejercicio es clasificar automáticamente si una reseña es positiva o negativa usando herramientas de procesamiento de lenguaje natural (NLP).

Para esto, vamos a comparar dos enfoques distintos:

* Un modelo preentrenado BERT para análisis de sentimiento.
* Un modelo basado en embeddings clásicos (Word2Vec) y centroides.

---

## Archivos de datos

Los archivos provistos para esta parte son:

* `data/reseñas/reseñas_train.csv`
* `data/reseñas/reseñas_test.csv`

Ambos archivos tienen las siguientes columnas:

* `comentario`: el texto de la reseña.
* `etiqueta`: `"positiva"` o `"negativa"`.

---

## 1. Clasificación con BERT

Usaremos un modelo preentrenado para análisis de sentimientos multilingüe. Recomendamos:

```python
nlptown/bert-base-multilingual-uncased-sentiment
```

Este modelo devuelve una puntuación de 1 a 5 estrellas. Recomendamos tomar 4 y 5 estrellas como positivo, y 1, 2 y 3 estrellas como negativo.

Código base sugerido:

```python
from transformers import pipeline

clasificador = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# Ejemplo:
print(clasificador("el living del departamento era luminoso y cómodo")[0])
```

El `[0]` es para acceder al diccionario. Nos interesa la clave `"label"`.

Notar que en este enfoque **no usamos el conjunto de entrenamiento**, ya que el modelo ya está entrenado.

1. Aplique el modelo sobre los textos de `data/reseñas/reseñas_test.csv`.
2. Calcule el accuracy. Puede usar:

```python
from sklearn.metrics import accuracy_score
```

---

## 2. Clasificación con Word2Vec + Centroides

Este segundo enfoque usa vectores de palabras preentrenados (Word2Vec) y un clasificador muy simple: se calcula el centroide de cada clase, es decir el promedio de vectores positivos y negativos, y se asigna a cada reseña la clase cuyo centroide esté más cerca.

### Pasos sugeridos

Cargue el modelo preentrenado:

```python
import gensim.downloader as api

modelo_w2v = api.load("word2vec-google-news-300")
```

Convierta cada texto en un vector, con algo como:

```python
tokens = [w for w in texto.lower().split() if w in modelo_w2v]
vector = np.mean([modelo_w2v[w] for w in tokens], axis=0)
```

Calcule los centroides del conjunto de entrenamiento.

Para clasificar un nuevo texto, calcule la similitud coseno con ambos centroides. Para eso va a necesitar calcular:

```python
from sklearn.metrics.pairwise import cosine_similarity

v = texto_a_vector(texto, modelo_w2v).reshape(1, -1)
sim_pos = cosine_similarity(v, centroide_positiva.reshape(1, -1))[0][0]
sim_neg = cosine_similarity(v, centroide_negativa.reshape(1, -1))[0][0]
```

Haga la predicción sobre las reseñas del test y calcule el accuracy.

---

## 3. Comparación final

Muestre en pantalla ambos valores de accuracy y responda brevemente:

1. ¿Cuál modelo funcionó mejor?
2. ¿Por qué cree que pasa eso?
3. ¿Qué ventajas tiene un modelo como BERT frente a Word2Vec en esta tarea?

---

## Librerías útiles

* `torch`
* `transformers`: para usar modelos preentrenados como BERT.
* `gensim`: para cargar Word2Vec (`word2vec-google-news-300`).
* `pandas`: para cargar y manejar los datasets.
* `numpy` y `scikit-learn`: para vectores y métricas (`cosine_similarity`, `accuracy_score`).

**Importante:** asegúrese de instalar `numpy<2.0` para evitar errores de compatibilidad con `gensim`.

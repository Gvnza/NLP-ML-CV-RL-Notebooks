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


![Grafo de edificios conectados por tarifa especial](grafo.png)

Grafo de edificios conectados por la tarifa especial, las flechas rojas indican que el colectivo es rojo. Ojo que algunas conexiones no están disponibles para todos los edificios.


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

1. Grafique o imprima una tabla que muestre el valor óptimo de todos los estados.
2. Grafique o imprima una tabla que muestre la política óptima de todos los estados.
3. Responda brevemente:

   * ¿Cuál es la estrategia óptima si empezamos en El Rulero?

---

# Parte 2 Aprendizaje Automático: Predicción de winrate en Hex 3x3

En este ejercicio trabajaremos con una versión reducida de **Hex 3x3**.

La cátedra proporcionará dos datasets:

* Un dataset de desarrollo.
* Un dataset de test.

Cada ejemplo del dataset corresponde a un tablero de Hex 3x3 parcialmente jugado. El tablero está representado en ASCII usando los siguientes símbolos:

* `X`: celda ocupada por el jugador X.
* `O`: celda ocupada por el jugador O.
* `_`: celda vacía.

Además, cada tablero tiene asociado un número llamado `winrate`, obtenido mediante 1000 rollouts aleatorios desde esa posición. El `winrate` indica qué proporción de esas partidas fue ganada por uno de los jugadores.

El objetivo es entrenar modelos de Machine Learning capaces de predecir el `winrate` de un tablero.

---

## Archivos de datos

Los archivos provistos tendrán la siguiente estructura:

* `data/hex_development.csv`
* `data/hex_test.csv`

Estos son los únicos archivos necesarios para esta parte.

Cada fila contiene:

* Una representación del tablero.
* Un valor numérico `winrate`.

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
3. Calcule y muestre:

   * Cantidad total de tableros.
   * Distribución de valores de `winrate`.
   * Cantidad de fichas por tablero.
   * Cantidad de tableros con 0, 1, 2, ..., 9 fichas.

---

### 2. Modelo base

Entrene un modelo de regresión supervisada para predecir el `winrate`.

Puede utilizar, por ejemplo:

* Árbol de Decisión.
* Random Forest.
* XGBoost.
* KNN.
* Regresión lineal o Ridge.
* Otro modelo visto en clase.

Debe seguir buenas prácticas de entrenamiento y evaluación:

1. Separar correctamente features y target.
2. Entrenar usando el dataset de desarrollo.
3. Si se realiza búsqueda de hiperparámetros, hacerla usando validación cruzada sobre el dataset de desarrollo.
4. Evaluar finalmente sobre el dataset de test.

Informe métricas pertinentes para regresión, por ejemplo:

* MAE.
* MSE.
* RMSE.
* R².

---

### 3. Agregado de feature: cantidad de fichas

Construya un segundo conjunto de features agregando, además del tablero, una nueva variable:

```python
cantidad_de_fichas
```

Esta variable indica cuántas celdas del tablero están ocupadas por `X` o por `O`.

Entrene nuevamente el modelo y evalúe su desempeño.

---

### 4. Agregado de feature inventada

Construya una tercera representación agregando una feature diseñada por usted.

Debe explicar brevemente qué representa la feature elegida y por qué podría ayudar a predecir el `winrate`.

Entrene nuevamente el modelo y evalúe su desempeño.

---

### 5. Comparación de modelos

Compare los tres modelos:

1. Modelo usando solamente el tablero.
2. Modelo usando tablero + cantidad de fichas.
3. Modelo usando tablero + feature inventada.

Debe informar las métricas en train y test para los tres casos.

Presente una tabla como la siguiente:

| Modelo                       | MAE train | MAE test | RMSE train | RMSE test | R² train | R² test |
| ---------------------------- | --------: | -------: | ---------: | --------: | -------: | ------: |
| Tablero                      |           |          |            |           |          |         |
| Tablero + cantidad de fichas |           |          |            |           |          |         |
| Tablero + feature inventada  |           |          |            |           |          |         |

---

### 6. Visualización por cantidad de fichas

Para cada uno de los tres modelos, construya un gráfico de barras apiladas sobre el conjunto de test.

El gráfico debe permitir visualizar, para tableros con 0, 1, 2, ..., 16 fichas, cómo se distribuyen las predicciones del modelo en tres categorías:

* El winrate beneficia claramente al jugador X.
* El winrate está parejo.
* El winrate beneficia claramente al jugador O.

Debe definir explícitamente qué umbrales usa para separar estas tres categorías.

Por ejemplo:

```python
winrate < 0.3         -> beneficia a O
0.3 <= winrate <= 0.7 -> parejo
winrate > 0.7         -> beneficia a X
```

Para cada modelo, haga un gráfico de barras apiladas donde:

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
TODO
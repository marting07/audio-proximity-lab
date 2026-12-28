# HNSW, IVF-PQ y segmentos binarios frente a SIMD

**Para SES elegiría el recorrido exhaustivo SIMD. Para SFS con el índice
preparado probaría HNSW con 64 candidatas por partición si prima la velocidad.** En el ensayo
de un millón de entradas, HNSW mantuvo el primer resultado de las 32
consultas SFS y alcanzó unas 57 veces el rendimiento de la búsqueda exhaustiva.
Para conservar los cinco vecinos, subir a 512 candidatas recuperó 159 de
las 160 posiciones como conjunto. IVF-PQ con 512 recuperó 158 y su
construcción tomó menos tiempo.

La población se amplió a partir de **999 grabaciones reales**. Los resultados
a 100 000 y un millón corresponden a huellas de longitud completa con
distractores sintéticos, 32 consultas reales y particiones de 5 000 pistas.
Los datos del [control con las 999 grabaciones originales](#control-con-las-999-grabaciones-originales)
muestran que HNSW pierde precisión con ruido al evaluar más consultas.
Con SFS y 102 candidatas, acertó 609 de 999 frente a 703 del exhaustivo.

## Un millón de entradas

![Comparación de velocidad, precisión y memoria para SES](ann-ses.svg)

- El recorrido lineal SES identificó 30 de 32 recortes. Su ventaja se
  concentra en las consultas con ruido, con 14 aciertos de 16. La búsqueda
  por segmentos con 512 candidatas fue la opción aproximada con más
  aciertos, 28 en total, y recuperó 82 de los 160 vecinos.
- IVF-PQ con 64 candidatas fue la opción más rápida para SES. Rust llegó
  a 220,10 consultas/s, pero solo acertó 10 de 32. HNSW con 512 candidatas
  acertó 20 de 32. Estos resultados incluyen el efecto de resumir ventanas
  binarias en frecuencias de cambio y de seleccionar pocos instantes.
- Si hay que reconstruir los índices para cada lote, el recorrido exhaustivo
  SES también obtuvo el mejor rendimiento de cada motor. Con esa política,
  Rust procesó 2,20 consultas/s, frente a 1,75 con IVF-PQ de 64 candidatas.

![Comparación de velocidad, precisión y memoria para SFS](ann-sfs.svg)

- En SFS, IVF-PQ con 64 candidatas alcanzó 42,23 consultas/s en C++ y
  44,07 en Rust. Recuperó 137 de 160 vecinos y acertó 22 de 32 consultas.
  Con 512 candidatas recuperó 21 vecinos más y los mismos 24 aciertos que
  la búsqueda exhaustiva. Su pico aumentó unos 19 MiB en C++ y 31 MiB en
  Rust frente al recorrido lineal.
- La selección por segmentos SFS con 512 candidatas recuperó 133 vecinos
  y consiguió 24 aciertos. Coincidió con la primera posición de referencia
  en 31 casos. La igualdad en el número de aciertos puede ocultar cambios
  de orden en las pistas devueltas.
- HNSW con 64 candidatas obtuvo 38,04 consultas/s en C++ y 39,13 en
  Rust. Conservó 148 de 160 vecinos. Al pasar de 100 000 a un millón
  de entradas, la construcción en Rust pasó de 1,91 a 18,94 s y el
  rendimiento de 380,63 a 39,13 consultas/s. El pico residente pasó de
  566,5 a 577,6 MiB porque solo mantuvimos una partición a la vez.
- El tiempo de construcción cambia la decisión si solo hay un lote.
  Para SFS en Rust, IVF-PQ con 512 candidatas pasó de 6,39 consultas/s
  con los índices listos a 2,69 al incluir la construcción. HNSW con
  64 pasó de 39,13 a 1,62, frente a 0,66 del recorrido lineal incluida
  su construcción. No se midió almacenamiento persistente.

## Comprobaciones y alcance

En el ensayo ampliado, los motores coincidieron en las 4 480 posiciones
comparadas, con los mismos inicios y distancias dentro de la tolerancia.
Se verificó cada pista devuelta recalculando su distancia desde las tramas
originales. La coincidencia con el exhaustivo y la identificación de la
grabación correcta son métricas distintas. En SFS, por ejemplo, el propio
exhaustivo se equivoca en ocho de las 16 consultas con ruido.

La medición por particiones limita la RAM, pero hay que consultar todos
los bloques. El número de bloques se multiplica por diez al pasar de
100 000 a un millón. Este resultado no mide cómo crecería la búsqueda
en un único grafo global. La muestra de 32 consultas sirve para estudiar
el costo y comparar resultados consulta por consulta. Conviene interpretar
las pequeñas diferencias de precisión con el control de audio real.

## Población y protocolo

Se usaron los catálogos locales SES y SFS de **999 grabaciones reales** del
ensayo de Shazam app. Agregamos 99 001 y 999 001 distractores sintéticos
siguiendo el [protocolo de ampliación](escalabilidad.md). Se conserva la
serie temporal completa de cada grupo de seis bandas Bark, con cuatro
donantes distintos por distractor. Esto altera las dependencias entre
grupos. Los resultados caracterizan esta carga y no permiten estimar por
sí solos la precisión en un millón de canciones independientes.

- El prefijo de 100 000 entradas es idéntico en ambas escalas. Usamos la
  semilla 42 y los mismos 16 recortes reales de cinco segundos del estudio
  anterior, limpios y con ruido blanco a 15 dB. Las pistas de consulta
  quedaron excluidas de los donantes. Cada entrada conserva 136 ventanas.
- Se midieron 13,6 y 136 millones de ventanas por huella. La referencia
  `linear` evalúa todas las ventanas. Los índices aproximados verifican
  todas las ventanas de las pistas elegidas. Todos devuelven cinco pistas
  distintas y el mejor inicio de cada una según Hamming normalizada en SES
  o distancia euclídea en SFS.
- El equipo ARM64 tiene 16 GiB. El ensayo procesó 20 y 200 particiones
  sucesivas de 5 000 entradas. Se construyó cada índice en memoria, se
  consultó y se liberó antes de continuar. Para cada consulta se fusionaron
  los cinco mejores resultados de cada partición, ordenando por distancia,
  pista e inicio. No hay un grafo único de un millón de pistas.
- Los presupuestos de 64 y 512 son **por partición**. Equivalen al 1,28 %
  y al 10,24 % de las ventanas en la etapa de verificación. En un millón
  de entradas se verifican 12 800 o 102 400 pistas por consulta. Se reutilizó
  el mismo índice para ambos presupuestos y se alternó el orden entre
  particiones. Las pistas reales ocupan el primer bloque, una limitación
  relevante en métodos con empates o con entrenamiento local.
- Se usaron ocho hilos por índice, un proceso nuevo por motor, método y
  huella, y un hilo para BLAS y OpenMP. Se calentó la primera partición con
  ocho consultas. Cada configuración midió un lote de 32 consultas,
  repartidas entre hilos. Ambos tamaños son puntos de control de la misma
  pasada. La carga del sistema, la caché y el orden de ejecución pueden
  alterar diferencias pequeñas. Esta medición sustituye las comparaciones
  directas con los tiempos anteriores, tomados con particiones de 250 pistas.

## Qué hace cada motor

La preparación de descriptores en NumPy es común. C++ y Rust implementan
por separado las estructuras, la construcción, la selección de candidatas y
la verificación SIMD. Rust conserva el préstamo de la matriz de NumPy. Las
claves nuevas son independientes de `hnsw`, que sigue disponible con FAISS.

### HNSW e IVF-PQ

Por pista se eligieron siete ventanas equiespaciadas, incluyendo el primer y
el último inicio. Se generaron 35 000 descriptores por partición. Cada
descriptor tiene 24 bytes. En SES guarda la frecuencia de cambio de los
bits entre tramas adyacentes en cada banda. En SFS guarda la media temporal
de la planitud por banda. Se redondea cada valor multiplicado por 255.
La consulta usa el mismo resumen. Esta reducción pierde información
temporal y puede descartar pistas antes de la verificación.

- **HNSW nativo** divide los descriptores en cuatro grafos de construcción
  paralela. Cada grafo usa alturas geométricas deterministas, descenso voraz
  y búsqueda con una cola de mejores vecinos. Inserta hasta ocho vecinos
  por capa con `efConstruction=24` y poda los enlaces recíprocos hasta ocho
  por nodo, o 16 en el nivel base. En ese nivel se consultan también los
  vecinos consecutivos para mantener la conectividad. Busca en los cuatro
  grafos con `efSearch=max(96, presupuesto)`. Conserva la mejor distancia
  cuadrada por pista. Si los grafos aportan menos pistas distintas que
  las solicitadas, se completa el presupuesto por identificador entre las
  pistas sin puntuar.
- **IVF-PQ** entrena 32 centroides gruesos y seis libros de 16 centroides
  sobre los residuos de cuatro componentes. Usa hasta 1 024 ejemplos
  equiespaciados por partición y cinco iteraciones de k-means con medias
  enteras. Cada descriptor se guarda en una lista invertida con seis
  índices de un byte. La consulta usa tablas de distancias asimétricas
  sobre los residuos de las cuatro celdas más próximas y amplía el sondeo
  si faltan pistas.

### Segmentos binarios

La clave `segments` indexa todas las ventanas con 24 segmentos de ocho
bits cada uno. Muestrea 24 posiciones temporales y rota entre tres grupos
de ocho bandas. SES usa directamente los bits. SFS compara cada valor con
la mediana de su banda estimada en una muestra regular de las tramas de
la partición. Para cada posición y valor de byte se guarda una lista de
identificadores de ventana. Se suma un voto por coincidencia exacta y
cada pista conserva el máximo entre sus ventanas. Los empates favorecen
el identificador menor. La verificación final vuelve a buscar el mejor
inicio sin depender del instante sugerido por los votos.

## Cómo leer las tablas

- **Consultas/s** divide 32 entre la suma de tiempos de búsqueda y fusión.
  Incluye la codificación de las consultas, la selección y la verificación.
  Mide rendimiento por lotes. La latencia individual puede ser distinta.
- **vs. lineal** divide ese rendimiento entre el del recorrido exhaustivo
  del mismo motor, tamaño y huella. **Con construcción** añade el tiempo
  de preparar los índices una vez para ese lote. No incluye sintetizar
  distractores, leer WAV ni extraer huellas.
- **Pico** es el máximo residente del proceso en MiB hasta cada tamaño.
  Incluye Python, NumPy, la matriz base, temporales e hilos. Cada par de
  presupuestos comparte índice, construcción y pico. El valor no representa
  la suma de todas las particiones ni mide exclusivamente la estructura.
- **Distancias** solo cuenta verificaciones con la métrica original,
  expresadas como porcentaje del recorrido exhaustivo. **Recall@5** es
  la fracción de las 160 posiciones de referencia recuperadas como conjunto.
  **Aciertos** cuenta las consultas que identifican correctamente la pista
  de origen en primer lugar sobre 16 por condición.

## SES

999 pistas originales y el resto sintéticas. Lote de 32 consultas, particiones de 5000 pistas, 8 hilos, ruta neon.

### SES · 100 000 entradas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 177.17 | 1.00× | 1.728 | 16.76 | 557.5 | 100.00 | 100.00 | 16 / 14 |
| linear | Rust | 139.14 | 1.00× | 1.272 | 21.30 | 554.9 | 100.00 | 100.00 | 16 / 14 |
| segments-64 | C++ | 288.31 | 1.63× | 3.204 | 9.65 | 751.2 | 1.28 | 35.00 | 12 / 7 |
| segments-64 | Rust | 360.41 | 2.59× | 2.130 | 14.42 | 757.9 | 1.28 | 35.00 | 12 / 7 |
| segments-512 | C++ | 228.06 | 1.29× | 3.204 | 9.57 | 751.2 | 10.24 | 65.00 | 16 / 12 |
| segments-512 | Rust | 269.86 | 1.94× | 2.130 | 14.23 | 757.9 | 10.24 | 65.00 | 16 / 12 |
| ivfpq-64 | C++ | 1849.98 | 10.44× | 2.538 | 12.52 | 572.2 | 1.28 | 13.12 | 5 / 5 |
| ivfpq-64 | Rust | 2063.64 | 14.83× | 1.837 | 17.28 | 565.5 | 1.28 | 13.12 | 5 / 5 |
| ivfpq-512 | C++ | 611.13 | 3.45× | 2.538 | 12.35 | 572.2 | 10.24 | 29.38 | 11 / 8 |
| ivfpq-512 | Rust | 618.86 | 4.45× | 1.837 | 16.95 | 565.5 | 10.24 | 29.38 | 11 / 8 |
| hnsw-native-64 | C++ | 1180.90 | 6.67× | 4.042 | 7.86 | 577.0 | 1.28 | 12.50 | 7 / 4 |
| hnsw-native-64 | Rust | 1264.26 | 9.09× | 3.309 | 9.60 | 579.6 | 1.28 | 12.50 | 7 / 4 |
| hnsw-native-512 | C++ | 305.14 | 1.72× | 4.042 | 7.72 | 577.0 | 10.24 | 30.63 | 13 / 7 |
| hnsw-native-512 | Rust | 338.18 | 2.43× | 3.309 | 9.40 | 579.6 | 10.24 | 30.63 | 13 / 7 |

### SES · 1 000 000 entradas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 20.20 | 1.00× | 17.152 | 1.71 | 571.4 | 100.00 | 100.00 | 16 / 14 |
| linear | Rust | 15.35 | 1.00× | 12.458 | 2.20 | 568.9 | 100.00 | 100.00 | 16 / 14 |
| segments-64 | C++ | 29.35 | 1.45× | 30.710 | 1.01 | 767.7 | 1.28 | 30.63 | 12 / 7 |
| segments-64 | Rust | 35.68 | 2.32× | 20.395 | 1.50 | 778.1 | 1.28 | 30.63 | 12 / 7 |
| segments-512 | C++ | 23.39 | 1.16× | 30.710 | 1.00 | 767.7 | 10.24 | 51.25 | 16 / 12 |
| segments-512 | Rust | 26.99 | 1.76× | 20.395 | 1.48 | 778.1 | 10.24 | 51.25 | 16 / 12 |
| ivfpq-64 | C++ | 210.35 | 10.41× | 24.827 | 1.28 | 586.1 | 1.28 | 13.75 | 5 / 5 |
| ivfpq-64 | Rust | 220.10 | 14.34× | 18.121 | 1.75 | 585.7 | 1.28 | 13.75 | 5 / 5 |
| ivfpq-512 | C++ | 67.48 | 3.34× | 24.827 | 1.26 | 586.1 | 10.24 | 31.87 | 11 / 8 |
| ivfpq-512 | Rust | 66.21 | 4.31× | 18.121 | 1.72 | 585.7 | 10.24 | 31.87 | 11 / 8 |
| hnsw-native-64 | C++ | 126.27 | 6.25× | 39.837 | 0.80 | 591.7 | 1.28 | 10.62 | 7 / 4 |
| hnsw-native-64 | Rust | 130.41 | 8.50× | 32.541 | 0.98 | 594.0 | 1.28 | 10.62 | 7 / 4 |
| hnsw-native-512 | C++ | 33.26 | 1.65× | 39.837 | 0.78 | 591.7 | 10.24 | 32.50 | 13 / 7 |
| hnsw-native-512 | Rust | 34.45 | 2.24× | 32.541 | 0.96 | 594.0 | 10.24 | 32.50 | 13 / 7 |

## SFS

999 pistas originales y el resto sintéticas. Lote de 32 consultas, particiones de 5000 pistas, 8 hilos, ruta neon.

### SFS · 100 000 entradas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 6.43 | 1.00× | 0.710 | 5.63 | 536.2 | 100.00 | 100.00 | 16 / 8 |
| linear | Rust | 6.91 | 1.00× | 0.169 | 6.67 | 537.7 | 100.00 | 100.00 | 16 / 8 |
| segments-64 | C++ | 170.12 | 26.46× | 2.149 | 13.69 | 622.8 | 1.28 | 54.37 | 16 / 6 |
| segments-64 | Rust | 193.96 | 28.05× | 1.090 | 25.50 | 607.8 | 1.28 | 54.37 | 16 / 6 |
| segments-512 | C++ | 47.69 | 7.42× | 2.149 | 11.35 | 622.8 | 10.24 | 86.25 | 16 / 8 |
| segments-512 | Rust | 54.53 | 7.89× | 1.090 | 19.09 | 607.8 | 10.24 | 86.25 | 16 / 8 |
| ivfpq-64 | C++ | 394.48 | 61.35× | 1.392 | 21.72 | 556.5 | 1.28 | 73.12 | 16 / 6 |
| ivfpq-64 | Rust | 445.25 | 64.40× | 0.697 | 41.62 | 557.9 | 1.28 | 73.12 | 16 / 6 |
| ivfpq-512 | C++ | 58.82 | 9.15× | 1.392 | 16.53 | 556.5 | 10.24 | 98.12 | 16 / 8 |
| ivfpq-512 | Rust | 64.40 | 9.31× | 0.697 | 26.80 | 557.9 | 10.24 | 98.12 | 16 / 8 |
| hnsw-native-64 | C++ | 333.97 | 51.94× | 2.617 | 11.80 | 562.4 | 1.28 | 85.00 | 16 / 8 |
| hnsw-native-64 | Rust | 380.63 | 55.05× | 1.913 | 16.02 | 566.5 | 1.28 | 85.00 | 16 / 8 |
| hnsw-native-512 | C++ | 55.58 | 8.64× | 2.617 | 10.02 | 562.4 | 10.24 | 98.12 | 16 / 8 |
| hnsw-native-512 | Rust | 58.42 | 8.45× | 1.913 | 13.00 | 566.5 | 10.24 | 98.12 | 16 / 8 |

### SFS · 1 000 000 entradas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 0.66 | 1.00× | 7.085 | 0.58 | 550.1 | 100.00 | 100.00 | 16 / 8 |
| linear | Rust | 0.68 | 1.00× | 1.589 | 0.66 | 541.2 | 100.00 | 100.00 | 16 / 8 |
| segments-64 | C++ | 18.08 | 27.33× | 21.033 | 1.40 | 641.3 | 1.28 | 60.00 | 16 / 5 |
| segments-64 | Rust | 19.99 | 29.35× | 10.628 | 2.62 | 634.9 | 1.28 | 60.00 | 16 / 5 |
| segments-512 | C++ | 4.96 | 7.50× | 21.033 | 1.16 | 641.3 | 10.24 | 83.12 | 16 / 8 |
| segments-512 | Rust | 5.34 | 7.84× | 10.628 | 1.93 | 634.9 | 10.24 | 83.12 | 16 / 8 |
| ivfpq-64 | C++ | 42.23 | 63.83× | 13.810 | 2.20 | 569.5 | 1.28 | 85.62 | 16 / 6 |
| ivfpq-64 | Rust | 44.07 | 64.70× | 6.878 | 4.21 | 571.8 | 1.28 | 85.62 | 16 / 6 |
| ivfpq-512 | C++ | 6.23 | 9.42× | 13.810 | 1.69 | 569.5 | 10.24 | 98.75 | 16 / 8 |
| ivfpq-512 | Rust | 6.39 | 9.37× | 6.878 | 2.69 | 571.8 | 10.24 | 98.75 | 16 / 8 |
| hnsw-native-64 | C++ | 38.04 | 57.49× | 25.810 | 1.20 | 571.6 | 1.28 | 92.50 | 16 / 8 |
| hnsw-native-64 | Rust | 39.13 | 57.45× | 18.939 | 1.62 | 577.6 | 1.28 | 92.50 | 16 / 8 |
| hnsw-native-512 | C++ | 5.74 | 8.68× | 25.810 | 1.02 | 571.6 | 10.24 | 99.38 | 16 / 8 |
| hnsw-native-512 | Rust | 5.85 | 8.59× | 18.939 | 1.31 | 577.6 | 10.24 | 99.38 | 16 / 8 |

## Control con las 999 grabaciones originales

Se repitió la prueba sin distractores con 999 consultas limpias y las 999
variantes con ruido, en un índice por método. Se eligieron 13 y 102 pistas
para aproximar las fracciones del 1,28 % y 10,24 % usadas en cada partición.
Se reporta precisión en el catálogo real. Cambian la población, el conjunto
de consultas y la cantidad de puntos por índice respecto al ensayo de escala.
Ambos motores coincidieron en las cinco posiciones de cada consulta.

| Huella | Índice | Aciertos en limpio / 999 | Aciertos con ruido / 999 | Recall@5 (%) |
|---|---|---:|---:|---:|
| SES | linear | 913 | 836 | 100.00 |
| SES | hnsw-native-13 | 332 | 164 | 8.59 |
| SES | hnsw-native-102 | 619 | 403 | 29.25 |
| SES | ivfpq-13 | 283 | 145 | 7.07 |
| SES | ivfpq-102 | 592 | 403 | 25.91 |
| SES | segments-13 | 580 | 382 | 19.02 |
| SES | segments-102 | 719 | 559 | 45.13 |
| SFS | linear | 998 | 703 | 100.00 |
| SFS | hnsw-native-13 | 988 | 478 | 44.04 |
| SFS | hnsw-native-102 | 993 | 609 | 87.54 |
| SFS | ivfpq-13 | 985 | 392 | 39.67 |
| SFS | ivfpq-102 | 996 | 566 | 82.68 |
| SFS | segments-13 | 907 | 325 | 27.68 |
| SFS | segments-102 | 979 | 505 | 58.90 |

El control muestra el riesgo de elegir un presupuesto solo con 32 consultas.
En SFS con ruido, HNSW pasó de 478 aciertos con 13 candidatas a 609 con
102, frente a los 703 del exhaustivo. Para una colección donde abunden las
consultas ruidosas, mantendría el exhaustivo como referencia y validaría el
presupuesto con más recortes antes de sustituirlo. Con SES, el exhaustivo
obtuvo 277 aciertos más con ruido que la mejor variante aproximada.

## Reproducir y auditar

Desde la raíz, instala las extensiones de la misma revisión y reutiliza las
carpetas de consultas del [procedimiento de MiniShazam](motores.md#repetir-la-medición).
La extracción de huellas y la ampliación de la población quedan fuera del
cronómetro. Cada salida debe ser nueva.

```bash
python -m pip install -e .
python -m pip install ./rust
python examples/ann_scale.py data/app-ses data/ann-ses
python examples/ann_scale.py data/app-sfs data/ann-sfs
```

El programa produce `ann.md` y `ann.svg` por huella. Para ensayar solo una
parte, usa por ejemplo `--sizes 5000 10000 --shard 5000 --budgets 64 512`.
El orden entre huellas puede variar. En esta medición se alternaron SES
y SFS por método. El código y los gráficos están en el repositorio.
El audio, las matrices de donantes, las consultas y los resultados por
pista se conservan en local.

Para repetir los controles sin medir de nuevo, añade `--audit` a la orden
original. Se reconstruye la lista determinista de donantes, se comprueba
el número de verificaciones, se cotejan los cinco resultados por consulta
y se recalculan con NumPy los mínimos sobre los 136 inicios de cada pista
devuelta. Las distancias de Hamming deben coincidir entre motores. Para SFS
se admiten tolerancias absoluta y relativa de 10⁻¹². Los inicios y el orden
de las pistas deben coincidir exactamente entre C++ y Rust.

Para repetir el control de precisión con las 999 grabaciones reales usa las
consultas originales y proporciones de candidatas similares.

```bash
for fp in ses sfs; do
  audioprox engines "data/app-$fp" --output "data/real-$fp" \
    --indexes linear hnsw-native ivfpq segments --budgets 13 102 \
    --threads 8 --batch-size 111
done
```

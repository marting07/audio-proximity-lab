# HNSW binario, MIH y OPQ con verificación temporal

**Para reconocer la pista de origen con la mayor precisión de este ensayo,
mantendría el exhaustivo SIMD.** Con un millón de entradas acertó 30 de
32 consultas en SES y 24 en SFS. Entre los índices binarios, MIH obtuvo
22 aciertos y HNSW 11 al verificar 4 096 candidatas. En SFS, IVF-PQ con
y sin OPQ acertaron 18. Son las mismas 999 grabaciones originales y los
distractores sintéticos del [ensayo anterior](global.md).

## Dónde se pierden los aciertos

![Hamming y MIH frente al exhaustivo SES con un millón de entradas](advanced-ses.svg)

**SES.** Sin votos, MIH con 4 096 candidatas pasó de 27 aciertos a
100 000 entradas a 22 al millón. En el segundo lote del millón procesó
142,12 consultas/s en C++ y 157,95 en Rust, frente a 35,56 y 35,98 del
exhaustivo. El pico residente aproximadamente se duplicó. Las 22 pistas
correctas que llegaron a verificación quedaron en primera posición.
Los diez fallos restantes ya se habían producido al seleccionar las candidatas.

El grafo binario mejoró la identificación respecto al HNSW que resumía las
bandas en proporciones por trama. Pasó de 4 a 11 aciertos al millón
con el mismo presupuesto. Cambiaron también el número y la separación
de las anclas. MIH siguió siendo preferible al grafo para reconocimiento.
Con 512 candidatas MIH acertó 20 y HNSW 10. Aplicar votos a SES
añadió trabajo frente al recorrido rápido de bits empaquetados.

![IVF-PQ y OPQ frente al exhaustivo SFS con un millón de entradas](advanced-sfs.svg)

**SFS.** Con 4 096 candidatas y verificación completa, OPQ al millón
recuperó 97 vecinos de los 160 de referencia, frente a 93 con IVF-PQ.
Ambos acertaron 18 de 32 consultas. OPQ acertó una más en limpio y una
menos con ruido. A 100 000 entradas el orden fue el inverso en recall,
con 141 vecinos para OPQ y 144 para IVF-PQ. En esta muestra, la rotación
no mostró una ventaja uniforme en búsqueda.

En SFS el coste de releer los archivos puede dominar el del cálculo.
Por ejemplo, en Rust con OPQ y cinco finalistas al millón, el rendimiento
pasó de 12,55 a 151,37 consultas/s entre los dos lotes. El segundo lote
repite consultas idénticas. Para estimar rendimiento con usuarios reales
se necesitarían más consultas independientes y un control de caché.

## Qué aporta la verificación temporal

Con OPQ, un millón de entradas SFS y 4 096 candidatas, se mantuvieron los
18 aciertos con las tres políticas. El control sin votos recuperó 97 de 160
vecinos. Con cinco finalistas quedaron 78. Con **32 finalistas** se recuperaron
91. Por eso elegimos 32 como valor inicial al activar `--temporal`.
Los votos están desactivados por defecto.

En Rust, la verificación de OPQ con 32 finalistas pasó de 192 a 109 ms
por lote frente al control sin votos. En C++ pasó de 214 a 238 ms.
La mejora de tiempo depende del motor y del estado de la memoria.
La votación actúa una vez seleccionadas las candidatas. Para aumentar
los aciertos de identificación hace falta mejorar la recuperación de la
pista correcta en esa primera etapa.

La rotación redujo el error de reconstrucción de los descriptores SFS en
un 5,9 % a 100 000 pistas y un 6,3 % al millón. Este error mide fidelidad
de compresión. Las tablas muestran por qué conviene evaluar además la
identificación del recorte y la recuperación de vecinos.

## Controles de consistencia

Las 104 configuraciones incluyeron dos tamaños, dos huellas y dos motores.
Se cotejaron 8 320 posiciones entre lenguajes y se recalcularon las 16 640
posiciones individuales con NumPy. Las listas de candidatas de ambos motores
coincidieron para cada método y presupuesto, y fueron las mismas con y sin
votación. Los archivos de cada índice coincidieron byte por byte. Las
referencias SIMD y los controles IVF-PQ sin votos reprodujeron las pistas,
inicios y distancias del [experimento global anterior](global.md). Las
pruebas también comparan la búsqueda por códigos OPQ y el algoritmo de
votos con implementaciones independientes en NumPy.

## Datos y diseño

Se usaron **999 grabaciones reales** de FMA Small y las mismas huellas
ampliadas que en el [estudio global con mmap](global.md). Los distractores
combinan cuatro grupos de seis bandas Bark de pistas distintas. Se mantuvo el
prefijo de 100 000 entradas, la semilla 42 y la exclusión de las 16 pistas
consultadas de los donantes. El millón incluye 999 001 distractores sintéticos.
La muestra sirve para comparar algoritmos en esta carga. Es demasiado pequeña
para predecir el reconocimiento de un millón de canciones independientes.

Las 32 consultas de MiniShazam son 16 recortes de cinco segundos y sus
versiones con ruido blanco a 15 dB. Cada pista ofrece 136 inicios. El recorrido
SIMD de referencia calcula 13,6 o 136 millones de distancias por consulta.
Comparamos 512 y 4 096 candidatas **globales** para cada índice. Con el millón
suponen el 0,0512 % y el 0,4096 % del catálogo. Cada combinación se ejecutó en
un proceso nuevo con ocho hilos, en ARM64 con NEON y 16 GiB de RAM.

### HNSW binario y MIH sobre SES

Cada pista de 159 tramas aporta ocho anclas de ocho tramas en las posiciones
16, 33, 50, 67, 84, 101, 118 y 135. Cada una conserva los 192 bits originales.
Se permutan los bits con el mismo orden en ambos métodos para repartir cada
trama entre las doce claves de MIH. La permutación conserva Hamming. Los
17 bloques consecutivos de la consulta cubren todas las fases posibles
entre las anclas. Se intercalan sus pistas por rango, ampliando la profundidad
si faltan candidatas distintas.

- **HNSW binario** usa Hamming en el descenso, la expansión, la inserción y la
  poda recíproca. Mantiene un grafo global de 800 000 u ocho millones de
  nodos, con M de 8, hasta 16 enlaces en la base, enlaces consecutivos
  adicionales y `efConstruction=24`. La búsqueda comienza con
  `efSearch=max(96, 2 × profundidad)` por bloque.
- **MIH** usa doce tablas de 65 536 listas. En cada una sondea la clave
  de 16 bits y sus 16 vecinos de un bit. Se elimina la duplicación de
  anclas con un mapa de bits y se reordena con Hamming de 192 bits. Si las
  listas aportan menos pistas de las necesarias, se recorren las anclas
  restantes. El sondeo recupera toda ancla a distancia de hasta 23 bits
  antes del recorte, pues doce fragmentos con al menos dos errores cada uno
  requerirían 24 errores. El límite por bloque y la selección por pista
  hacen aproximada la búsqueda del recorte completo.
- La verificación final usa Hamming normalizada sobre los 576 bits de
  las 24 tramas SES. Una pista ausente de la lista de candidatas ya no
  puede recuperarse durante esta etapa.

### IVF-PQ y rotación OPQ sobre SFS

Se comparó con IVF-PQ sin rotar, manteniendo constantes las siete anclas por
pista, los descriptores de 24 bytes, los 128 centroides gruesos, los seis
subcuantizadores de cuatro componentes y sus 16 palabras por libro. Ambas
versiones entrenan con 4 096 anclas equiespaciadas. Consultan al menos cuatro
celdas y conservan una cola acotada de distancias asimétricas.

La variante **IVF-PQ con OPQ** alterna el aprendizaje de los libros de PQ y
el ajuste ortogonal de los residuos. Parte de la identidad y ejecuta seis
barridos de rotaciones de Givens para reducir el error de reconstrucción.
Conserva la transformación de menor error de entrenamiento, incluida la
identidad. Las entradas de la matriz se guardan en enteros de 32 bits con
15 bits fraccionarios. Se aplica la misma transformación a los residuos
en la construcción y en la consulta. La matriz añade 2 304 bytes.

El error de reconstrucción se midió en una de cada 128 anclas, comenzando
por la segunda y excluyendo las de entrenamiento. Se decodificaron las seis
palabras y, para OPQ, se aplicó la rotación inversa mediante la transpuesta.
El error se expresa en unidades cuadráticas por componente del descriptor
cuantizado. La precisión de identificación se mide por separado usando las
600 componentes de doble precisión de las 25 tramas originales.

### Votos por desplazamiento temporal

Cada candidata recibe votos para sus inicios posibles. En SES se comparan
seis fragmentos de cuatro tramas usando Hamming. En SFS se compara la trama
central de cinco fragmentos de cinco tramas usando distancia euclídea entre
24 bandas, redondeada tras multiplicar por 4 096. Para cada fragmento se
calcula su error mínimo y medio en los 136 desplazamientos. Un inicio recibe
un voto si su error es como máximo el mínimo más el 40 % de la diferencia
entre media y mínimo.

Los motores ordenan por votos descendentes, error acumulado y posición.
Verifican los ocho mejores inicios con la huella completa, eligen las
mejores cinco o 32 pistas y vuelven a explorar sus 136 inicios. El último
paso garantiza la mejor posición de cada pista devuelta. Puede perderse una
pista que quede fuera de las finalistas. El control sin votos examina todos
los inicios de todas las candidatas. Las tres variantes reciben exactamente
las mismas candidatas dentro de cada presupuesto.

## Archivos persistentes y construcción

| Índice | Pistas | Tabla (MiB) | Construcción C++ (s) | Construcción Rust (s) |
|---|---:|---:|---:|---:|
| HNSW binario | 100 000 | 55,37 | 17,51 | 17,96 |
| HNSW binario | 1 000 000 | 553,68 | 252,36 | 275,90 |
| MIH | 100 000 | 39,62 | 0,08 | 0,07 |
| MIH | 1 000 000 | 369,21 | 0,69 | 0,56 |
| IVF-PQ con OPQ | 100 000 | 5,36 | 0,39 | 0,21 |
| IVF-PQ con OPQ | 1 000 000 | 53,42 | 3,28 | 2,04 |

Las anclas binarias compartidas ocupan 18,31 y 183,11 MiB. Se generaron
al construir HNSW y se reutilizaron en MIH. Los constructores de ambos
lenguajes se ejecutaron con solapamiento, por lo que los tiempos incluyen
competencia por recursos. La tabla excluye las huellas completas y las
anclas. En el millón, la matriz SES ocupa 455 MiB y la SFS 28,61 GiB.
Los archivos mapeados en lectura se comparten entre motores. La RAM
residente depende de las páginas leídas y de la presión de memoria.

## Lectura de las tablas

- **Primer y segundo lote** miden consultas por segundo después de abrir los
  mapas. El segundo repite las mismas consultas y puede aprovechar páginas
  en caché. No se purgó la caché del sistema. El primer lote también puede
  aprovechar páginas leídas por procesos anteriores. Las cifras no representan
  latencia individual ni permiten atribuir diferencias pequeñas al lenguaje.
- **Selección y verificación** son milisegundos por segundo lote de 32
  consultas. La selección incluye preparar las consultas, recuperar y
  ordenar las candidatas. La verificación incluye los votos cuando se usan.
  El exhaustivo recorre directamente todas las pistas.
- **Pico** es el máximo residente del proceso hasta el segundo lote,
  incluyendo entorno, temporales y páginas mapeadas. La construcción del
  índice, la lectura de WAV y la extracción quedan fuera del cronómetro.
- **Incluida** cuenta consultas en que la pista correcta llegó a la lista
  de candidatas, sobre 32. **Limpia / ruido** son aciertos en primera
  posición sobre 16 por condición. **Recall@5** mide el solapamiento de las
  cinco pistas con las del exhaustivo, sobre 160 vecinos.

## SES

### SES · 100 000 pistas

| Método | Motor | Finalistas | Primer lote (q/s) | Segundo (q/s) | Selección (ms) | Verificación (ms) | Pico (MiB) | Incluida | Limpia / ruido | Recall@5 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIMD | C++ | Sin votos | 330.20 | 358.11 | 0.01 | 89.35 | 140.5 | 32 | 16 / 14 | 100.00 |
| SIMD | Rust | Sin votos | 352.70 | 352.65 | 0.02 | 90.72 | 140.8 | 32 | 16 / 14 | 100.00 |
| HNSW binario 512 | C++ | Sin votos | 1292.34 | 1530.24 | 20.05 | 0.86 | 216.5 | 15 | 8 / 7 | 45.00 |
| HNSW binario 512 | Rust | Sin votos | 2012.96 | 2552.28 | 11.63 | 0.91 | 217.8 | 15 | 8 / 7 | 45.00 |
| HNSW binario 512 | C++ | 5 | 1025.70 | 1155.07 | 21.25 | 6.45 | 216.5 | 15 | 8 / 7 | 45.00 |
| HNSW binario 512 | Rust | 5 | 1586.47 | 1839.50 | 11.78 | 5.61 | 217.5 | 15 | 8 / 7 | 45.00 |
| HNSW binario 512 | C++ | 32 | 395.26 | 1027.16 | 23.54 | 7.61 | 217.4 | 15 | 8 / 7 | 45.00 |
| HNSW binario 512 | Rust | 32 | 235.56 | 1744.04 | 12.50 | 5.85 | 218.5 | 15 | 8 / 7 | 45.00 |
| MIH 512 | C++ | 32 | 420.60 | 1251.09 | 18.96 | 6.62 | 201.8 | 23 | 14 / 9 | 45.00 |
| MIH 512 | Rust | 32 | 453.43 | 1490.05 | 15.61 | 5.87 | 206.4 | 23 | 14 / 9 | 45.00 |
| MIH 512 | C++ | 5 | 1175.62 | 1300.73 | 18.19 | 6.41 | 201.3 | 23 | 14 / 9 | 45.00 |
| MIH 512 | Rust | 5 | 1342.02 | 1489.36 | 15.82 | 5.67 | 205.8 | 23 | 14 / 9 | 45.00 |
| MIH 512 | C++ | Sin votos | 1484.13 | 1670.63 | 18.24 | 0.92 | 202.2 | 23 | 14 / 9 | 45.00 |
| MIH 512 | Rust | Sin votos | 1659.88 | 1932.62 | 15.34 | 1.22 | 205.6 | 23 | 14 / 9 | 45.00 |
| HNSW binario 4096 | C++ | Sin votos | 247.36 | 264.89 | 115.82 | 4.98 | 236.5 | 19 | 10 / 8 | 64.38 |
| HNSW binario 4096 | Rust | Sin votos | 356.25 | 376.75 | 79.92 | 5.02 | 240.8 | 19 | 10 / 8 | 64.38 |
| HNSW binario 4096 | C++ | 5 | 189.72 | 192.37 | 117.91 | 48.43 | 236.7 | 19 | 10 / 8 | 64.38 |
| HNSW binario 4096 | Rust | 5 | 254.84 | 259.91 | 80.96 | 42.15 | 241.2 | 19 | 10 / 8 | 64.38 |
| HNSW binario 4096 | C++ | 32 | 181.92 | 190.87 | 118.11 | 49.55 | 238.5 | 19 | 10 / 8 | 64.38 |
| HNSW binario 4096 | Rust | 32 | 243.58 | 244.98 | 81.91 | 48.72 | 242.0 | 19 | 10 / 8 | 64.38 |
| MIH 4096 | C++ | 32 | 289.22 | 296.87 | 57.51 | 50.29 | 218.4 | 27 | 15 / 12 | 57.50 |
| MIH 4096 | Rust | 32 | 329.13 | 346.32 | 50.33 | 42.07 | 254.3 | 27 | 15 / 12 | 57.50 |
| MIH 4096 | C++ | 5 | 296.19 | 304.19 | 56.55 | 48.64 | 217.4 | 27 | 15 / 12 | 57.50 |
| MIH 4096 | Rust | 5 | 339.64 | 356.28 | 47.84 | 41.97 | 253.8 | 27 | 15 / 12 | 57.50 |
| MIH 4096 | C++ | Sin votos | 485.99 | 476.08 | 62.18 | 5.03 | 217.5 | 27 | 15 / 12 | 57.50 |
| MIH 4096 | Rust | Sin votos | 557.57 | 576.66 | 50.49 | 5.00 | 253.9 | 27 | 15 / 12 | 57.50 |

### SES · 1 000 000 pistas

| Método | Motor | Finalistas | Primer lote (q/s) | Segundo (q/s) | Selección (ms) | Verificación (ms) | Pico (MiB) | Incluida | Limpia / ruido | Recall@5 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIMD | C++ | Sin votos | 22.33 | 35.56 | 0.05 | 899.91 | 550.1 | 32 | 16 / 14 | 100.00 |
| SIMD | Rust | Sin votos | 35.68 | 35.98 | 0.03 | 889.40 | 551.8 | 32 | 16 / 14 | 100.00 |
| HNSW binario 512 | C++ | Sin votos | 762.04 | 1196.07 | 25.71 | 1.04 | 926.5 | 10 | 6 / 4 | 25.62 |
| HNSW binario 512 | Rust | Sin votos | 969.14 | 1798.43 | 16.69 | 1.11 | 927.5 | 10 | 6 / 4 | 25.62 |
| HNSW binario 512 | C++ | 5 | 705.51 | 976.22 | 26.32 | 6.46 | 926.4 | 10 | 6 / 4 | 25.62 |
| HNSW binario 512 | Rust | 5 | 892.27 | 1351.88 | 16.66 | 7.01 | 927.4 | 10 | 6 / 4 | 25.62 |
| HNSW binario 512 | C++ | 32 | 63.75 | 932.71 | 27.22 | 7.09 | 928.9 | 10 | 6 / 4 | 25.62 |
| HNSW binario 512 | Rust | 32 | 35.73 | 1329.38 | 18.21 | 5.86 | 929.5 | 10 | 6 / 4 | 25.62 |
| MIH 512 | C++ | 32 | 54.90 | 226.84 | 134.26 | 6.80 | 835.3 | 20 | 12 / 8 | 31.25 |
| MIH 512 | Rust | 32 | 70.50 | 244.26 | 125.13 | 5.88 | 838.1 | 20 | 12 / 8 | 31.25 |
| MIH 512 | C++ | 5 | 217.73 | 235.39 | 129.34 | 6.61 | 832.8 | 20 | 12 / 8 | 31.25 |
| MIH 512 | Rust | 5 | 245.09 | 270.61 | 112.70 | 5.55 | 835.1 | 20 | 12 / 8 | 31.25 |
| MIH 512 | C++ | Sin votos | 226.15 | 244.65 | 129.75 | 1.05 | 835.7 | 20 | 12 / 8 | 31.25 |
| MIH 512 | Rust | Sin votos | 217.46 | 246.10 | 128.61 | 1.42 | 838.4 | 20 | 12 / 8 | 31.25 |
| HNSW binario 4096 | C++ | Sin votos | 184.70 | 210.74 | 145.56 | 6.29 | 1299.7 | 12 | 7 / 4 | 38.75 |
| HNSW binario 4096 | Rust | Sin votos | 239.00 | 287.21 | 105.02 | 6.40 | 1304.1 | 12 | 7 / 4 | 38.75 |
| HNSW binario 4096 | C++ | 5 | 148.86 | 163.47 | 146.32 | 49.43 | 1297.9 | 12 | 7 / 4 | 38.75 |
| HNSW binario 4096 | Rust | 5 | 192.27 | 212.46 | 107.91 | 42.71 | 1303.1 | 12 | 7 / 4 | 38.75 |
| HNSW binario 4096 | C++ | 32 | 100.47 | 164.36 | 145.21 | 49.48 | 1302.0 | 12 | 7 / 4 | 38.75 |
| HNSW binario 4096 | Rust | 32 | 57.29 | 205.98 | 111.32 | 44.03 | 1303.8 | 12 | 7 / 4 | 38.75 |
| MIH 4096 | C++ | 32 | 109.45 | 115.90 | 223.78 | 52.32 | 1104.5 | 22 | 13 / 9 | 39.38 |
| MIH 4096 | Rust | 32 | 123.28 | 131.05 | 199.33 | 44.86 | 1134.2 | 22 | 13 / 9 | 39.38 |
| MIH 4096 | C++ | 5 | 112.50 | 118.45 | 221.22 | 48.94 | 1101.6 | 22 | 13 / 9 | 39.38 |
| MIH 4096 | Rust | 5 | 123.95 | 136.51 | 191.84 | 42.58 | 1134.2 | 22 | 13 / 9 | 39.38 |
| MIH 4096 | C++ | Sin votos | 133.30 | 142.12 | 218.65 | 6.51 | 1103.2 | 22 | 13 / 9 | 39.38 |
| MIH 4096 | Rust | Sin votos | 144.67 | 157.95 | 195.88 | 6.71 | 1137.0 | 22 | 13 / 9 | 39.38 |

## SFS

### SFS · 100 000 pistas

Error cuadrático medio por dimensión en anclas fuera del entrenamiento de 100.835 para IVF-PQ y 94.839 para IVF-PQ con OPQ.

| Método | Motor | Finalistas | Primer lote (q/s) | Segundo (q/s) | Selección (ms) | Verificación (ms) | Pico (MiB) | Incluida | Limpia / ruido | Recall@5 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIMD | C++ | Sin votos | 5.19 | 6.91 | 0.03 | 4632.24 | 3030.5 | 32 | 16 / 8 | 100.00 |
| SIMD | Rust | Sin votos | 7.21 | 7.27 | 0.01 | 4403.49 | 3029.6 | 32 | 16 / 8 | 100.00 |
| IVF-PQ 512 | C++ | Sin votos | 911.82 | 1142.39 | 3.68 | 24.34 | 633.2 | 16 | 13 / 3 | 53.12 |
| IVF-PQ 512 | Rust | Sin votos | 828.93 | 1027.66 | 3.15 | 27.99 | 634.8 | 16 | 13 / 3 | 53.12 |
| IVF-PQ 512 | C++ | 5 | 1266.64 | 1865.28 | 3.85 | 13.31 | 615.4 | 16 | 13 / 3 | 46.88 |
| IVF-PQ 512 | Rust | 5 | 1303.10 | 1893.38 | 3.50 | 13.40 | 616.2 | 16 | 13 / 3 | 46.88 |
| IVF-PQ 512 | C++ | 32 | 1073.31 | 1665.37 | 4.12 | 15.10 | 617.3 | 16 | 13 / 3 | 53.12 |
| IVF-PQ 512 | Rust | 32 | 45.40 | 1241.90 | 3.30 | 22.47 | 618.0 | 16 | 13 / 3 | 53.12 |
| IVF-PQ + OPQ 512 | C++ | 32 | 109.07 | 924.95 | 4.81 | 29.79 | 615.3 | 17 | 13 / 4 | 58.12 |
| IVF-PQ + OPQ 512 | Rust | 32 | 1046.52 | 1714.06 | 3.37 | 15.29 | 616.1 | 17 | 13 / 4 | 58.12 |
| IVF-PQ + OPQ 512 | C++ | 5 | 1254.77 | 1874.29 | 3.79 | 13.28 | 613.5 | 17 | 13 / 4 | 50.62 |
| IVF-PQ + OPQ 512 | Rust | 5 | 1325.11 | 1942.21 | 3.30 | 13.18 | 615.3 | 17 | 13 / 4 | 50.62 |
| IVF-PQ + OPQ 512 | C++ | Sin votos | 914.74 | 1137.07 | 3.83 | 24.32 | 631.5 | 17 | 13 / 4 | 58.75 |
| IVF-PQ + OPQ 512 | Rust | Sin votos | 944.53 | 1071.31 | 3.35 | 26.52 | 632.8 | 17 | 13 / 4 | 58.75 |
| IVF-PQ 4096 | C++ | Sin votos | 139.50 | 155.32 | 17.58 | 188.44 | 1964.6 | 23 | 16 / 7 | 90.00 |
| IVF-PQ 4096 | Rust | Sin votos | 140.63 | 156.16 | 15.51 | 189.40 | 1977.4 | 23 | 16 / 7 | 90.00 |
| IVF-PQ 4096 | C++ | 5 | 211.72 | 257.00 | 16.44 | 108.08 | 1922.7 | 23 | 16 / 7 | 69.38 |
| IVF-PQ 4096 | Rust | 5 | 225.26 | 275.04 | 14.59 | 101.75 | 1935.2 | 23 | 16 / 7 | 69.38 |
| IVF-PQ 4096 | C++ | 32 | 212.63 | 266.04 | 16.51 | 103.77 | 1923.9 | 23 | 16 / 7 | 87.50 |
| IVF-PQ 4096 | Rust | 32 | 19.67 | 249.46 | 16.07 | 112.21 | 1934.2 | 23 | 16 / 7 | 87.50 |
| IVF-PQ + OPQ 4096 | C++ | 32 | 94.76 | 248.89 | 16.66 | 111.91 | 1919.9 | 22 | 16 / 6 | 85.62 |
| IVF-PQ + OPQ 4096 | Rust | 32 | 209.48 | 267.71 | 14.97 | 104.57 | 1930.4 | 22 | 16 / 6 | 85.62 |
| IVF-PQ + OPQ 4096 | C++ | 5 | 212.58 | 261.30 | 16.41 | 106.05 | 1918.0 | 22 | 16 / 6 | 69.38 |
| IVF-PQ + OPQ 4096 | Rust | 5 | 224.10 | 272.33 | 16.48 | 101.02 | 1929.1 | 22 | 16 / 6 | 69.38 |
| IVF-PQ + OPQ 4096 | C++ | Sin votos | 139.93 | 156.15 | 17.12 | 187.81 | 1958.2 | 22 | 16 / 6 | 88.12 |
| IVF-PQ + OPQ 4096 | Rust | Sin votos | 141.04 | 156.80 | 15.16 | 188.91 | 1971.1 | 22 | 16 / 6 | 88.12 |

### SFS · 1 000 000 pistas

Error cuadrático medio por dimensión en anclas fuera del entrenamiento de 99.604 para IVF-PQ y 93.341 para IVF-PQ con OPQ.

| Método | Motor | Finalistas | Primer lote (q/s) | Segundo (q/s) | Selección (ms) | Verificación (ms) | Pico (MiB) | Incluida | Limpia / ruido | Recall@5 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIMD | C++ | Sin votos | 0.42 | 0.41 | 0.12 | 78923.32 | 8606.0 | 32 | 16 / 8 | 100.00 |
| SIMD | Rust | Sin votos | 0.42 | 0.42 | 0.14 | 75579.32 | 8625.0 | 32 | 16 / 8 | 100.00 |
| IVF-PQ 512 | C++ | Sin votos | 412.55 | 785.12 | 9.70 | 31.06 | 809.0 | 14 | 13 / 1 | 25.62 |
| IVF-PQ 512 | Rust | Sin votos | 40.26 | 672.86 | 9.01 | 38.54 | 810.5 | 14 | 13 / 1 | 25.62 |
| IVF-PQ 512 | C++ | 5 | 748.60 | 1221.66 | 10.96 | 15.23 | 783.2 | 14 | 13 / 1 | 24.38 |
| IVF-PQ 512 | Rust | 5 | 870.43 | 1454.04 | 7.16 | 14.85 | 783.9 | 14 | 13 / 1 | 24.38 |
| IVF-PQ 512 | C++ | 32 | 573.96 | 1097.08 | 8.67 | 20.50 | 784.8 | 14 | 13 / 1 | 25.00 |
| IVF-PQ 512 | Rust | 32 | 38.75 | 1427.30 | 7.15 | 15.27 | 785.7 | 14 | 13 / 1 | 25.00 |
| IVF-PQ + OPQ 512 | C++ | 32 | 58.42 | 1338.68 | 8.89 | 15.01 | 788.1 | 13 | 12 / 1 | 26.88 |
| IVF-PQ + OPQ 512 | Rust | 32 | 539.16 | 1447.45 | 7.07 | 15.04 | 788.2 | 13 | 12 / 1 | 26.88 |
| IVF-PQ + OPQ 512 | C++ | 5 | 459.35 | 1122.55 | 10.50 | 18.01 | 785.9 | 13 | 12 / 1 | 26.88 |
| IVF-PQ + OPQ 512 | Rust | 5 | 63.58 | 1262.29 | 7.82 | 17.53 | 750.6 | 13 | 12 / 1 | 26.88 |
| IVF-PQ + OPQ 512 | C++ | Sin votos | 453.90 | 751.97 | 10.58 | 31.98 | 812.1 | 13 | 12 / 1 | 27.50 |
| IVF-PQ + OPQ 512 | Rust | Sin votos | 666.52 | 840.52 | 7.56 | 30.51 | 813.4 | 13 | 12 / 1 | 27.50 |
| IVF-PQ 4096 | C++ | Sin votos | 93.74 | 124.32 | 40.58 | 216.82 | 4556.4 | 18 | 14 / 4 | 58.12 |
| IVF-PQ 4096 | Rust | Sin votos | 6.96 | 71.17 | 34.07 | 415.56 | 4524.4 | 18 | 14 / 4 | 58.12 |
| IVF-PQ 4096 | C++ | 5 | 128.44 | 173.14 | 43.44 | 141.38 | 4395.1 | 18 | 14 / 4 | 46.25 |
| IVF-PQ 4096 | Rust | 5 | 97.87 | 139.20 | 44.55 | 185.34 | 4384.6 | 18 | 14 / 4 | 46.25 |
| IVF-PQ 4096 | C++ | 32 | 155.92 | 218.28 | 36.04 | 110.56 | 4396.7 | 18 | 14 / 4 | 54.38 |
| IVF-PQ 4096 | Rust | 32 | 10.34 | 106.11 | 30.98 | 270.60 | 4404.8 | 18 | 14 / 4 | 54.38 |
| IVF-PQ + OPQ 4096 | C++ | 32 | 13.92 | 116.44 | 36.66 | 238.17 | 4393.6 | 18 | 15 / 3 | 56.88 |
| IVF-PQ + OPQ 4096 | Rust | 32 | 151.74 | 230.81 | 29.71 | 108.94 | 4410.0 | 18 | 15 / 3 | 56.88 |
| IVF-PQ + OPQ 4096 | C++ | 5 | 136.24 | 212.81 | 36.03 | 114.34 | 4398.9 | 18 | 15 / 3 | 48.75 |
| IVF-PQ + OPQ 4096 | Rust | 5 | 12.55 | 151.37 | 34.58 | 176.82 | 4338.4 | 18 | 15 / 3 | 48.75 |
| IVF-PQ + OPQ 4096 | C++ | Sin votos | 86.28 | 126.68 | 38.36 | 214.25 | 4558.2 | 18 | 15 / 3 | 60.62 |
| IVF-PQ + OPQ 4096 | Rust | Sin votos | 110.61 | 142.76 | 31.73 | 192.42 | 4573.1 | 18 | 15 / 3 | 60.62 |

## Reproducción y auditoría

Instala las [extensiones nativas](../README.md) y conserva las carpetas
del [ensayo de MiniShazam](motores.md#repetir-la-medición). Las órdenes
reutilizan el directorio global si existe, crean los índices que falten y
guardan los resultados en un directorio nuevo. Si el catálogo no existe
lo preparan con la misma población. Para un ensayo reducido, usa otras
carpetas y añade `--sizes 5000 10000`.

```bash
python -m pip install -e .
python -m pip install ./rust
python examples/advanced_scale.py data/app-ses data/global-ses data/advanced-ses
python examples/advanced_scale.py data/app-sfs data/global-sfs data/advanced-sfs
```

Añade `--audit` a las mismas órdenes para regenerar los resúmenes sin medir
de nuevo. Se comprueban los donantes, la identidad binaria de los índices,
las listas de candidatas, las cinco posiciones de cada motor y el mínimo de
cada resultado calculado con NumPy a partir de las tramas de origen.
Se exige igualdad en pistas e inicios y tolerancias absoluta y relativa de
10⁻¹² en distancias. El audio, los mapas y los resultados individuales
permanecen en local.

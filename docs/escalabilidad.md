# Escalabilidad de la búsqueda de audio en Rust y C++

**A 100 000 entradas de longitud completa, el recorrido exhaustivo SIMD con
SES logró 120,84 consultas/s en C++ y 90,33 en Rust.** En SFS, la búsqueda
aproximada por permutaciones alcanzó 24,32 y 24,55 consultas/s, con un
recall@5 de 91,25 %. Para un único lote de 32 consultas, construir esas
tablas costó más tiempo del que se ahorró al buscar.

La escala se midió con **999 pistas reales de Shazam app y distractores
sintéticos**. Los tamaños de 10 000 y 100 000 corresponden a 1,36 y 13,6
millones de ventanas efectivamente indexadas y recorridas por particiones.
También medimos un índice único con ventanas de audio real, como control.
Los dos experimentos reutilizan las mismas consultas. C++ y Rust coincidieron
en las 14 400 posiciones verificadas, incluidos el punto de control de 1 000
entradas y los dos tamaños del control global. Coincidieron también los
inicios y las distancias guardadas. Todos los métodos exactos reprodujeron
el top 5 del recorrido exhaustivo de su experimento.

[Protocolo](#diseño-del-ensayo) · [Resultados por particiones](#resultados-por-particiones) · [Índice global](#control-con-un-índice-global) · [Reproducción](#reproducción)

## Cómo elegir

- **SES.** Al pasar de 10 000 a 100 000 entradas, el recorrido SIMD bajó
  de 1 207,64 a 120,84 consultas/s en C++ y de 910,38 a 90,33 en Rust.
  La cascada evaluó la distancia completa solo en el 6,4 % de las ventanas,
  pero recorrer los códigos reducidos y coordinar ambos pasos resultó más
  lento que comparar directamente las huellas binarias.
- **SFS con índices preparados.** La cascada multiplicó el rendimiento por
  3,29 en C++ y por 2,32 en Rust a 100 000 entradas. Conservó 154 de los
  160 resultados del top 5 y coincidió con el primer resultado exhaustivo
  en las 32 consultas. Las permutaciones fueron aún más rápidas, pero
  conservaron 146 de los 160 resultados y acertaron la pista original en
  6 de los 16 recortes con ruido, frente a 8 en la búsqueda exhaustiva.
- **SFS con construcción para un único lote.** El recorrido lineal procesó
  4,31 consultas/s en C++ y 5,15 en Rust al sumar la construcción. La
  cascada bajó a 1,46 y 1,49. La elección depende de cuántos lotes se
  puedan procesar antes de descartar o reconstruir cada partición.

### Cuánto tendría que reutilizarse cada índice

Estimación para SFS y 100 000 entradas, suponiendo tiempos constantes por
lote. El tiempo de cada método es su construcción más el número de lotes
multiplicado por el tiempo medido de buscar y fusionar un lote. Se muestra
el primer número entero de lotes que mejora al recorrido lineal del mismo
motor con su propia construcción incluida.

| Método | C++ | Rust |
|---|---:|---:|
| Cascada | 5 lotes (160 consultas) | 6 lotes (192 consultas) |
| Permutaciones | 10 lotes (320 consultas) | 11 lotes (352 consultas) |

Son umbrales calculados a partir de una pasada, pendientes de validación
con más lotes. En un proceso con RAM limitada se podrían reunir las consultas
y pasarlas por cada partición antes de liberarla.

### Comparación de los índices exactos

Ninguno de los seis índices exactos de proximidad superó al recorrido
exhaustivo del mismo motor a 10 000 o 100 000 entradas completas. Con
100 000, la lista de clusters fue la alternativa más rápida en SES
(44,41 consultas/s en C++ y 52,56 en Rust) y MVP lo fue en SFS
(4,61 y 4,91). La poda fue escasa. En SFS, incluso LAESA necesitó el
99,32 % de las distancias. Las ventanas de 576 bits o 600 componentes
de este ensayo favorecieron el acceso secuencial.

La memoria medida a 100 000 entradas con particiones varió entre 151,0
y 167,0 MiB en SES y entre 167,3 y 225,9 MiB en SFS. El pico de la
cascada SFS superó al lineal en 25,8 MiB en C++ y 58,6 MiB en Rust.
La memoria temporal y el comportamiento del asignador forman parte del
pico. Con una pasada por configuración no se puede atribuir una diferencia
pequeña exclusivamente al motor.

## Diseño del ensayo

El conjunto local FMA Small tiene 8 000 archivos. El ensayo de Shazam app ya
procesado contiene 999 grabaciones, todas con 136 posibles inicios para una
consulta de cinco segundos. Hicimos dos experimentos complementarios.

1. **Pistas completas por particiones.** Conservamos las 999 huellas originales y
   añadimos 9 001 o 99 001 distractores sintéticos. Cada uno combina cuatro series
   temporales de seis bandas Bark contiguas tomadas de cuatro donantes distintos.
   Todos conservan la longitud de la grabación y sus 136 ventanas. Se mantienen
   los patrones temporales dentro de cada grupo de bandas, pero se altera la
   dependencia entre grupos. La carga de cómputo es real. La precisión y la poda
   pueden cambiar con una colección de música más diversa.
2. **Ventanas reales en un índice global.** Indexamos 10 000 y 100 000 posiciones
   distintas de las 999 grabaciones. La primera entrada de cada pista es la
   ventana más cercana al inicio de su consulta. Completamos la colección con
   otras posiciones sin reemplazo de las pistas que no se consultaron. Las
   ventanas se pueden superponer y cada una compite como entrada independiente.
   Este control mide el crecimiento de un único índice en RAM. Una ventana por
   entrada supone 136 veces menos puntos que en el ensayo de pistas completas.

En ambos casos las primeras 10 000 entradas de cada colección son idénticas a
las del ensayo de 100 000. Se eligieron 16 pistas sin reemplazo con semilla 42
y se reutilizaron sus 16 consultas limpias y las 16 con ruido blanco a 15 dB
guardadas por el [adaptador de MiniShazam](motores.md#repetir-la-medición).
Las 16 pistas se excluyeron del conjunto de donantes. Comprobamos que las
100 000 secuencias de huellas resultantes son distintas para cada representación.
Una muestra de 16 pistas por condición sirve para medir carga y detectar cambios
en el ranking. Es pequeña para estimar la tasa de reconocimiento en producción.

### Qué se cronometró

- macOS ARM64, 16 GiB de RAM, extensiones [0.6 con NEON](simd.md), ocho hilos
  por índice. Se limitó BLAS y OpenMP a un hilo. Cada combinación de huella,
  índice y motor se ejecutó en un proceso independiente, de forma sucesiva.
  Los tamaños son puntos de control acumulados en el mismo proceso.
- El ensayo principal recorrió 40 y 400 particiones de 250 pistas cada una.
  En cada partición se construyó el índice, se midió un lote de 32 consultas
  y se fusionaron los cinco mejores resultados por consulta antes de liberar
  el índice. Se calentó la primera partición con ocho consultas. La fusión
  ordena por distancia, pista e inicio. Ninguna pista cruza particiones, por
  lo que conservar cinco resultados locales basta para obtener los cinco
  globales en los índices exactos.
- Las consultas/s dividen 32 entre la suma de tiempos de búsqueda y fusión
  en todas las particiones. Se midió una pasada por combinación. Es rendimiento
  de un lote, sin lectura de audio ni generación de huellas. La columna
  **Con construcción** incluye además la creación de todos los índices para
  ese lote. Ninguna de las dos mide la latencia de una solicitud aislada.
- En el control global se construyó de nuevo el índice para cada tamaño.
  Se midió directamente el adaptador nativo con las matrices ya preparadas,
  después de ocho consultas de calentamiento. Se muestra la mediana de tres
  lotes idénticos. El costo de generar las ventanas se excluye. Compara los
  índices dentro de cada experimento, pues las unidades de trabajo difieren.
- **Pico** es el máximo residente del proceso hasta ese punto, con el
  intérprete, NumPy, las huellas fuente y los temporales. Puede reflejar
  asignaciones previas. Que el pico apenas varíe en el ensayo por particiones
  se debe a liberar el índice en cada paso. El costo de reconstruirlo se paga
  en cada nueva pasada. En el control global se conserva una sola matriz con
  todas las ventanas del tamaño medido.
- **Distancias** divide las evaluaciones completas por el número de ventanas
  del recorrido exhaustivo. Las operaciones de descarte y la evaluación de
  códigos reducidos sí cuentan en el tiempo. **Recall@5** mide la fracción
  de las 160 posiciones recuperadas como conjunto respecto a SIMD lineal.
  **Aciertos** cuenta top 1 sobre 16 por condición. **vs. lineal** divide
  consultas/s del método entre consultas/s del recorrido exhaustivo del
  mismo motor y tamaño. Los valores superiores a 1 indican ventaja.
- `cascade` selecciona 16 pistas por partición (6,4 %, hasta 6 400 candidatas
  a 100 000) o 64 ventanas en el control global. `perm` usa 32 referencias
  y verifica aproximadamente el 5 % de los puntos por índice. Ambos son
  aproximados. Los demás índices nativos son exactos. Las implementaciones
  externas de FAISS y Python quedan fuera de la comparación entre motores.

## Memoria para conservar el catálogo completo

La tabla siguiente calcula el espacio de las matrices principales en MiB
si las conserváramos simultáneamente. Permite presupuestar un piso de
memoria adicional al que habría que sumar los identificadores, árboles,
asignadores y demás estructuras. Los picos observados se muestran por
separado en los resultados de cada experimento.

| Matrices retenidas | SES 10 000 | SES 100 000 | SFS 10 000 | SFS 100 000 |
|---|---:|---:|---:|---:|
| Huella completa | 93,4 | 933,8 | 293,0 | 2 929,7 |
| Huella y códigos de cascada | 155,6 | 1 556,4 | 417,5 | 4 174,8 |
| Huella y tabla LAESA | 259,4 | 2 594,0 | 459,0 | 4 589,8 |
| Huella y tabla de permutaciones | 425,4 | 4 254,2 | 625,0 | 6 250,0 |

SES usa 136 ventanas de 72 bytes por pista. SFS reutiliza 160 tramas de
24 valores de ocho bytes. La cascada añade 48 bytes por ventana SES o 96 por
ventana SFS. LAESA y permutaciones añaden 16 y 32 valores de ocho bytes por
ventana, respectivamente. Rust conserva la [matriz compartida con NumPy](memoria.md).
Las particiones reducen la memoria de trabajo a cambio de recorrer más índices
y limitar la poda al interior de cada uno.

## Resultados por particiones

### SES con pistas completas

999 pistas originales y el resto sintéticas. Lote de 32 consultas, particiones de 250 pistas, 8 hilos, ruta neon. Cascada con hasta 16 candidatas por índice.

#### SES · 1,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 11065.48 | 1.00× | 0.023 | 1231.35 | 152.2 | 100.00 | 100.00 | 16 / 14 |
| linear | Rust | 9430.26 | 1.00× | 0.021 | 1334.71 | 151.0 | 100.00 | 100.00 | 16 / 14 |
| kd | C++ | 3399.89 | 0.31× | 0.029 | 837.87 | 158.2 | 100.00 | 100.00 | 16 / 14 |
| kd | Rust | 5173.56 | 0.55× | 0.024 | 1057.98 | 159.7 | 100.00 | 100.00 | 16 / 14 |
| vp | C++ | 3084.36 | 0.28× | 0.071 | 391.91 | 155.8 | 100.00 | 100.00 | 16 / 14 |
| vp | Rust | 3882.47 | 0.41× | 0.048 | 566.88 | 159.6 | 100.00 | 100.00 | 16 / 14 |
| bk | C++ | 1285.30 | 0.12× | 0.042 | 481.03 | 155.0 | 100.00 | 100.00 | 16 / 14 |
| bk | Rust | 1898.80 | 0.20× | 0.039 | 574.76 | 156.6 | 100.00 | 100.00 | 16 / 14 |
| mvp | C++ | 4023.83 | 0.36× | 0.053 | 523.77 | 158.9 | 100.00 | 100.00 | 16 / 14 |
| mvp | Rust | 5758.46 | 0.61× | 0.036 | 774.30 | 158.1 | 100.00 | 100.00 | 16 / 14 |
| lc | C++ | 4689.07 | 0.42× | 0.055 | 521.55 | 157.9 | 100.00 | 100.00 | 16 / 14 |
| lc | Rust | 5471.25 | 0.58× | 0.035 | 779.07 | 157.9 | 100.00 | 100.00 | 16 / 14 |
| laesa | C++ | 2722.49 | 0.25× | 0.031 | 744.87 | 156.2 | 99.99 | 100.00 | 16 / 14 |
| laesa | Rust | 3194.70 | 0.34× | 0.025 | 923.73 | 154.0 | 99.99 | 100.00 | 16 / 14 |
| perm | C++ | 3362.83 | 0.30× | 0.108 | 272.24 | 161.0 | 5.09 | 81.88 | 16 / 14 |
| perm | Rust | 3183.30 | 0.34× | 0.076 | 371.79 | 162.7 | 5.09 | 81.88 | 16 / 14 |
| cascade | C++ | 2603.01 | 0.24× | 0.117 | 248.31 | 159.4 | 6.40 | 93.12 | 16 / 14 |
| cascade | Rust | 2064.84 | 0.22× | 0.108 | 259.02 | 166.0 | 6.40 | 93.12 | 16 / 14 |

#### SES · 10,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 1207.64 | 1.00× | 0.193 | 145.85 | 152.4 | 100.00 | 100.00 | 16 / 14 |
| linear | Rust | 910.38 | 1.00× | 0.149 | 173.45 | 151.0 | 100.00 | 100.00 | 16 / 14 |
| kd | C++ | 355.39 | 0.29× | 0.243 | 96.01 | 158.6 | 100.00 | 100.00 | 16 / 14 |
| kd | Rust | 506.61 | 0.56× | 0.218 | 113.65 | 160.0 | 100.00 | 100.00 | 16 / 14 |
| vp | C++ | 290.81 | 0.24× | 0.670 | 41.04 | 158.8 | 100.00 | 100.00 | 16 / 14 |
| vp | Rust | 373.09 | 0.41× | 0.433 | 61.67 | 161.3 | 100.00 | 100.00 | 16 / 14 |
| bk | C++ | 145.51 | 0.12× | 0.381 | 53.27 | 156.2 | 100.00 | 100.00 | 16 / 14 |
| bk | Rust | 198.54 | 0.22× | 0.325 | 65.85 | 156.6 | 100.00 | 100.00 | 16 / 14 |
| mvp | C++ | 388.30 | 0.32× | 0.464 | 58.55 | 158.9 | 100.00 | 100.00 | 16 / 14 |
| mvp | Rust | 498.63 | 0.55× | 0.286 | 91.35 | 159.3 | 100.00 | 100.00 | 16 / 14 |
| lc | C++ | 458.54 | 0.38× | 0.514 | 54.84 | 158.0 | 100.00 | 100.00 | 16 / 14 |
| lc | Rust | 537.75 | 0.59× | 0.277 | 95.18 | 159.4 | 100.00 | 100.00 | 16 / 14 |
| laesa | C++ | 271.83 | 0.23× | 0.253 | 86.34 | 156.2 | 100.00 | 100.00 | 16 / 14 |
| laesa | Rust | 337.67 | 0.37× | 0.218 | 102.45 | 154.1 | 100.00 | 100.00 | 16 / 14 |
| perm | C++ | 307.13 | 0.25× | 1.029 | 28.25 | 161.0 | 5.09 | 84.38 | 16 / 14 |
| perm | Rust | 309.46 | 0.34× | 0.704 | 39.62 | 162.9 | 5.09 | 84.38 | 16 / 14 |
| cascade | C++ | 253.89 | 0.21× | 1.080 | 26.53 | 159.4 | 6.40 | 97.50 | 16 / 14 |
| cascade | Rust | 195.05 | 0.21× | 1.019 | 27.05 | 167.0 | 6.40 | 97.50 | 16 / 14 |

#### SES · 100,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 120.84 | 1.00× | 1.897 | 14.80 | 152.4 | 100.00 | 100.00 | 16 / 14 |
| linear | Rust | 90.33 | 1.00× | 1.420 | 18.04 | 151.0 | 100.00 | 100.00 | 16 / 14 |
| kd | C++ | 38.19 | 0.32× | 2.405 | 9.87 | 158.6 | 100.00 | 100.00 | 16 / 14 |
| kd | Rust | 50.20 | 0.56× | 2.136 | 11.54 | 160.0 | 100.00 | 100.00 | 16 / 14 |
| vp | C++ | 28.48 | 0.24× | 6.647 | 4.12 | 158.8 | 100.00 | 100.00 | 16 / 14 |
| vp | Rust | 35.94 | 0.40× | 4.122 | 6.38 | 161.3 | 100.00 | 100.00 | 16 / 14 |
| bk | C++ | 15.21 | 0.13× | 3.870 | 5.36 | 156.2 | 100.00 | 100.00 | 16 / 14 |
| bk | Rust | 20.67 | 0.23× | 3.165 | 6.79 | 156.6 | 100.00 | 100.00 | 16 / 14 |
| mvp | C++ | 40.82 | 0.34× | 4.517 | 6.04 | 158.9 | 100.00 | 100.00 | 16 / 14 |
| mvp | Rust | 47.73 | 0.53× | 2.816 | 9.18 | 159.3 | 100.00 | 100.00 | 16 / 14 |
| lc | C++ | 44.41 | 0.37× | 5.117 | 5.48 | 158.0 | 100.00 | 100.00 | 16 / 14 |
| lc | Rust | 52.56 | 0.58× | 2.735 | 9.57 | 159.4 | 100.00 | 100.00 | 16 / 14 |
| laesa | C++ | 28.54 | 0.24× | 2.371 | 9.16 | 156.2 | 100.00 | 100.00 | 16 / 14 |
| laesa | Rust | 31.30 | 0.35× | 2.128 | 10.16 | 154.1 | 100.00 | 100.00 | 16 / 14 |
| perm | C++ | 28.19 | 0.23× | 10.166 | 2.83 | 161.0 | 5.09 | 83.12 | 16 / 14 |
| perm | Rust | 32.18 | 0.36× | 7.121 | 3.94 | 162.9 | 5.09 | 83.12 | 16 / 14 |
| cascade | C++ | 26.35 | 0.22× | 10.671 | 2.69 | 159.4 | 6.40 | 100.00 | 16 / 14 |
| cascade | Rust | 19.01 | 0.21× | 10.261 | 2.68 | 167.0 | 6.40 | 100.00 | 16 / 14 |

### SFS con pistas completas

999 pistas originales y el resto sintéticas. Lote de 32 consultas, particiones de 250 pistas, 8 hilos, ruta neon. Cascada con hasta 16 candidatas por índice.

#### SFS · 1,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 496.54 | 1.00× | 0.011 | 422.50 | 197.5 | 100.00 | 100.00 | 16 / 11 |
| linear | Rust | 529.19 | 1.00× | 0.006 | 478.38 | 166.1 | 100.00 | 100.00 | 16 / 11 |
| kd | C++ | 325.83 | 0.66× | 0.031 | 248.17 | 199.3 | 100.00 | 100.00 | 16 / 11 |
| kd | Rust | 401.94 | 0.76× | 0.021 | 317.69 | 206.3 | 100.00 | 100.00 | 16 / 11 |
| vp | C++ | 341.49 | 0.69× | 0.210 | 105.29 | 198.2 | 94.96 | 100.00 | 16 / 11 |
| vp | Rust | 444.97 | 0.84× | 0.171 | 131.59 | 205.6 | 94.96 | 100.00 | 16 / 11 |
| bk | C++ | 338.44 | 0.68× | 0.082 | 181.59 | 196.3 | 97.73 | 100.00 | 16 / 11 |
| bk | Rust | 314.89 | 0.60× | 0.076 | 180.17 | 195.8 | 97.73 | 100.00 | 16 / 11 |
| mvp | C++ | 490.10 | 0.99× | 0.127 | 166.51 | 207.3 | 95.00 | 100.00 | 16 / 11 |
| mvp | Rust | 470.82 | 0.89× | 0.099 | 191.50 | 196.6 | 95.00 | 100.00 | 16 / 11 |
| lc | C++ | 445.68 | 0.90× | 0.274 | 92.46 | 183.9 | 97.62 | 100.00 | 16 / 11 |
| lc | Rust | 468.90 | 0.89× | 0.253 | 99.52 | 186.5 | 98.03 | 100.00 | 16 / 11 |
| laesa | C++ | 409.24 | 0.82× | 0.192 | 118.41 | 195.3 | 90.90 | 100.00 | 16 / 11 |
| laesa | Rust | 506.99 | 0.96× | 0.177 | 133.14 | 201.7 | 90.90 | 100.00 | 16 / 11 |
| perm | C++ | 2517.69 | 5.07× | 0.500 | 62.46 | 209.6 | 5.09 | 80.62 | 16 / 6 |
| perm | Rust | 1389.99 | 2.63× | 0.483 | 63.29 | 209.5 | 5.09 | 80.62 | 16 / 6 |
| cascade | C++ | 1413.77 | 2.85× | 0.203 | 141.96 | 224.9 | 6.40 | 88.12 | 16 / 10 |
| cascade | Rust | 1180.35 | 2.23× | 0.207 | 136.55 | 225.9 | 6.40 | 88.12 | 16 / 10 |

#### SFS · 10,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 49.34 | 1.00× | 0.079 | 43.96 | 199.4 | 100.00 | 100.00 | 16 / 11 |
| linear | Rust | 54.22 | 1.00× | 0.033 | 51.36 | 167.3 | 100.00 | 100.00 | 16 / 11 |
| kd | C++ | 37.54 | 0.76× | 0.284 | 28.15 | 199.3 | 100.00 | 100.00 | 16 / 11 |
| kd | Rust | 40.08 | 0.74× | 0.152 | 33.68 | 208.8 | 100.00 | 100.00 | 16 / 11 |
| vp | C++ | 33.12 | 0.67× | 1.956 | 10.95 | 198.2 | 99.39 | 100.00 | 16 / 11 |
| vp | Rust | 44.27 | 0.82× | 1.636 | 13.57 | 208.6 | 99.39 | 100.00 | 16 / 11 |
| bk | C++ | 34.12 | 0.69× | 0.760 | 18.84 | 196.3 | 99.63 | 100.00 | 16 / 11 |
| bk | Rust | 35.77 | 0.66× | 0.717 | 19.85 | 195.8 | 99.63 | 100.00 | 16 / 11 |
| mvp | C++ | 47.06 | 0.95× | 1.233 | 16.73 | 207.5 | 99.40 | 100.00 | 16 / 11 |
| mvp | Rust | 48.63 | 0.90× | 0.972 | 19.63 | 196.6 | 99.40 | 100.00 | 16 / 11 |
| lc | C++ | 43.64 | 0.88× | 2.782 | 9.10 | 187.4 | 99.75 | 100.00 | 16 / 11 |
| lc | Rust | 45.88 | 0.85× | 2.565 | 9.81 | 188.4 | 99.79 | 100.00 | 16 / 11 |
| laesa | C++ | 40.44 | 0.82× | 1.855 | 12.09 | 195.3 | 98.60 | 100.00 | 16 / 11 |
| laesa | Rust | 46.58 | 0.86× | 1.779 | 12.97 | 201.7 | 98.60 | 100.00 | 16 / 11 |
| perm | C++ | 241.30 | 4.89× | 5.122 | 6.09 | 209.6 | 5.09 | 88.12 | 16 / 6 |
| perm | Rust | 227.17 | 4.19× | 4.851 | 6.41 | 209.5 | 5.09 | 88.12 | 16 / 6 |
| cascade | C++ | 155.94 | 3.16× | 1.981 | 14.64 | 225.2 | 6.40 | 91.88 | 16 / 10 |
| cascade | Rust | 124.36 | 2.29× | 1.951 | 14.49 | 225.9 | 6.40 | 91.88 | 16 / 10 |

#### SFS · 100,000 pistas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 4.83 | 1.00× | 0.794 | 4.31 | 199.4 | 100.00 | 100.00 | 16 / 8 |
| linear | Rust | 5.43 | 1.00× | 0.311 | 5.15 | 167.3 | 100.00 | 100.00 | 16 / 8 |
| kd | C++ | 3.76 | 0.78× | 2.814 | 2.83 | 199.3 | 100.00 | 100.00 | 16 / 8 |
| kd | Rust | 3.95 | 0.73× | 1.610 | 3.30 | 208.8 | 100.00 | 100.00 | 16 / 8 |
| vp | C++ | 3.43 | 0.71× | 19.497 | 1.11 | 198.2 | 99.84 | 100.00 | 16 / 8 |
| vp | Rust | 4.77 | 0.88× | 15.916 | 1.41 | 208.6 | 99.84 | 100.00 | 16 / 8 |
| bk | C++ | 3.42 | 0.71× | 7.513 | 1.90 | 196.3 | 99.84 | 100.00 | 16 / 8 |
| bk | Rust | 3.69 | 0.68× | 7.036 | 2.04 | 195.8 | 99.84 | 100.00 | 16 / 8 |
| mvp | C++ | 4.61 | 0.96× | 12.249 | 1.67 | 207.5 | 99.84 | 100.00 | 16 / 8 |
| mvp | Rust | 4.91 | 0.91× | 9.812 | 1.96 | 196.6 | 99.84 | 100.00 | 16 / 8 |
| lc | C++ | 4.34 | 0.90× | 27.819 | 0.91 | 187.4 | 99.96 | 100.00 | 16 / 8 |
| lc | Rust | 4.60 | 0.85× | 25.778 | 0.98 | 188.4 | 99.97 | 100.00 | 16 / 8 |
| laesa | C++ | 4.00 | 0.83× | 18.702 | 1.20 | 195.3 | 99.32 | 100.00 | 16 / 8 |
| laesa | Rust | 4.49 | 0.83× | 17.572 | 1.30 | 201.7 | 99.32 | 100.00 | 16 / 8 |
| perm | C++ | 24.32 | 5.04× | 50.542 | 0.62 | 209.6 | 5.09 | 91.25 | 16 / 6 |
| perm | Rust | 24.55 | 4.52× | 48.221 | 0.65 | 209.5 | 5.09 | 91.25 | 16 / 6 |
| cascade | C++ | 15.85 | 3.29× | 19.894 | 1.46 | 225.2 | 6.40 | 96.25 | 16 / 8 |
| cascade | Rust | 12.56 | 2.32× | 18.988 | 1.49 | 225.9 | 6.40 | 96.25 | 16 / 8 |

## Control con un índice global

Con una sola ventana SES por entrada, la lista de clusters de Rust sí
superó al recorrido lineal de Rust a 100 000 ventanas. Midió 9 926 frente
a 6 475 consultas/s (1,53×), aunque ambos evaluaron el 100 % de las distancias.
El recorrido lineal primero guarda un mínimo por pista y luego selecciona los
cinco mejores. Con una sola ventana por pista ese paso pierde su utilidad.
Esta diferencia de trabajo puede influir en la comparación incluso sin poda.
En C++ con 100 000 ventanas SES ganó el recorrido exhaustivo.

En SFS, el pico residente de la búsqueda lineal creció de 209,8 a 660,7 MiB
en C++ y de 215,1 a 548,3 MiB en Rust entre 10 000 y 100 000 ventanas.
La matriz de 100 000 ventanas independientes ocupa por sí sola 457,8 MiB
en ambos motores. El sistema tenía poca RAM libre. Trataría los picos como
observaciones del proceso y evitaría extrapolar la diferencia entre motores.

A 100 000 ventanas SFS, LAESA en C++ descartó alrededor del 15 % de los
puntos y llegó a 332,63 consultas/s, frente a 244,08 del recorrido lineal.
Rust no mostró esa ventaja con LAESA. La cascada procesó más de 1 200
consultas/s en ambos motores, con solo un 50 % de recall@5 al conservar
64 ventanas de 100 000. La diferencia frente a la selección de 16 pistas
por partición muestra la importancia de especificar el presupuesto y la
unidad de búsqueda en los índices aproximados.

### SES con ventanas reales

Índice global de ventanas reales de 999 pistas, 32 consultas, 8 hilos, ruta neon. Cascada con hasta 64 candidatas por índice.

#### SES · 10,000 ventanas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 80250.77 | 1.00× | 0.001 | 21815.71 | 103.0 | 100.00 | 100.00 | 14 / 13 |
| linear | Rust | 51350.61 | 1.00× | 0.002 | 11741.50 | 105.4 | 100.00 | 100.00 | 14 / 13 |
| kd | C++ | 44454.76 | 0.55× | 0.001 | 16055.53 | 114.9 | 100.00 | 100.00 | 14 / 13 |
| kd | Rust | 60405.86 | 1.18× | 0.001 | 21829.36 | 114.0 | 100.00 | 100.00 | 14 / 13 |
| vp | C++ | 54630.82 | 0.68× | 0.004 | 7255.82 | 102.0 | 100.00 | 100.00 | 14 / 13 |
| vp | Rust | 65339.47 | 1.27× | 0.003 | 9193.97 | 106.6 | 100.00 | 100.00 | 14 / 13 |
| bk | C++ | 31571.13 | 0.39× | 0.002 | 10031.48 | 113.0 | 100.00 | 100.00 | 14 / 13 |
| bk | Rust | 35857.68 | 0.70× | 0.003 | 8742.08 | 114.8 | 100.00 | 100.00 | 14 / 13 |
| mvp | C++ | 57549.61 | 0.72× | 0.003 | 9921.97 | 96.1 | 100.00 | 100.00 | 14 / 13 |
| mvp | Rust | 52696.58 | 1.03× | 0.002 | 14268.99 | 103.0 | 100.00 | 100.00 | 14 / 13 |
| lc | C++ | 96518.69 | 1.20× | 0.002 | 14314.47 | 114.0 | 100.00 | 100.00 | 14 / 13 |
| lc | Rust | 63308.81 | 1.23× | 0.001 | 24520.27 | 113.8 | 100.00 | 100.00 | 14 / 13 |
| laesa | C++ | 38203.25 | 0.48× | 0.005 | 5755.05 | 113.5 | 100.00 | 100.00 | 14 / 13 |
| laesa | Rust | 53325.87 | 1.04× | 0.001 | 18475.75 | 112.3 | 100.00 | 100.00 | 14 / 13 |
| perm | C++ | 47663.37 | 0.59× | 0.007 | 4054.95 | 113.2 | 5.32 | 71.25 | 13 / 13 |
| perm | Rust | 34834.67 | 0.68× | 0.005 | 5372.96 | 113.8 | 5.32 | 71.25 | 13 / 13 |
| cascade | C++ | 6430.81 | 0.08× | 0.008 | 2459.83 | 117.5 | 0.64 | 98.12 | 14 / 13 |
| cascade | Rust | 5893.05 | 0.11× | 0.007 | 2649.95 | 114.6 | 0.64 | 98.12 | 14 / 13 |

#### SES · 100,000 ventanas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 7464.79 | 1.00× | 0.017 | 1532.55 | 182.4 | 100.00 | 100.00 | 14 / 11 |
| linear | Rust | 6475.39 | 1.00× | 0.010 | 2200.86 | 183.6 | 100.00 | 100.00 | 14 / 11 |
| kd | C++ | 4301.12 | 0.58× | 0.018 | 1264.37 | 193.6 | 100.00 | 100.00 | 14 / 11 |
| kd | Rust | 8545.68 | 1.32× | 0.015 | 1674.53 | 179.1 | 100.00 | 100.00 | 14 / 11 |
| vp | C++ | 3757.96 | 0.50× | 0.056 | 492.56 | 171.9 | 100.00 | 100.00 | 14 / 11 |
| vp | Rust | 7614.14 | 1.18× | 0.035 | 821.67 | 167.5 | 100.00 | 100.00 | 14 / 11 |
| bk | C++ | 556.94 | 0.07× | 0.032 | 355.76 | 201.4 | 100.00 | 100.00 | 14 / 11 |
| bk | Rust | 1076.06 | 0.17× | 0.027 | 567.23 | 181.5 | 100.00 | 100.00 | 14 / 11 |
| mvp | C++ | 3757.45 | 0.50× | 0.045 | 597.78 | 169.5 | 100.00 | 100.00 | 14 / 11 |
| mvp | Rust | 5383.58 | 0.83× | 0.028 | 940.05 | 162.3 | 100.00 | 100.00 | 14 / 11 |
| lc | C++ | 4697.62 | 0.63× | 0.085 | 349.62 | 191.0 | 100.00 | 100.00 | 14 / 11 |
| lc | Rust | 9925.94 | 1.53× | 0.045 | 659.77 | 180.2 | 100.00 | 100.00 | 14 / 11 |
| laesa | C++ | 3936.99 | 0.53× | 0.018 | 1238.95 | 208.0 | 100.00 | 100.00 | 14 / 11 |
| laesa | Rust | 5336.11 | 0.82× | 0.015 | 1559.61 | 188.1 | 100.00 | 100.00 | 14 / 11 |
| perm | C++ | 3375.28 | 0.45× | 0.078 | 364.13 | 209.8 | 5.03 | 79.38 | 13 / 11 |
| perm | Rust | 4416.89 | 0.68× | 0.052 | 538.15 | 209.9 | 5.03 | 79.38 | 13 / 11 |
| cascade | C++ | 1460.19 | 0.20× | 0.087 | 293.44 | 158.1 | 0.06 | 91.88 | 14 / 11 |
| cascade | Rust | 2032.10 | 0.31× | 0.072 | 363.12 | 181.8 | 0.06 | 91.88 | 14 / 11 |

### SFS con ventanas reales

Índice global de ventanas reales de 999 pistas, 32 consultas, 8 hilos, ruta neon. Cascada con hasta 64 candidatas por índice.

#### SFS · 10,000 ventanas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 3478.83 | 1.00× | 0.001 | 3229.75 | 209.8 | 100.00 | 100.00 | 16 / 12 |
| linear | Rust | 3681.05 | 1.00× | 0.000 | 3514.57 | 215.1 | 100.00 | 100.00 | 16 / 12 |
| kd | C++ | 1165.36 | 0.33× | 0.005 | 976.36 | 214.8 | 100.00 | 100.00 | 16 / 12 |
| kd | Rust | 1320.55 | 0.36× | 0.002 | 1224.03 | 214.8 | 100.00 | 100.00 | 16 / 12 |
| vp | C++ | 1317.72 | 0.38× | 0.029 | 601.89 | 214.4 | 92.86 | 100.00 | 16 / 12 |
| vp | Rust | 1244.83 | 0.34× | 0.026 | 624.46 | 213.5 | 92.86 | 100.00 | 16 / 12 |
| bk | C++ | 1378.87 | 0.40× | 0.008 | 1039.06 | 215.7 | 98.74 | 100.00 | 16 / 12 |
| bk | Rust | 1494.09 | 0.41× | 0.007 | 1110.23 | 213.9 | 98.74 | 100.00 | 16 / 12 |
| mvp | C++ | 1136.65 | 0.33× | 0.015 | 742.90 | 214.9 | 92.75 | 100.00 | 16 / 12 |
| mvp | Rust | 1288.48 | 0.35× | 0.010 | 923.10 | 214.7 | 92.75 | 100.00 | 16 / 12 |
| lc | C++ | 1195.04 | 0.34× | 0.025 | 620.15 | 214.4 | 99.36 | 100.00 | 16 / 12 |
| lc | Rust | 1539.06 | 0.42× | 0.028 | 657.65 | 214.5 | 98.40 | 100.00 | 16 / 12 |
| laesa | C++ | 5206.78 | 1.50× | 0.019 | 1256.00 | 215.1 | 84.20 | 100.00 | 16 / 12 |
| laesa | Rust | 3532.24 | 0.96× | 0.020 | 1105.59 | 199.3 | 84.20 | 100.00 | 16 / 12 |
| perm | C++ | 8538.55 | 2.45× | 0.049 | 611.46 | 214.7 | 5.32 | 68.75 | 16 / 6 |
| perm | Rust | 13438.56 | 3.65× | 0.043 | 708.54 | 214.7 | 5.32 | 68.75 | 16 / 6 |
| cascade | C++ | 5734.21 | 1.65× | 0.020 | 1263.90 | 219.5 | 0.64 | 71.88 | 16 / 9 |
| cascade | Rust | 4638.49 | 1.26× | 0.024 | 1039.92 | 215.4 | 0.64 | 71.88 | 16 / 9 |

#### SFS · 100,000 ventanas

| Índice | Motor | Consultas/s | vs. lineal | Construcción (s) | Con construcción (q/s) | Pico (MiB) | Distancias (%) | Recall@5 (%) | Aciertos limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 244.08 | 1.00× | 0.006 | 234.12 | 660.7 | 100.00 | 100.00 | 16 / 10 |
| linear | Rust | 287.82 | 1.00× | 0.003 | 281.22 | 548.3 | 100.00 | 100.00 | 16 / 10 |
| kd | C++ | 101.70 | 0.42× | 0.100 | 77.25 | 634.1 | 100.00 | 100.00 | 16 / 10 |
| kd | Rust | 98.94 | 0.34× | 0.152 | 67.26 | 673.2 | 100.00 | 100.00 | 16 / 10 |
| vp | C++ | 104.44 | 0.43× | 0.616 | 34.68 | 642.3 | 89.61 | 100.00 | 16 / 10 |
| vp | Rust | 102.82 | 0.36× | 0.631 | 33.97 | 621.5 | 89.61 | 100.00 | 16 / 10 |
| bk | C++ | 92.06 | 0.38× | 0.479 | 38.71 | 527.3 | 97.25 | 100.00 | 16 / 10 |
| bk | Rust | 104.53 | 0.36× | 0.259 | 56.63 | 679.3 | 97.25 | 100.00 | 16 / 10 |
| mvp | C++ | 104.22 | 0.43× | 0.383 | 46.34 | 631.2 | 86.87 | 100.00 | 16 / 10 |
| mvp | Rust | 105.14 | 0.37× | 0.367 | 47.63 | 614.7 | 86.87 | 100.00 | 16 / 10 |
| lc | C++ | 102.88 | 0.42× | 3.104 | 9.37 | 614.0 | 94.59 | 100.00 | 16 / 10 |
| lc | Rust | 98.77 | 0.34× | 3.152 | 9.21 | 640.0 | 95.78 | 100.00 | 16 / 10 |
| laesa | C++ | 332.63 | 1.36× | 0.296 | 81.65 | 631.4 | 84.88 | 100.00 | 16 / 10 |
| laesa | Rust | 250.93 | 0.87× | 0.362 | 65.38 | 597.0 | 84.88 | 100.00 | 16 / 10 |
| perm | C++ | 1123.51 | 4.60× | 0.727 | 42.37 | 650.1 | 5.03 | 71.88 | 16 / 7 |
| perm | Rust | 1201.34 | 4.17× | 0.642 | 47.88 | 593.3 | 5.03 | 71.88 | 16 / 7 |
| cascade | C++ | 1200.31 | 4.92× | 0.231 | 124.30 | 660.6 | 0.06 | 50.00 | 16 / 7 |
| cascade | Rust | 1621.76 | 5.63× | 0.360 | 84.31 | 648.3 | 0.06 | 50.00 | 16 / 7 |

## Reproducción

Instala ambas extensiones según el [README](../README.md) y prepara los dos
ensayos locales de [MiniShazam](motores.md#repetir-la-medición). En cada
carpeta deben estar `catalog.npz`, `queries.npz` y `trial.json`. El programa
requiere huellas de igual longitud. Usa una salida nueva por experimento.

```bash
for fp in ses sfs; do
  python examples/scale.py "data/app-$fp" "data/scale-$fp"
  python examples/scale.py "data/app-$fp" "data/clips-$fp" \
    --sizes 10000 100000 --clips --candidates 64
done
```

El modo por particiones también guarda el punto de control de 1 000 pistas
(999 originales y un distractor). Para una prueba breve con las mismas
consultas usa `--sizes 1000 10000 --indexes linear vp cascade`. El orden
entre procesos puede variar. El ensayo publicado alternó las dos huellas
para cada método. Los métodos se ejecutan sucesivamente en ambos casos.

Añade `--audit` a cada orden para volver a cotejar los archivos de salida sin
repetir las búsquedas. El programa genera `scale.md` y conserva en local los
JSON por motor y las posiciones, inicios y distancias por consulta en NPZ.
La comprobación exige igualdad de orden e inicio entre motores y entre cada
índice exacto y el exhaustivo. Para las distancias SES exige igualdad y para
SFS admite tolerancias absoluta y relativa de 10⁻¹².

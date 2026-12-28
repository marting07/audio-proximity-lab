# Índices globales de audio con mmap

**Para SES mantendría el exhaustivo SIMD. Para SFS probaría HNSW si se
puede tolerar una pérdida de aciertos.** Abrir una tabla persistente tarda
milisegundos en este equipo. El tiempo de buscar depende mucho de cuántas
páginas del catálogo haya que leer. Para el millón de entradas, la matriz
SFS ocupa 28,61 GiB en un equipo con 16 GiB de RAM.

El estudio compara **un solo grafo HNSW y un solo índice IVF-PQ** por
huella y tamaño, con 700 000 o siete millones de anclas. Usamos las mismas
999 grabaciones reales, distractores sintéticos y 32 consultas del estudio
anterior. Los resultados siguientes distinguen el reconocimiento de la
grabación original de la recuperación de los vecinos del exhaustivo.

## Decisión por huella

![Rendimiento del segundo lote, aciertos, recall y pico residente en SES](global-ses.svg)

Con SES, SIMD identificó 30 de 32 recortes en ambos tamaños, incluidos
14 de los 16 con ruido. Al millón llegó a 35,37 consultas/s en C++ y
35,59 en Rust en la repetición, con un pico de unos 550 MiB. Incluso
con 12 800 candidatas, IVF-PQ acertó 9 y HNSW 5. Ambos gastaron más
memoria que el exhaustivo a ese presupuesto. Conservar el porcentaje de
bandas que cambian por trama no bastó para discriminar las pistas.

![Rendimiento del segundo lote, aciertos, recall y pico residente en SFS](global-sfs.svg)

Con SFS, el exhaustivo identificó 24 de 32 recortes a las dos escalas.
Acertó los 16 limpios y 8 con ruido. Con un límite de 4 096 candidatas
ocurrió lo siguiente.

- **A 100 000 pistas**, HNSW recuperó 152 de 160 vecinos y acertó 21
  recortes. IVF-PQ recuperó 144 y acertó 23. Un mayor recall de los
  cinco vecinos puede coexistir con menos identificaciones correctas.
- **Al millón**, HNSW recuperó 110 vecinos y acertó 19 recortes.
  IVF-PQ recuperó 93 y acertó 18. La fracción de pistas verificadas
  cayó diez veces al mantener el presupuesto. En C++, el rendimiento
  de HNSW en el segundo lote pasó de 122,79 a 121,47 consultas/s,
  mientras que la referencia pasó de 7,05 a 0,40. La aparente
  estabilidad de la velocidad de HNSW vino acompañada de menor recall.
- **La caché cambia la comparación.** En Rust, HNSW al millón pasó de
  6,58 a 79,31 consultas/s entre lotes. En C++, IVF-PQ pasó de 6,45
  a 96,89. El segundo proceso que lee el mismo catálogo puede aprovechar
  páginas del primero. Para dimensionar un servicio con consultas nuevas
  conviene medir más lotes independientes.

### Mismo número de pistas verificadas que en el estudio por particiones

En SFS, HNSW al 1,28 % recuperó 136 de 160 vecinos a 100 000 pistas y
145 al millón. En ambos casos identificó 20 de 32 recortes. Al millón,
con 12 800 candidatas, el [ensayo por particiones](ann.md#sfs)
había recuperado 148 vecinos e identificado 24 pistas. El nuevo diseño global
perdió cuatro aciertos frente a aquella configuración.

IVF-PQ al millón y con las mismas 12 800 candidatas recuperó 122 de
160 vecinos y acertó 19 consultas. Procesó 4,01 consultas/s en C++ y 6,49
en Rust en el segundo lote, frente a 1,80 y 2,25 de HNSW. Ambos índices
pueden ocupar más memoria residente que el exhaustivo cuando se accede
a muchas pistas dispersas.

El coste de pasar de 4 096 a 12 800 candidatas es especialmente alto para SFS
al millón. En Rust, HNSW pasó de 79,31 a 2,25 consultas/s en la repetición
y el pico residente pasó de 4 962 a 9 565 MiB. Se ganó un acierto y se
recuperaron 35 vecinos más. El conjunto de huellas que hay que volver a leer
crece con las candidatas. El mapeo evita cargar el archivo completo al abrirlo,
pero el sistema operativo sigue teniendo que leer las páginas que se consultan.

En una primera ejecución, IVF-PQ de Rust guardaba todas las distancias de
las listas sondeadas antes de seleccionar las mejores. Al limitar la cola,
el pico de SES al millón con 4 096 candidatas bajó de 3 405 a 651 MiB.
Se volvieron a medir las configuraciones IVF-PQ de ambos motores y se
verificó que sus resultados coincidieran con los anteriores.

### Comprobaciones

C++ y Rust produjeron archivos idénticos byte por byte en los ocho pares de
índices. Coincidieron en las 5 760 posiciones comparadas entre motores, con
los mismos inicios y las mismas distancias dentro de tolerancia. El auditor
recalculó las 11 520 posiciones de ambos motores con NumPy. La referencia
exhaustiva coincidió con la del ensayo por particiones en ambos tamaños y
huellas. También se probaron la lectura cruzada entre motores, la integridad
de los desplazamientos y la selección acotada de IVF-PQ frente a una
ordenación completa de las listas consultadas.

## Diseño del experimento

Se conservan los [donantes y las consultas del ensayo por particiones](ann.md#población-y-protocolo).
Las primeras 999 pistas son grabaciones de FMA Small procesadas por MiniShazam.
El resto son combinaciones sintéticas de cuatro trayectorias de seis bandas
Bark, con donantes distintos y sin las pistas de consulta. Los catálogos
comparten el prefijo de 100 000 entradas. Con la semilla 42 se eligieron
16 recortes de cinco segundos y sus 16 versiones con ruido blanco a 15 dB.
El experimento mide cómo crece el trabajo al ampliar esas huellas. La muestra
es pequeña y los distractores comparten material entre sí. Las tasas de acierto
no se pueden extrapolar a un millón de grabaciones independientes.

Cada pista contiene **136 inicios** y aporta **siete ventanas** equiespaciadas
a una sola estructura global. El recorrido exhaustivo compara 13,6 o 136 millones
de ventanas por consulta. HNSW e IVF-PQ eligen 64, 512 o 4 096 pistas de todo
el catálogo y verifican sus 136 inicios con el mismo código SIMD. Para el millón,
esos presupuestos representan el 0,0064 %, 0,0512 % y 0,4096 % del catálogo.
Añadimos un control al 1,28 % con 1 280 y 12 800 candidatas. Es la misma
fracción que con 64 por cada partición anterior de 5 000 pistas. También cambiaron los descriptores, la disposición
de las huellas y el recorrido de la referencia. Una diferencia entre estudios
no puede atribuirse únicamente al uso de mmap.

### Selección y verificación

- **SES** guarda en 24 bytes la proporción de las 24 bandas cuya entropía
  aumentó en cada trama. La consulta ensaya 23 desplazamientos entre −11
  y +11 tramas, con relleno de 128. Se intercalan propuestas por posición,
  empezando por el centro y alternando desplazamientos positivos y negativos.
  Si se repiten demasiadas pistas, se duplica la profundidad hasta cubrir el
  presupuesto. Este resumen conserva el orden temporal pero pierde la identidad
  de las bandas. Para verificar, se usa Hamming sobre los 576 bits originales.
- **SFS** promedia por separado las primeras 12 tramas y las 13 restantes.
  Cada mitad conserva 12 promedios de bandas adyacentes. Los 24 valores
  se cuantizan en bytes. Para verificar, se mide distancia euclídea sobre los
  600 valores originales de doble precisión.
- **HNSW** usa un grafo global con niveles geométricos, M de 8, hasta 16
  enlaces en la base, enlaces consecutivos adicionales para conectividad y
  `efConstruction=24`. El descenso voraz precede a una búsqueda de anchura
  inicial `max(96, 2 × profundidad)`, ampliada si faltan pistas distintas.
- **IVF-PQ** entrena 128 centroides y seis libros de 16 centroides de cuatro
  componentes sobre residuos. Usa 4 096 anclas equiespaciadas y cinco
  iteraciones de k-means entero. Sondea al menos cuatro celdas. En cada
  consulta mantiene una cola acotada de las mejores distancias asimétricas.
  Siete veces la profundidad solicitada basta para obtener suficientes
  pistas distintas, porque cada una aporta siete anclas.
- Los dos motores ordenan por distancia, número de pista y comienzo.
  Durante la búsqueda exhaustiva, cada hilo recorre un intervalo de pistas
  y compara toda la tanda de consultas antes de avanzar a la pista siguiente.
  En la búsqueda aproximada los hilos se reparten las consultas y recorren las
  candidatas en orden físico.

### Qué se persiste

NumPy mapea los archivos NPY en modo de solo lectura. Pybind11 y PyO3
prestan esas vistas a C++ y Rust durante cada llamada. Los motores construyen
y recorren el grafo y las listas con sus propias implementaciones. El lector
accede a los desplazamientos directamente, sin reconstruir nodos en el heap.
El mapa requiere un sistema de 64 bits con el mismo orden de bytes.
El formato actual admite huellas de igual duración, consultas de cinco
segundos y hasta 20 millones de anclas. Se debe abrir un directorio local de
confianza, completo e inmutable mientras haya lectores. Para actualizar el
catálogo, construye otra carpeta. Las tablas se publican mediante un enlace
al archivo completo y se rechaza sobrescribirlas.

| Archivo | 100 000 pistas (MiB) | Un millón (MiB) |
|---|---:|---:|
| Huellas SES compactas | 45,49 | 454,90 |
| Huellas SFS en float64 | 2 929,69 | 29 296,88 |
| Anclas compartidas por huella | 16,02 | 160,22 |
| Grafo HNSW por huella | 48,45 | 484,47 |
| Listas y centroides IVF-PQ por huella | 5,35 | 53,42 |

En producción basta un archivo por índice. Guardamos ambas versiones para
compararlas byte por byte. Los tiempos de construcción siguientes incluyen
la serialización y la sincronización de la tabla con el disco. Excluyen la
extracción y preparación compartida de huellas y anclas. Los constructores
de ambos lenguajes y ambas huellas se ejecutaron con solapamiento. Los tiempos
son orientativos y dependen de la carga concurrente.

| Huella | Pistas | HNSW C++ (s) | HNSW Rust (s) | IVF-PQ C++ (s) | IVF-PQ Rust (s) |
|---|---:|---:|---:|---:|---:|
| SES | 100 000 | 13,37 | 17,40 | 0,34 | 0,19 |
| SES | 1 000 000 | 346,95 | 284,24 | 3,22 | 1,67 |
| SFS | 100 000 | 15,12 | 14,65 | 0,33 | 0,19 |
| SFS | 1 000 000 | 279,68 | 239,26 | 3,05 | 1,78 |

## Cómo leer los resultados

En el Mac ARM64 con 16 GiB se usaron ocho hilos y SIMD NEON. Cada combinación
de motor, tamaño, huella, índice y presupuesto se midió en un proceso nuevo.
Los motores se midieron sucesivamente. Dentro del proceso se cronometra la
apertura y luego dos lotes idénticos de 32 consultas. La apertura excluye
importaciones y solo crea las vistas necesarias. La primera búsqueda puede
provocar fallos de página. La segunda puede beneficiarse de la caché del
sistema. No se purgó esa caché. Ninguna pasada garantiza un disco frío ni
que todo quepa en RAM. Dos lotes son insuficientes para interpretar pequeñas
diferencias de velocidad como una ventaja estable de un lenguaje.

- **q/s** mide consultas por segundo del lote, incluida la selección y la
  verificación. Las gráficas muestran el segundo lote. Estos tiempos excluyen
  extraer el WAV, construir el índice y abrir el mapa.
- **Pico** es el máximo de memoria residente del proceso hasta el segundo
  lote, incluyendo páginas de los archivos, Python, NumPy y temporales.
  La memoria residente varía con la presión de memoria del sistema. El
  tamaño del mapa en disco y la memoria privada son métricas diferentes.
- **Aciertos** cuenta identificaciones correctas de la pista de origen entre
  las 16 limpias y las 16 con ruido. **Coincide top 1** cuenta cuántas de las
  32 consultas devuelven la misma primera pista que el exhaustivo.
  **Recall@5** mide el solapamiento de los conjuntos de cinco pistas de
  cada consulta sobre 160 posibles coincidencias.

## SES

### SES · 100 000 entradas

| Índice | Motor | Apertura (ms) | Primer lote (q/s) | Segundo (q/s) | Pico (MiB) | Aciertos limpio / ruido | Coincide top 1 | Recall@5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 9.24 | 275.56 | 357.87 | 140.0 | 16 / 14 | 32 | 100.00 |
| linear | Rust | 5.32 | 352.00 | 333.82 | 140.6 | 16 / 14 | 32 | 100.00 |
| hnsw-64 | C++ | 6.72 | 500.73 | 1576.44 | 182.5 | 2 / 1 | 3 | 2.50 |
| hnsw-64 | Rust | 7.02 | 417.22 | 3287.33 | 184.0 | 2 / 1 | 3 | 2.50 |
| ivfpq-64 | C++ | 5.80 | 1828.66 | 3455.27 | 122.3 | 4 / 3 | 7 | 6.25 |
| ivfpq-64 | Rust | 8.42 | 2109.62 | 4275.72 | 124.7 | 4 / 3 | 7 | 6.25 |
| hnsw-512 | C++ | 4.67 | 1054.71 | 1168.40 | 207.2 | 2 / 2 | 4 | 5.00 |
| hnsw-512 | Rust | 5.48 | 1954.17 | 2502.00 | 208.8 | 2 / 2 | 4 | 5.00 |
| ivfpq-512 | C++ | 6.31 | 1507.79 | 1780.88 | 148.1 | 6 / 4 | 10 | 11.25 |
| ivfpq-512 | Rust | 5.73 | 1775.50 | 2093.81 | 152.0 | 6 / 4 | 10 | 11.25 |
| hnsw-4096 | C++ | 5.70 | 93.27 | 97.63 | 256.1 | 3 / 3 | 6 | 9.38 |
| hnsw-4096 | Rust | 4.68 | 125.34 | 130.40 | 281.6 | 3 / 3 | 6 | 9.38 |
| ivfpq-4096 | C++ | 5.24 | 159.17 | 162.71 | 190.8 | 9 / 6 | 15 | 26.25 |
| ivfpq-4096 | Rust | 8.07 | 174.04 | 179.44 | 248.4 | 9 / 6 | 15 | 26.25 |
| hnsw-1280 | C++ | 8.81 | 262.46 | 719.72 | 212.8 | 2 / 3 | 5 | 6.25 |
| hnsw-1280 | Rust | 6.05 | 1008.17 | 1164.72 | 214.7 | 2 / 3 | 5 | 6.25 |
| ivfpq-1280 | C++ | 5.79 | 915.52 | 998.13 | 151.2 | 7 / 6 | 13 | 16.25 |
| ivfpq-1280 | Rust | 6.17 | 1062.88 | 1174.77 | 161.4 | 7 / 6 | 13 | 16.25 |

### SES · 1 000 000 entradas

| Índice | Motor | Apertura (ms) | Primer lote (q/s) | Segundo (q/s) | Pico (MiB) | Aciertos limpio / ruido | Coincide top 1 | Recall@5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 5.04 | 22.51 | 35.37 | 549.2 | 16 / 14 | 32 | 100.00 |
| linear | Rust | 5.57 | 35.48 | 35.59 | 549.5 | 16 / 14 | 32 | 100.00 |
| hnsw-64 | C++ | 6.95 | 65.37 | 1125.59 | 726.3 | 1 / 1 | 2 | 1.25 |
| hnsw-64 | Rust | 6.36 | 54.41 | 2231.70 | 729.2 | 1 / 1 | 2 | 1.25 |
| ivfpq-64 | C++ | 8.18 | 197.35 | 535.48 | 178.8 | 1 / 1 | 2 | 1.88 |
| ivfpq-64 | Rust | 5.83 | 295.77 | 681.35 | 179.5 | 1 / 1 | 2 | 1.88 |
| hnsw-512 | C++ | 5.55 | 729.30 | 981.32 | 887.5 | 1 / 1 | 2 | 1.25 |
| hnsw-512 | Rust | 7.05 | 992.69 | 1785.97 | 890.2 | 1 / 1 | 2 | 1.25 |
| ivfpq-512 | C++ | 5.36 | 123.98 | 439.96 | 340.9 | 1 / 2 | 3 | 2.50 |
| ivfpq-512 | Rust | 5.06 | 496.79 | 550.67 | 345.5 | 1 / 2 | 3 | 2.50 |
| hnsw-4096 | C++ | 5.69 | 146.82 | 215.87 | 1209.2 | 2 / 2 | 4 | 5.00 |
| hnsw-4096 | Rust | 5.83 | 167.88 | 276.95 | 1216.6 | 2 / 2 | 4 | 5.00 |
| ivfpq-4096 | C++ | 5.27 | 62.33 | 193.55 | 616.0 | 5 / 3 | 8 | 10.62 |
| ivfpq-4096 | Rust | 10.63 | 219.61 | 236.10 | 650.9 | 5 / 3 | 8 | 10.62 |
| hnsw-12800 | C++ | 7.11 | 25.19 | 70.31 | 1271.5 | 2 / 3 | 5 | 9.38 |
| hnsw-12800 | Rust | 5.90 | 78.73 | 91.75 | 1298.8 | 2 / 3 | 5 | 9.38 |
| ivfpq-12800 | C++ | 6.50 | 79.62 | 88.47 | 671.6 | 5 / 4 | 9 | 13.12 |
| ivfpq-12800 | Rust | 5.90 | 98.91 | 104.78 | 748.3 | 5 / 4 | 9 | 13.12 |

## SFS

### SFS · 100 000 entradas

| Índice | Motor | Apertura (ms) | Primer lote (q/s) | Segundo (q/s) | Pico (MiB) | Aciertos limpio / ruido | Coincide top 1 | Recall@5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 6.24 | 4.77 | 7.05 | 3028.6 | 16 / 8 | 32 | 100.00 |
| linear | Rust | 6.28 | 7.09 | 7.26 | 3030.0 | 16 / 8 | 32 | 100.00 |
| hnsw-64 | C++ | 6.25 | 729.29 | 6858.43 | 229.2 | 13 / 4 | 19 | 35.00 |
| hnsw-64 | Rust | 10.31 | 573.83 | 7546.87 | 230.3 | 13 / 4 | 19 | 35.00 |
| ivfpq-64 | C++ | 6.28 | 271.57 | 5127.52 | 187.6 | 13 / 1 | 16 | 20.62 |
| ivfpq-64 | Rust | 10.41 | 3135.81 | 6666.67 | 188.0 | 13 / 1 | 16 | 20.62 |
| hnsw-512 | C++ | 5.05 | 677.34 | 1005.47 | 672.0 | 15 / 5 | 27 | 70.62 |
| hnsw-512 | Rust | 5.04 | 698.44 | 1094.93 | 671.4 | 15 / 5 | 27 | 70.62 |
| ivfpq-512 | C++ | 7.69 | 54.74 | 907.58 | 632.8 | 13 / 3 | 22 | 53.12 |
| ivfpq-512 | Rust | 5.76 | 909.15 | 1168.96 | 634.4 | 13 / 3 | 22 | 53.12 |
| hnsw-4096 | C++ | 5.38 | 113.89 | 122.79 | 1964.0 | 15 / 6 | 29 | 95.00 |
| hnsw-4096 | Rust | 6.80 | 125.01 | 138.75 | 1960.0 | 15 / 6 | 29 | 95.00 |
| ivfpq-4096 | C++ | 5.65 | 16.38 | 143.11 | 1960.9 | 16 / 7 | 30 | 90.00 |
| ivfpq-4096 | Rust | 5.53 | 137.42 | 156.11 | 1975.8 | 16 / 7 | 30 | 90.00 |
| hnsw-1280 | C++ | 7.12 | 23.20 | 223.65 | 1138.2 | 15 / 5 | 27 | 85.00 |
| hnsw-1280 | Rust | 7.91 | 356.10 | 454.12 | 1136.6 | 15 / 5 | 27 | 85.00 |
| ivfpq-1280 | C++ | 6.33 | 398.40 | 473.74 | 1130.1 | 13 / 4 | 23 | 69.38 |
| ivfpq-1280 | Rust | 1.30 | 68.29 | 408.54 | 1133.5 | 13 / 4 | 23 | 69.38 |

### SFS · 1 000 000 entradas

| Índice | Motor | Apertura (ms) | Primer lote (q/s) | Segundo (q/s) | Pico (MiB) | Aciertos limpio / ruido | Coincide top 1 | Recall@5 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 6.40 | 0.42 | 0.40 | 6817.8 | 16 / 8 | 32 | 100.00 |
| linear | Rust | 6.99 | 0.42 | 0.41 | 6813.7 | 16 / 8 | 32 | 100.00 |
| hnsw-64 | C++ | 6.08 | 276.52 | 6366.89 | 417.3 | 13 / 2 | 16 | 16.88 |
| hnsw-64 | Rust | 8.86 | 91.68 | 6331.72 | 417.7 | 13 / 2 | 16 | 16.88 |
| ivfpq-64 | C++ | 10.01 | 237.31 | 3054.02 | 212.5 | 11 / 1 | 13 | 13.12 |
| ivfpq-64 | Rust | 4.43 | 897.06 | 4507.23 | 213.0 | 11 / 1 | 13 | 13.12 |
| hnsw-512 | C++ | 6.38 | 107.36 | 944.22 | 1206.3 | 13 / 4 | 22 | 35.62 |
| hnsw-512 | Rust | 5.30 | 34.67 | 941.63 | 1183.1 | 13 / 4 | 22 | 35.62 |
| ivfpq-512 | C++ | 4.36 | 43.93 | 951.50 | 808.0 | 13 / 1 | 17 | 25.62 |
| ivfpq-512 | Rust | 5.78 | 783.96 | 1017.14 | 809.1 | 13 / 1 | 17 | 25.62 |
| hnsw-4096 | C++ | 6.03 | 36.96 | 121.47 | 4968.2 | 14 / 5 | 26 | 68.75 |
| hnsw-4096 | Rust | 5.36 | 6.58 | 79.31 | 4962.3 | 14 / 5 | 26 | 68.75 |
| ivfpq-4096 | C++ | 5.53 | 6.45 | 96.89 | 4514.1 | 14 / 4 | 24 | 58.13 |
| ivfpq-4096 | Rust | 8.47 | 105.57 | 143.60 | 4567.2 | 14 / 4 | 24 | 58.13 |
| hnsw-12800 | C++ | 5.91 | 1.94 | 1.80 | 6544.1 | 15 / 5 | 27 | 90.62 |
| hnsw-12800 | Rust | 7.54 | 2.29 | 2.25 | 9564.7 | 15 / 5 | 27 | 90.62 |
| ivfpq-12800 | C++ | 8.49 | 5.67 | 4.01 | 9609.3 | 15 / 4 | 25 | 76.25 |
| ivfpq-12800 | Rust | 5.95 | 3.29 | 6.49 | 9563.6 | 15 / 4 | 25 | 76.25 |

## Reproducción

Instala los motores [como indica el README](../README.md) y prepara las dos
carpetas del [ensayo de MiniShazam](motores.md#repetir-la-medición). Las
salidas deben ser nuevas. Para conservar ambos tamaños y las tablas de
ambos motores reserva unos 40 GiB de disco libre.

```bash
python -m pip install -e .
python -m pip install ./rust
python examples/global_scale.py data/app-ses data/global-ses
python examples/global_scale.py data/app-sfs data/global-sfs
```

Para un ensayo corto añade `--sizes 5000 10000`. Se generan `global.md` y
`global.svg` con los agregados. Para repetir solo la auditoría y comparar
con los resultados guardados de [ann_scale.py](../examples/ann_scale.py),
usa los mismos tamaños y las carpetas correspondientes.

```bash
python examples/global_scale.py data/app-ses data/global-ses --audit --prior data/ann-ses
python examples/global_scale.py data/app-sfs data/global-sfs --audit --prior data/ann-sfs
```

El auditor reconstruye la población, compara los archivos de C++ y Rust,
comprueba las posiciones de los cinco resultados de cada consulta y vuelve
a calcular distancias e inicios en NumPy sobre las tramas originales. Las
comparaciones numéricas admiten tolerancias absoluta y relativa de 10⁻¹².
La opción `--prior` coteja además la referencia exhaustiva de cada lenguaje
con la obtenida por particiones. El repositorio publica el código y los
agregados. Las matrices, los índices y las consultas permanecen en local.

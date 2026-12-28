# Búsqueda de audio en 999 pistas

**Para SES elegiría el recorrido lineal** en este catálogo. Identificó 914 de
999 recortes limpios (91.5 %) y 852 con ruido (85.3 %). En ambas condiciones
la mediana de búsqueda quedó por debajo de 0.9 ms. En los aciertos, la mediana
del error absoluto al localizar el inicio fue de 44 y 43 ms, respectivamente.

HNSW respondió unas 4.3 veces más rápido en limpio. Con los parámetros ensayados
identificó 136 pistas menos en limpio y 162 menos con ruido. Además, su
construcción costó unos 12 segundos. Las consultas cronometradas reutilizan el
índice en memoria. Una invocación independiente de `search` lo reconstruye.

Los siete métodos exactos coincidieron en las cinco pistas, sus distancias y
sus tiempos de inicio. Para SES, los árboles y los límites por pivotes evitaron
menos del 0.1 % de las evaluaciones. Calcular Hamming sobre nueve palabras de
64 bits por ventana resultó barato en comparación con recorrer las estructuras.
La búsqueda por permutaciones redujo las evaluaciones a cerca del 5 %, pero el
coste de comparar rangos superó el ahorro en Hamming.

## Comparación de las huellas en las mismas consultas

Se comprobó que las dos series tienen las mismas pistas y posiciones de recorte.
La tabla usa solo las 100 consultas comunes y siempre el índice lineal.

| Condición | SES | SFS | Solo acertó SES | Solo acertó SFS |
|---|---:|---:|---:|---:|
| Limpia | 95 | 100 | 0 | 5 |
| Ruido blanco a 15 dB | 88 | 71 | 24 | 7 |

Esta prueba es de identificación en conjunto cerrado. La pista correcta siempre
está en el catálogo. No mide falsas aceptaciones de audio desconocido, grabaciones
con micrófono ni cambios de velocidad. Un recorte por pista y una semilla limitan
el alcance de las conclusiones.

En SFS, las permutaciones conservaron los 100 aciertos en limpio y bajaron
la mediana de 12.7 a 2.5 ms. Con ruido recuperaron 51 pistas frente a 71 del
recorrido lineal. HNSW tuvo la menor mediana, pero la pérdida de aciertos
fue mayor. Si sus primeras 128 ventanas cubren menos de cinco pistas, el índice
amplía la consulta al grafo. En una prueba anterior que pasaba directamente
al recorrido exhaustivo, el p95 en limpio fue de 130 ms y hubo 86 aciertos.
La ampliación redujo ese p95 a 1.6 ms con 83 aciertos.

## Protocolo

Se usó una colección local de 999 WAV de FMA de unos 30 s por pista. Cada índice
recibió las mismas consultas dentro de cada ensayo. El segundo ensayo usa una
muestra sin reemplazo de 100 pistas de consulta y conserva las 999 en el índice.
Los comandos suponen que `WAV` apunta al directorio de entrada.

```bash
audioprox compare "$WAV" --output data/ensayo-ses --fingerprint ses
audioprox compare "$WAV" --output data/ensayo-sfs --fingerprint sfs --queries 100
```

Se usó macOS arm64, Python 3.13.3, NumPy 2.4.6, SciPy 1.16.3 y FAISS 1.16.1.
Las cifras de tiempo y memoria reflejan una ejecución local con carga variable.
Parte de la ejecución SES coincidió con trabajo de construcción de otro índice.
Se repitió SES y se verificaron los mismos conteos de aciertos y recall en los
diez métodos. Se reporta la segunda ejecución y la última medición de HNSW tras ajustar su búsqueda.
Para SFS se reutilizaron las consultas preparadas al repetir mediciones tras
reducir el consumo de memoria. Se empleó cuantización de 8 bits en el grafo HNSW
de SFS y precisión doble al volver a ordenar sus candidatos.

Top 1 y Top 5 son aciertos. Recall@5 es la proporción de vecinos de la referencia
lineal recuperados, independientemente del orden. Las distancias son el promedio
de evaluaciones por consulta. Pico MiB incluye el proceso completo hasta terminar
la construcción. Las dos condiciones comparten el índice y su coste de construcción.
Los [detalles de los algoritmos y las métricas](../README.md) explican los parámetros.

## SES

999 pistas · 135864 ventanas · 576 dimensiones

999 consultas por condición de 5 s con semilla 42. El ruido blanco se añadió a 15 dB de SNR.

### Limpias

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 914 | 953 | 100.00% | 0.883 | 1.055 | 135864 | 0.046 | 170.7 |
| kd | 914 | 953 | 100.00% | 1.690 | 4.082 | 135864 | 0.076 | 152.9 |
| vp | 914 | 953 | 100.00% | 1.385 | 2.865 | 135843 | 0.103 | 178.8 |
| bk | 914 | 953 | 100.00% | 20.971 | 28.909 | 135856 | 0.074 | 182.3 |
| mvp | 914 | 953 | 100.00% | 1.673 | 4.626 | 135833 | 0.108 | 177.1 |
| lc | 914 | 953 | 100.00% | 1.205 | 3.088 | 135856 | 0.217 | 173.0 |
| laesa | 914 | 953 | 100.00% | 1.868 | 2.087 | 135851 | 0.066 | 181.5 |
| perm | 861 | 897 | 84.65% | 2.158 | 2.952 | 6826 | 0.151 | 217.7 |
| lsh | 800 | 844 | 52.03% | 0.906 | 1.244 | 3828 | 0.322 | 195.0 |
| hnsw | 778 | 810 | 88.81% | 0.203 | 0.285 | 2795 | 11.778 | 219.0 |

### Con ruido

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 852 | 912 | 100.00% | 0.863 | 0.994 | 135864 | 0.046 | 170.7 |
| kd | 852 | 912 | 100.00% | 2.068 | 6.800 | 135864 | 0.076 | 152.9 |
| vp | 852 | 912 | 100.00% | 1.487 | 3.519 | 135855 | 0.103 | 178.8 |
| bk | 852 | 912 | 100.00% | 21.829 | 28.933 | 135861 | 0.074 | 182.3 |
| mvp | 852 | 912 | 100.00% | 1.323 | 2.240 | 135859 | 0.108 | 177.1 |
| lc | 852 | 912 | 100.00% | 1.109 | 2.277 | 135860 | 0.217 | 173.0 |
| laesa | 852 | 912 | 100.00% | 1.881 | 2.128 | 135858 | 0.066 | 181.5 |
| perm | 772 | 822 | 76.86% | 2.150 | 2.925 | 6826 | 0.151 | 217.7 |
| lsh | 631 | 687 | 41.20% | 0.873 | 1.451 | 3648 | 0.322 | 195.0 |
| hnsw | 690 | 737 | 81.96% | 0.200 | 0.316 | 2875 | 11.778 | 219.0 |

## SFS

999 pistas · 135864 ventanas · 600 dimensiones

100 consultas por condición de 5 s con semilla 42. El ruido blanco se añadió a 15 dB de SNR.

### Limpias

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 100 | 100 | 100.00% | 12.697 | 13.077 | 135864 | 0.010 | 153.1 |
| kd | 100 | 100 | 100.00% | 38.367 | 47.499 | 135864 | 0.040 | 148.3 |
| vp | 100 | 100 | 100.00% | 21.544 | 25.367 | 124307 | 0.297 | 155.8 |
| bk | 100 | 100 | 100.00% | 40.035 | 48.783 | 130603 | 0.145 | 173.2 |
| mvp | 100 | 100 | 100.00% | 25.684 | 29.808 | 123926 | 0.192 | 160.0 |
| lc | 100 | 100 | 100.00% | 27.259 | 32.707 | 128700 | 1.872 | 159.5 |
| laesa | 100 | 100 | 100.00% | 13.111 | 14.718 | 118262 | 0.210 | 170.0 |
| perm | 100 | 100 | 90.00% | 2.530 | 3.829 | 6826 | 0.570 | 181.4 |
| lsh | 93 | 93 | 69.80% | 3.192 | 5.790 | 2294 | 0.443 | 234.0 |
| hnsw | 83 | 83 | 87.40% | 0.720 | 1.603 | 2252 | 23.182 | 239.0 |

### Con ruido

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 71 | 78 | 100.00% | 12.691 | 13.355 | 135864 | 0.010 | 153.1 |
| kd | 71 | 78 | 100.00% | 42.009 | 48.204 | 135864 | 0.040 | 148.3 |
| vp | 71 | 78 | 100.00% | 21.536 | 24.517 | 123233 | 0.297 | 155.8 |
| bk | 71 | 78 | 100.00% | 36.261 | 50.137 | 126934 | 0.145 | 173.2 |
| mvp | 71 | 78 | 100.00% | 26.518 | 31.615 | 122649 | 0.192 | 160.0 |
| lc | 71 | 78 | 100.00% | 27.320 | 31.689 | 128915 | 1.872 | 159.5 |
| laesa | 71 | 78 | 100.00% | 13.032 | 14.669 | 119236 | 0.210 | 170.0 |
| perm | 51 | 56 | 83.80% | 2.660 | 3.329 | 6826 | 0.570 | 181.4 |
| lsh | 48 | 54 | 67.80% | 3.335 | 6.442 | 2390 | 0.443 | 234.0 |
| hnsw | 38 | 43 | 84.00% | 0.470 | 1.068 | 2356 | 23.182 | 239.0 |

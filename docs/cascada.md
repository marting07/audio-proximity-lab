# Dimensionalidad y verificación temporal en 999 pistas

**Para identificar grabaciones con ruido elegiría SES con 128 candidatas.**
Conservó la primera coincidencia del recorrido exhaustivo en 999 de 999
consultas limpias y 996 de 999 con ruido. La mediana pasó de 0.868 a 0.453 ms
en limpio y de 0.863 a 0.465 ms con ruido. En un segundo ensayo con otros
recortes y otro ruido mantuvo una ventaja de aproximadamente 1.9 veces.

**Para recortes digitales limpios, SFS con 64 candidatas** identificó 996
de 999 pistas y redujo la mediana de 12.648 a 1.500 ms. Con ruido identificó
677 frente a 718 del recorrido completo. Cambiar a SES con 128 candidatas
elevó ese conteo a 852. Estas recomendaciones se refieren al catálogo y las
degradaciones medidos.

## Dimensionalidad de las huellas

Se extrajo un recorte de 5 segundos por pista con semilla 42. Los 498 501
pares de pistas distintas se evaluaron con la misma métrica que usa cada
huella de tramas. También se calculó TES sobre los primeros 29 segundos.

| Representación | Coordenadas | Media | Desv. estándar | ρ | Participación | PCA 95 % |
|---|---:|---:|---:|---:|---:|---:|
| SES, Hamming | 576 | 0.4990 | 0.0359 | 96.55 | 162.81 | 371 |
| SFS, L2 | 600 | 6.0297 | 1.2140 | 12.33 | 9.97 | 291 |
| TES, Hamming | 3 | 0.5003 | 0.2959 | 1.43 | 2.85 | 3 |
| TES alineada, 29 s | 27 | 0.4998 | 0.1035 | 11.66 | 22.82 | 24 |
| Pares de picos, Jaccard | Variable | 0.9977 | 0.0020 | 124033 | — | — |

La [dimensión métrica de Chávez, Navarro, Baeza-Yates y Marroquín](https://dsl.cds.iisc.ac.in/~course/TIDS/papers/metric.pdf#page=31)
es ρ = μ²/(2σ²). Una distribución de distancias muy estrecha respecto a su
media da valores grandes. Con varianza cero se informa un valor indefinido.
El [índice de participación](https://proceedings.neurips.cc/paper_files/paper/2024/file/d7346ff79699b5bba26f8af89e700a95-Paper-Conference.pdf#page=24)
es (Σλ)²/Σλ², calculado con los autovalores de la covarianza centrada.
PCA 95 % cuenta los componentes que acumulan esa proporción de varianza.
Estos estadísticos describen propiedades distintas de la muestra. Ninguno
determina por sí solo el tamaño óptimo del código reducido.

- En SES, la concentración de distancias ayuda a explicar la escasa poda
  observada en los [índices métricos anteriores](resultados.md). El filtro
  conserva bits distribuidos a lo largo de todo el recorte.
- En SFS, pocas direcciones dominan la variación, pero quedan muchas de
  menor magnitud. Se conserva el orden de cuatro bloques temporales y se
  verifica la secuencia completa para recuperar el detalle.
- TES de 5 s solo admite ocho códigos. El 13.42 % de los pares tuvo distancia
  cero y todas las consultas tuvieron empates en el vecino más cercano.
- Para picos se compararon conjuntos de triples de frecuencia inicial, frecuencia
  final y separación, descartando repeticiones y tiempo absoluto. La gran ρ mide
  la saturación de Jaccard cerca de uno. El método de reconocimiento usa votos
  por desfase y requiere una evaluación distinta.

### Comprobación sobre el catálogo indexado

Se analizaron las 135 864 ventanas por huella. Para la covarianza se usaron
todas, con acumulación por bloques. Para ρ se tomaron 100 000 pares al azar
con reposición entre sorteos, excluyendo la misma ventana dentro de un par.
Aquí se admiten dos ventanas de la misma pista. El solapamiento hace que las
observaciones estén correlacionadas.

| Huella | ρ | Participación | PCA 90 % | PCA 95 % |
|---|---:|---:|---:|---:|
| SES | 96.77 | 193.54 | 398 | 473 |
| SFS | 12.37 | 9.96 | 286 | 394 |

La concentración fue similar en ambos muestreos. El número de componentes
para el 95 % creció al incluir todas las ventanas. Las estimaciones PCA
dependen del tamaño y composición de la muestra.

## Cómo se compararon los índices

Para SES se tomaron 384 de los 576 bits con un subconjunto fijo. Para SFS
se promediaron las 24 bandas en cuatro bloques consecutivos de 6, 6, 6 y 7
tramas y se cuantizaron los 96 promedios a 8 bits. La selección compara todas
las ventanas mediante Hamming o L2 al cuadrado sobre estos códigos. Conserva
la menor distancia por pista y elige las mejores C pistas. La segunda etapa
revisa **todos los posibles inicios en cada candidata** con los 576 bits o
600 valores originales. Con C = 64 se hacen 135 864 comparaciones reducidas y
8704 completas. Esta estrategia aún escala linealmente con el catálogo.

Cada índice recibió las mismas 999 consultas limpias y sus versiones con
ruido blanco a 15 dB. Son consultas de conjunto cerrado. La latencia incluye
selección, verificación y devolución de resultados sobre un índice en memoria.
Excluye lectura y extracción. Cada método se midió en un proceso separado en
macOS arm64 con Python 3.13.3, NumPy 2.4.6, SciPy 1.16.3 y FAISS 1.16.1.
La memoria es el máximo residente del proceso hasta terminar la construcción.
Los tiempos son locales y pueden variar con la carga.

Top 1 y Top 5 cuentan aciertos. Recall@5 mide coincidencia de las cinco pistas
con el recorrido lineal. Origen retenido cuenta las consultas cuya pista real
sobrevivió a la selección. Top 1 idéntico exige la misma pista, inicio y
distancia que la referencia. La cascada puede ganar algún acierto al excluir
un falso vecino. Un conteo de aciertos igual o superior al de la referencia
no garantiza igualdad de resultados. Los p50 de etapas se calculan por
separado y su suma puede diferir de la mediana total.

## Reproducción

`WAV` apunta a la colección de 999 archivos. El ensayo principal reutilizó
las huellas y consultas del experimento anterior. Los siguientes comandos
las regeneran con las mismas semillas. Cada ejecución crea su propia carpeta.

```bash
audioprox geometry "$WAV" --output data/dimensiones.json
for fp in ses sfs; do
  audioprox compare "$WAV" --fingerprint "$fp" --output "data/prueba-$fp" \
    --indexes cascade hnsw --budgets 16 64 128 256
  audioprox profile "data/prueba-$fp"
done
audioprox compare "$WAV" --fingerprint ses --seed 2026 --output data/validacion \
  --indexes cascade --budgets 64 128
```

## Segunda semilla de SES

Se mantuvieron las pistas y se cambiaron el inicio del recorte y el ruido.
Con 128 candidatas se obtuvieron 899 aciertos en limpio y 830 con ruido,
frente a 899 y 832 del recorrido lineal. Las medianas fueron 0.438 y 0.452 ms
frente a 0.870 y 0.863 ms. Es una comprobación de sensibilidad al recorte
sobre el mismo catálogo. Queda por medir la generalización a otras colecciones,
consultas desconocidas y grabaciones con micrófono.

## SES

999 pistas · 135864 ventanas · 576 dimensiones

999 consultas por condición de 5 s con semilla 42. El ruido blanco se añadió a 15 dB de SNR.

### Limpias

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 914 | 953 | 100.00% | 0.868 | 0.958 | 135864 | 0.141 | 165.0 |
| cascade-16 | 915 | 950 | 84.52% | 0.346 | 0.390 | 2176 | 0.122 | 199.3 |
| cascade-64 | 914 | 953 | 96.76% | 0.389 | 0.448 | 8704 | 0.126 | 199.9 |
| cascade-128 | 914 | 953 | 98.94% | 0.453 | 0.554 | 17408 | 0.122 | 197.0 |
| cascade-256 | 914 | 953 | 99.78% | 0.585 | 0.754 | 34816 | 0.114 | 199.0 |
| hnsw | 778 | 810 | 88.81% | 0.183 | 0.240 | 2795 | 11.035 | 236.7 |

### Con ruido

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 852 | 912 | 100.00% | 0.863 | 0.964 | 135864 | 0.141 | 165.0 |
| cascade-16 | 854 | 897 | 76.60% | 0.349 | 0.407 | 2176 | 0.122 | 199.3 |
| cascade-64 | 853 | 913 | 92.37% | 0.382 | 0.415 | 8704 | 0.126 | 199.9 |
| cascade-128 | 852 | 913 | 96.52% | 0.465 | 0.604 | 17408 | 0.122 | 197.0 |
| cascade-256 | 852 | 912 | 98.74% | 0.601 | 0.815 | 34816 | 0.114 | 199.0 |
| hnsw | 690 | 737 | 81.96% | 0.181 | 0.284 | 2875 | 11.035 | 236.7 |

### Selección y verificación

| Condición | Candidatas | Origen retenido | Top 1 idéntico | Selección p50 ms | Verificación p50 ms |
|---|---:|---:|---:|---:|---:|
| clean | 16 | 958 | 997 | 0.316 | 0.022 |
| noisy | 16 | 906 | 964 | 0.318 | 0.022 |
| clean | 64 | 985 | 999 | 0.321 | 0.060 |
| noisy | 64 | 951 | 985 | 0.318 | 0.057 |
| clean | 128 | 990 | 999 | 0.322 | 0.124 |
| noisy | 128 | 961 | 996 | 0.323 | 0.133 |
| clean | 256 | 996 | 999 | 0.327 | 0.249 |
| noisy | 256 | 977 | 997 | 0.329 | 0.258 |

Las distancias de la segunda etapa cuentan solo verificaciones completas.
La selección recorre todas las ventanas con códigos reducidos.

## SFS

999 pistas · 135864 ventanas · 600 dimensiones

999 consultas por condición de 5 s con semilla 42. El ruido blanco se añadió a 15 dB de SNR.

### Limpias

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 996 | 999 | 100.00% | 12.648 | 13.138 | 135864 | 0.013 | 167.8 |
| cascade-16 | 996 | 999 | 63.18% | 0.808 | 0.960 | 2176 | 0.225 | 208.9 |
| cascade-64 | 996 | 999 | 90.83% | 1.500 | 1.705 | 8704 | 0.206 | 207.5 |
| cascade-128 | 996 | 999 | 97.52% | 2.388 | 2.686 | 17408 | 0.212 | 208.7 |
| cascade-256 | 996 | 999 | 99.66% | 4.088 | 4.519 | 34816 | 0.236 | 209.2 |
| hnsw | 791 | 803 | 87.17% | 0.447 | 1.093 | 2124 | 21.876 | 288.8 |

### Con ruido

| Índice | Top 1 | Top 5 | Recall@5 | p50 ms | p95 ms | Distancias | Construcción s | Pico MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 718 | 767 | 100.00% | 12.618 | 13.116 | 135864 | 0.013 | 167.8 |
| cascade-16 | 632 | 651 | 61.14% | 0.803 | 0.964 | 2176 | 0.225 | 208.9 |
| cascade-64 | 677 | 708 | 89.05% | 1.483 | 1.689 | 8704 | 0.206 | 207.5 |
| cascade-128 | 699 | 734 | 96.54% | 2.375 | 2.681 | 17408 | 0.212 | 208.7 |
| cascade-256 | 711 | 755 | 99.46% | 4.046 | 4.436 | 34816 | 0.236 | 209.2 |
| hnsw | 347 | 381 | 83.42% | 0.420 | 1.037 | 2235 | 21.876 | 288.8 |

### Selección y verificación

| Condición | Candidatas | Origen retenido | Top 1 idéntico | Selección p50 ms | Verificación p50 ms |
|---|---:|---:|---:|---:|---:|
| clean | 16 | 999 | 999 | 0.573 | 0.220 |
| noisy | 16 | 655 | 847 | 0.568 | 0.218 |
| clean | 64 | 999 | 999 | 0.599 | 0.866 |
| noisy | 64 | 732 | 946 | 0.596 | 0.853 |
| clean | 128 | 999 | 999 | 0.626 | 1.721 |
| noisy | 128 | 786 | 976 | 0.616 | 1.717 |
| clean | 256 | 999 | 999 | 0.637 | 3.396 |
| noisy | 256 | 845 | 991 | 0.621 | 3.373 |

Las distancias de la segunda etapa cuentan solo verificaciones completas.
La selección recorre todas las ventanas con códigos reducidos.

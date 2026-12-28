# C++ y Rust en 999 pistas de Shazam app

> Esta medición corresponde a la versión 0.4 con una copia del catálogo en Rust.
> Consulta el [nuevo ensayo con memoria compartida](memoria.md) para la versión 0.5.

**Rust redujo la mediana de búsqueda lineal un 41 % en SES y un 18 % en SFS**
en los 999 recortes limpios. El pico residente del proceso subió 11,1 y
28,9 MiB, respectivamente. Los dos motores coincidieron en las cinco pistas,
el orden y los inicios de cada consulta. La elección del índice y la huella
afectó más a la identificación que el lenguaje.

- **Búsqueda exacta con ruido.** Elegiría SES lineal en Rust si hay memoria
  disponible. Identificó 836 de 999 pistas con ruido en 0,486 ms de mediana.
  SES con 128 candidatas consiguió 837, pero cambió el primer resultado en
  siete consultas y tardó 0,444 ms. El ahorro es pequeño y la cascada
  requiere más memoria y tiempo de construcción.
- **Recortes digitales limpios.** SFS con 64 candidatas conservó los 998
  aciertos y el primer resultado del recorrido completo en las 999 consultas.
  Rust pasó de 10,362 a 1,365 ms. Con ruido perdió 36 aciertos respecto a
  SFS lineal. La cascada aproxima el conjunto de cinco vecinos incluso en limpio.
- **Memoria limitada.** Mantendría C++ como opción predeterminada. Su pico
  fue menor en las seis comparaciones principales. Con SES y 64 candidatas
  las medianas en limpio difirieron en menos de 0,005 ms.

## Qué se midió

Usamos el catálogo de 999 WAV de FMA de Shazam app, ordenado por ruta como en
su construcción, con 135 864 ventanas por huella. SES compara 576 bits por
ventana mediante Hamming y SFS compara 600 valores de doble precisión con L2.
Se conservaron los catálogos del [estudio de dimensionalidad](cascada.md).

**Las consultas originales se regeneraron** con la función local
`evaluate_dataset.make_query_clip` de MiniShazam, los 999 archivos completos,
cinco segundos, `random.Random(42)` y la conversión a WAV PCM16 del evaluador.
Se verificaron los 999 inicios a partir de las longitudes de los WAV y su
igualdad entre SES y SFS. El evaluador elimina los WAV temporales, por lo que
no hay archivos históricos para cotejar byte por byte. Comparamos los motores
de proximidad del laboratorio. El reconocimiento por constelaciones de
MiniShazam tiene otro algoritmo y otra política de rechazo.

Como prueba adicional, a cada recorte le sumamos ruido blanco a 15 dB de
relación señal/ruido. Guardamos ambas series de huellas una sola vez para
compartirlas entre motores. El [ensayo anterior](cascada.md) usaba el
generador de NumPy con la misma semilla. Los 999 inicios difieren entre
protocolos. Al repetir ese ensayo también se verificó que ambos motores
lineales reproducían las cinco pistas y los inicios guardados originalmente.

En total se contrastaron **39 960 búsquedas por motor** en el protocolo
de MiniShazam. Son dos huellas, 999 recortes en dos condiciones y diez
configuraciones de los nueve índices, contando ambos tamaños de la cascada.
Coincidieron las 199 800 posiciones de la clasificación. El error absoluto
máximo entre motores fue cero en SES y 8,88 × 10⁻¹⁶ en SFS.

## Cómo leer las tablas

- **Tiempo.** Cada combinación usa un proceso nuevo y tres consultas de
  calentamiento. El índice se construye una vez. Cronometramos la llamada a
  `search` desde Python, incluida la preparación de la consulta ya extraída y
  la devolución de cinco resultados. Lectura, extracción y construcción quedan
  fuera de p50 y p95. Las condiciones se intercalan por pista.
- **Memoria.** RSS base se toma tras cargar las consultas, el catálogo y la
  extensión. RSS listo se toma al construir el índice. El pico es el máximo
  residente del proceso hasta terminar las búsquedas. Incluye Python, NumPy,
  datos y temporales. El sistema puede liberar páginas entre muestras.
  Son medidas del proceso completo. Rust copia el corpus a memoria propia y
  C++ mantiene una referencia al arreglo NumPy. Ambas implementaciones
  comparten tramas entre ventanas SFS.
- **Exactitud.** Top 1 y top 5 cuentan pistas de origen recuperadas entre
  999 por condición. Se compararon las cinco identidades ordenadas y el inicio
  en tramas de cada resultado. Hamming se exige idéntica y L2 admite tolerancias
  absoluta y relativa de 1e-12. Los siete métodos exactos también se contrastaron
  con el recorrido lineal. Permutaciones y cascada pueden cambiar los vecinos.
- **Entorno.** macOS 26.5.2 arm64, Python 3.13.3, NumPy 2.4.6, Apple Clang
  21.0.0 y Rust 1.100.1 en modo release. Se pidió un hilo a BLAS y OpenMP.
  En las tablas principales alternamos el orden de los motores y corrimos uno
  a la vez. Cada cifra refleja una ejecución local. Las diferencias pequeñas
  pueden variar con la carga. Rust calcula el mínimo por pista antes de
  ordenar el resultado lineal y C++ mantiene la clasificación por ventana.
  Las cifras comparan estas implementaciones concretas.

## SES · búsqueda lineal y en dos etapas

999 pistas, 135864 ventanas, 999 consultas por condición. Se usaron recortes de MiniShazam. Procesos sucesivos. Error absoluto máximo entre motores de 0.

| Índice | Motor | Construcción (s) | p50 (ms) | p95 (ms) | RSS base (MiB) | RSS listo (MiB) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 0.037 | 0.824 | 0.914 | 103.2 | 186.5 | 186.6 | 913 / 836 | 961 / 899 |
| linear | Rust | 0.034 | 0.486 | 0.557 | 101.6 | 197.6 | 197.6 | 913 / 836 | 961 / 899 |
| cascade-64 | C++ | 0.130 | 0.410 | 0.514 | 102.9 | 200.9 | 201.0 | 913 / 835 | 959 / 898 |
| cascade-64 | Rust | 0.123 | 0.406 | 0.509 | 101.8 | 203.8 | 203.9 | 913 / 835 | 959 / 898 |
| cascade-128 | C++ | 0.129 | 0.474 | 0.621 | 103.1 | 201.1 | 201.2 | 913 / 837 | 960 / 900 |
| cascade-128 | Rust | 0.123 | 0.448 | 0.555 | 101.7 | 204.3 | 204.4 | 913 / 837 | 960 / 900 |

Consultas de 5 s con semilla 42. Ruido blanco a 15 dB de relación señal/ruido. La tabla anterior combina las dos condiciones y el pico incluye el proceso completo.

| Índice | Motor | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | p95 ruido (ms) |
|---|---|---:|---:|---:|---:|
| linear | C++ | 0.825 | 0.911 | 0.823 | 0.916 |
| linear | Rust | 0.486 | 0.560 | 0.486 | 0.555 |
| cascade-64 | C++ | 0.413 | 0.526 | 0.407 | 0.499 |
| cascade-64 | Rust | 0.408 | 0.515 | 0.403 | 0.505 |
| cascade-128 | C++ | 0.477 | 0.626 | 0.470 | 0.616 |
| cascade-128 | Rust | 0.452 | 0.562 | 0.444 | 0.548 |

## SFS · búsqueda lineal y en dos etapas

999 pistas, 135864 ventanas, 999 consultas por condición. Se usaron recortes de MiniShazam. Procesos sucesivos. Error absoluto máximo entre motores de 8.88e-16.

| Índice | Motor | Construcción (s) | p50 (ms) | p95 (ms) | RSS base (MiB) | RSS listo (MiB) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 0.012 | 12.569 | 13.015 | 133.7 | 165.9 | 165.9 | 998 / 703 | 999 / 749 |
| linear | Rust | 0.012 | 10.358 | 10.820 | 133.7 | 194.7 | 194.8 | 998 / 703 | 999 / 749 |
| cascade-64 | C++ | 0.215 | 1.525 | 1.855 | 125.4 | 182.9 | 184.4 | 998 / 667 | 999 / 700 |
| cascade-64 | Rust | 0.208 | 1.360 | 1.655 | 133.7 | 213.2 | 219.9 | 998 / 667 | 999 / 700 |
| cascade-128 | C++ | 0.244 | 2.403 | 2.723 | 126.0 | 202.3 | 202.4 | 998 / 680 | 999 / 714 |
| cascade-128 | Rust | 0.202 | 2.106 | 2.438 | 125.0 | 227.2 | 227.3 | 998 / 680 | 999 / 714 |

Consultas de 5 s con semilla 42. Ruido blanco a 15 dB de relación señal/ruido. La tabla anterior combina las dos condiciones y el pico incluye el proceso completo.

| Índice | Motor | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | p95 ruido (ms) |
|---|---|---:|---:|---:|---:|
| linear | C++ | 12.572 | 13.003 | 12.566 | 13.038 |
| linear | Rust | 10.362 | 10.814 | 10.355 | 10.822 |
| cascade-64 | C++ | 1.525 | 1.866 | 1.525 | 1.840 |
| cascade-64 | Rust | 1.365 | 1.676 | 1.352 | 1.641 |
| cascade-128 | C++ | 2.410 | 2.735 | 2.394 | 2.707 |
| cascade-128 | Rust | 2.112 | 2.445 | 2.099 | 2.425 |

## Otros siete índices en las consultas de Shazam app

Estas mediciones adicionales se realizaron con procesos separados para cada
motor, ejecutados simultáneamente. En SFS también coincidieron varios pares
de procesos. La competencia por CPU y memoria afecta los tiempos y el RSS.
Son útiles para comprobar paridad y observar el comportamiento bajo carga.
Evita ordenar los índices por diferencias pequeñas o mezclar estos tiempos
con los de las tablas secuenciales.

Los árboles pueden elegir particiones distintas en caso de empate. Para LAESA
y permutaciones compartimos las referencias elegidas con NumPy y semilla 42.
Esto cambia las candidatas de permutaciones respecto a la versión anterior.
La lista de clústeres de Rust guarda solo los identificadores de los miembros
en cada grupo. En una repetición del ensayo del laboratorio con SES, este
ajuste redujo el pico de 336,4 a 198,2 MiB.

### SES

| Índice | Motor | Construcción (s) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vp | C++ | 0.149 | 5.052 | 6.439 | 5.115 | 178.4 | 913 / 836 | 961 / 899 |
| vp | Rust | 0.128 | 6.377 | 7.868 | 6.422 | 186.2 | 913 / 836 | 961 / 899 |
| mvp | C++ | 0.114 | 5.592 | 6.854 | 5.677 | 175.7 | 913 / 836 | 961 / 899 |
| mvp | Rust | 0.094 | 6.649 | 8.239 | 6.812 | 184.4 | 913 / 836 | 961 / 899 |
| kd | C++ | 0.134 | 5.393 | 6.457 | 5.449 | 155.3 | 913 / 836 | 961 / 899 |
| kd | Rust | 0.133 | 6.681 | 7.915 | 6.751 | 170.6 | 913 / 836 | 961 / 899 |
| laesa | C++ | 0.071 | 1.847 | 2.076 | 1.845 | 188.6 | 913 / 836 | 961 / 899 |
| laesa | Rust | 0.064 | 1.743 | 1.987 | 1.742 | 197.8 | 913 / 836 | 961 / 899 |
| lc | C++ | 0.288 | 1.830 | 4.215 | 1.847 | 178.7 | 913 / 836 | 961 / 899 |
| lc | Rust | 0.205 | 2.273 | 5.576 | 2.265 | 187.8 | 913 / 836 | 961 / 899 |
| bk | C++ | 0.133 | 30.742 | 38.532 | 30.779 | 167.3 | 913 / 836 | 961 / 899 |
| bk | Rust | 0.124 | 22.036 | 28.787 | 22.078 | 184.6 | 913 / 836 | 961 / 899 |
| perm | C++ | 0.201 | 2.216 | 2.870 | 2.207 | 202.6 | 861 / 760 | 910 / 822 |
| perm | Rust | 0.159 | 2.025 | 2.742 | 2.028 | 209.6 | 861 / 760 | 910 / 822 |

### SFS

| Índice | Motor | Construcción (s) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vp | C++ | 0.412 | 30.015 | 38.687 | 30.298 | 160.4 | 998 / 703 | 999 / 749 |
| vp | Rust | 0.374 | 29.162 | 37.753 | 29.184 | 188.5 | 998 / 703 | 999 / 749 |
| mvp | C++ | 0.293 | 39.188 | 49.402 | 39.434 | 156.6 | 998 / 703 | 999 / 749 |
| mvp | Rust | 0.273 | 39.256 | 49.527 | 39.486 | 185.1 | 998 / 703 | 999 / 749 |
| kd | C++ | 0.042 | 49.316 | 71.227 | 49.945 | 167.0 | 998 / 703 | 999 / 749 |
| kd | Rust | 0.044 | 49.994 | 71.912 | 50.398 | 201.0 | 998 / 703 | 999 / 749 |
| laesa | C++ | 0.273 | 15.099 | 17.140 | 14.977 | 171.2 | 998 / 703 | 999 / 749 |
| laesa | Rust | 0.250 | 12.180 | 14.529 | 12.085 | 186.2 | 998 / 703 | 999 / 749 |
| lc | C++ | 3.158 | 39.838 | 48.863 | 39.591 | 153.9 | 998 / 703 | 999 / 749 |
| lc | Rust | 3.497 | 40.584 | 51.203 | 40.873 | 182.8 | 998 / 703 | 999 / 749 |
| bk | C++ | 0.231 | 61.346 | 76.274 | 60.550 | 158.4 | 998 / 703 | 999 / 749 |
| bk | Rust | 0.225 | 56.826 | 69.381 | 55.855 | 186.2 | 998 / 703 | 999 / 749 |
| perm | C++ | 0.613 | 3.139 | 4.471 | 3.106 | 183.1 | 998 / 463 | 999 / 499 |
| perm | Rust | 0.563 | 2.962 | 4.189 | 2.942 | 198.8 | 998 / 463 | 999 / 499 |

## Repetir la medición

Instala ambas extensiones siguiendo el [README](../README.md). Si ya tienes
las carpetas del ensayo, empieza en el paso de `engines`. Para regenerar
las consultas de la aplicación se necesita el evaluador local de MiniShazam
con sus dependencias. `SHAZAM_APP` apunta a su raíz y `WAV` a la misma
colección completa de 999 archivos. Usa carpetas de salida nuevas.

```bash
for fp in ses sfs; do
  audioprox compare "$WAV" --output "data/base-$fp" --fingerprint "$fp" --indexes linear
  PYTHONPATH="$SHAZAM_APP" python examples/minishazam.py "$WAV" "data/base-$fp" "data/app-$fp"
  audioprox engines "data/app-$fp" --output "data/motores-$fp" --indexes linear cascade --budgets 64 128
  audioprox engines "data/app-$fp" --output "data/otros-$fp" --indexes vp mvp kd laesa lc bk perm --parallel
done
```

El adaptador usa el orden de ruta de la colección completa y el generador
local de consultas. Una base parcial, con archivos cambiados o con otro orden
de inserción requiere volver a comprobar la selección y los inicios. Para
usar los recortes del laboratorio, omite el adaptador y entrega la carpeta
`data/base-$fp` a `engines`. Los dos motores leen los mismos archivos NPZ.
El JSON agregado contiene métricas por condición y conteos de evaluaciones.
Los datos por consulta, grabaciones y huellas quedan fuera del repositorio.

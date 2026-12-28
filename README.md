# Audio Proximity Lab

Identifica una grabación a partir de un fragmento WAV y estima en qué segundo aparece.
El laboratorio permite cambiar la huella y el índice por separado para medir qué
afecta a los aciertos, la precisión temporal y el tiempo de búsqueda.

| Huella | Representación | Comparación | Índices |
| --- | --- | --- | --- |
| `ses` | Entropía espectral, 24 bits por paso | Hamming normalizada | 7 exactos y 7 aproximados |
| `sfs` | Planitud espectral, 24 valores por trama | Euclídea | 7 exactos y 7 aproximados |
| `tes` | Entropía temporal, un bit por segundo después de la primera trama | Hamming normalizada | 7 exactos y 7 aproximados |
| `peaks` | Pares de picos del espectrograma | Votos por desfase | `inverted` |

Las tres primeras siguen el manuscrito de Antonio Camarena-Ibarrola y Edgar Chávez,
[*Robust Audio-Fingerprinting With Spectral Entropy Signatures*](https://lc.fie.umich.mx/~camarena/MusicMatch10.pdf)
(2007, secciones I–III). La cuarta retoma el flujo de MiniShazam y el trabajo de
[Avery Li-Chun Wang](https://doi.org/10.5281/zenodo.1416340), con una implementación independiente.
Las decisiones de discretización y búsqueda de este proyecto se detallan más abajo.

## Primera búsqueda

Utiliza Python 3.11 o posterior y un compilador C++17 (Clang o GCC). La instalación
compila el módulo nativo con pybind11 e instala FAISS para HNSW. El comando
`compare` usa procesos de Linux o macOS para medir memoria. La demostración genera seis barridos de frecuencia
y un recorte con ruido, sin descargar audio.

```bash
git clone https://github.com/marting07/audio-proximity-lab.git
cd audio-proximity-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/demo.py
audioprox build data/demo/tracks data/ses.npz --fingerprint ses
audioprox search data/ses.npz data/demo/query.wav --index vp -k 3
```

El primer resultado esperado es **sweep-3.wav** cerca de **2.415 s**.
El recorte empieza en 2.43 s. El salto entre tramas limita la resolución.
Cambia `vp` por `kd` o `linear` sin volver a extraer las huellas.
La demostración y el catálogo se crean una sola vez para evitar sobrescrituras.

Para tus grabaciones, sustituye `data/demo/tracks` por una carpeta con WAV y
`data/demo/query.wav` por la consulta. Se recorren las subcarpetas y se conserva
la ruta relativa de cada pista. Crea un catálogo distinto por huella.

```bash
audioprox build data/demo/tracks data/peaks.npz --fingerprint peaks
audioprox search data/peaks.npz data/demo/query.wav --index inverted
```

Cada resultado incluye la pista y el inicio estimado en segundos. Una distancia
menor indica mayor cercanía. Para `peaks` gana el mayor número de votos.
Las escalas de métodos diferentes son independientes. La búsqueda por distancia
devuelve vecinos incluso para una consulta desconocida. Identificar grabaciones
ajenas al catálogo requiere calibrar un umbral con ejemplos negativos.

## Elegir C++ o Rust

[SIMD y paralelismo en 999 pistas](docs/simd.md) · [Memoria compartida y latencia en 999 pistas](docs/memoria.md) · [Ensayo original con copia](docs/motores.md)

C++ sigue siendo el motor predeterminado. Para habilitar Rust instala además
la extensión PyO3 desde la raíz, con Rust 1.88 o posterior y Cargo en el PATH.
Ambas extensiones funcionan en el mismo entorno y leen el mismo catálogo.

```bash
python -m pip install ./rust
audioprox search data/ses.npz data/demo/query.wav --index linear --engine rust
audioprox search data/ses.npz data/demo/query.wav --index linear --engine cpp
audioprox compare data/demo/tracks --limit 6 --output data/ensayo --indexes linear
audioprox engines data/ensayo --output data/motores --indexes linear cascade --budgets 5 6
cargo test --locked --manifest-path rust/Cargo.toml
python -m unittest discover -s tests -v
```

- `search`, `benchmark` y `compare` aceptan `--engine rust`. En Python usa
  `catalog.index(len(query), "linear", engine="rust")`. Se comparten extracción,
  formato y preparación de los códigos reducidos.
- Ambos motores implementan `linear`, `kd`, `vp`, `bk`, `mvp`, `lc`, `laesa`,
  `perm`, `cascade`, `hnsw-native`, `ivfpq` y `segments` para SES, SFS y TES. Los índices externos `lsh`, `hnsw`
  e `inverted` conservan sus implementaciones en Python o FAISS.
- `engines` reutiliza el catálogo y las consultas guardadas por `compare` en
  Linux o macOS. Valida los cinco resultados por consulta y escribe
  `engines.md` y `engines.json`. Los NPZ por motor quedan en local.
  El valor predeterminado es el conjunto completo de consultas, incluso
  si el ensayo original midió una muestra. Usa `--queries` para limitarlo.
  `--parallel` ejecuta ambos procesos a la vez y puede alterar la latencia.
- Desde la versión 0.5, Rust toma prestada la matriz privada de NumPy en
  cada búsqueda. La conserva mediante una referencia fuerte de solo lectura.
  Actualiza también la extensión con `python -m pip install ./rust`.
  `index.backend.engine.shared_bytes` indica el tamaño de la matriz compartida.
- Agrega `--include-copy` a `engines` para medir un tercer proceso con el
  mismo Rust y una copia privada. Es una prueba secuencial. Con `--round 1`,
  `--round 2` y `--round 3` se rota el orden de ejecución. Usa una salida por
  ronda y reúne sus medianas con `python examples/memory_report.py dir1 dir2 dir3`.
- Desde la versión 0.4, LAESA y permutaciones reciben las mismas referencias
  de NumPy en ambos motores. Las candidatas de `perm` pueden cambiar respecto
  a versiones que elegían esas referencias en C++.

### SIMD e hilos

A partir de la versión 0.6, actualiza ambas extensiones con
`python -m pip install -e .` y `python -m pip install ./rust`.
El valor predeterminado es un hilo y `--kernel auto`, que selecciona NEON
en compilaciones ARM64 con esa extensión y `portable` en las demás.
Puedes solicitar `--kernel portable` o exigir NEON con `--kernel neon`.
Usa entre 1 y 64 hilos por índice. Reutiliza el índice para amortizar el
coste de crear los hilos.

```bash
audioprox search data/ses.npz data/demo/query.wav --index linear --engine cpp --threads 8
audioprox search data/ses.npz data/demo/query.wav --index cascade --engine rust --threads 4
audioprox engines data/ensayo --output data/lotes --indexes linear vp kd --threads 4 --batch-size 3
```

`linear` y las dos etapas de `cascade` reparten las pistas de una consulta.
Para los demás índices nativos, una consulta recorre el índice en un solo hilo.
Usa `search_batch` para repartir consultas entre hilos y conservar su orden.
En cascada se mantiene el reparto por pistas dentro de cada consulta.
En `engines`, `--batch-size` mayor que uno mide el tiempo por lote y las
consultas por segundo. La opción independiente `--parallel` ejecuta los
procesos de C++ y Rust simultáneamente.

## HNSW binario, MIH, OPQ y verificación temporal

La versión 0.9 añade tres índices globales y votación por desplazamiento.
El [estudio comparativo](docs/advanced.md) mide rendimiento, precisión y
memoria en C++ y Rust para 100 000 y un millón de entradas. Usa los mismos
recortes y catálogos ampliados que la versión 0.8.

| Huella | Clave en `map-search` | Selección |
|---|---|---|
| SES | `binary-hnsw` | Grafo global con Hamming de 192 bits |
| SES | `mih` | Multi-Index Hashing con doce tablas y sondeo a un bit |
| SFS | `opq` | IVF-PQ con una rotación aprendida de los residuos |
| SFS | `ivfpq` | Control equivalente sin rotación |

`map-build` crea los índices compatibles con la huella. Para añadir uno a una
carpeta ya preparada usa `audioprox.persistent.build(folder, method, engine)`.
Los índices binarios admiten hasta 64 anclas por pista y 20 millones en total.
Los ejemplos siguientes usan el catálogo y el WAV de la primera búsqueda.

```bash
audioprox map-build data/ses.npz data/mapped-ses --engine cpp
audioprox map-search data/mapped-ses data/demo/query.wav --index mih --candidates 6
audioprox map-search data/mapped-ses data/demo/query.wav --index binary-hnsw --temporal --candidates 6
audioprox build data/demo/tracks data/sfs-demo.npz --fingerprint sfs
audioprox map-build data/sfs-demo.npz data/mapped-sfs --engine rust
audioprox map-search data/mapped-sfs data/demo/query.wav --engine cpp --built-by rust --index opq --temporal
```

Con `--temporal` se vota por los inicios y se examinan ocho por candidata.
`--finalists` indica cuántas pistas vuelven a verificarse sobre todos sus
inicios. El valor predeterminado es 32, limitado por el número de candidatas
y con un mínimo de k. Sin `--temporal` se verifican todos los inicios de
cada candidata. La referencia `linear` siempre es exhaustiva.

## Índices globales persistentes con mmap

El [estudio global de 100 000 y un millón de pistas](docs/global.md)
compara HNSW e IVF-PQ con el recorrido exhaustivo SIMD. Los motores nativos
leen los mismos archivos mapeados por NumPy. El índice se construye una vez
y se puede consultar desde otro proceso o desde el otro lenguaje.

Después de la primera búsqueda, con la extensión de Rust instalada, prueba
la apertura cruzada del catálogo de demostración.

```bash
audioprox map-build data/ses.npz data/mapped --engine cpp
audioprox map-search data/mapped data/demo/query.wav --index hnsw --engine rust --built-by cpp --candidates 6
audioprox map-search data/mapped data/demo/query.wav --index ivfpq --engine cpp --candidates 6
audioprox map-search data/mapped data/demo/query.wav --index linear --engine rust
```

`map-build` requiere una carpeta nueva y huellas SES o SFS de igual longitud.
`map-search` acepta recortes de cinco segundos. Su opción `--index hnsw`
elige el grafo global nativo. El comando original `search` mantiene sus
opciones previas. El presupuesto se aplica a todo el catálogo, con un mínimo
de k candidatas cuando hay suficientes pistas. Al consultar con el mismo
motor que construyó el índice se puede omitir `--built-by`.

## Búsqueda aproximada en 100 000 y un millón de entradas

El [estudio con un millón de entradas](docs/ann.md) compara HNSW, IVF-PQ y
listas invertidas de segmentos binarios con el recorrido exhaustivo SIMD.
Los tres índices de la versión 0.7 seleccionan pistas en C++ o Rust y
verifican cada inicio posible en las candidatas con la métrica original.
Las ventanas de audio real y los distractores sintéticos se distinguen
en el protocolo.

```bash
python -m pip install -e .
python -m pip install ./rust
audioprox search data/ses.npz data/demo/query.wav --engine cpp --index segments --candidates 5
audioprox search data/ses.npz data/demo/query.wav --engine rust --index hnsw-native --candidates 5
audioprox engines data/ensayo --output data/ann-demo --indexes hnsw-native ivfpq segments --budgets 5 6 --threads 4 --batch-size 3
```

Con los seis barridos de la demostración, `segments` reconoce `sweep-3.wav`
con cinco candidatas. HNSW nativo e IVF-PQ descartan la pista correcta y
devuelven `sweep-4.wav` con ese límite. Al repetir la consulta con
`--candidates 6`, los tres recuperan el resultado del exhaustivo.

El parámetro `--candidates` fija cuántas pistas verificar en `search` (64 por
defecto, con un mínimo de k si hay suficientes pistas). Con `compare` o
`engines`, `--budgets` repite la prueba para cada presupuesto solicitado en
la cascada y los tres índices nuevos. La clave `hnsw` conserva el índice
externo de FAISS. Para elegir una implementación propia usa `hnsw-native`.

## Escalabilidad con 10 000 y 100 000 entradas

El [estudio de escalabilidad](docs/escalabilidad.md) compara los nueve índices
nativos de la versión 0.6 de C++ y Rust. Usa 999 pistas reales y completa los catálogos con
huellas sintéticas. Un segundo ensayo indexa ventanas reales de las mismas
grabaciones en un único índice. Se publican tiempos de construcción, consultas
por segundo, pico de memoria y coincidencia con el recorrido exhaustivo SIMD.

Con los [ensayos de Shazam app](docs/motores.md#repetir-la-medición) ya preparados,
puedes ejecutar una comparación parcial o el control de ventanas reales.

```bash
python examples/scale.py data/app-ses data/escala-ses --indexes linear vp cascade
python examples/scale.py data/app-sfs data/ventanas-sfs --clips --sizes 10000 100000 --candidates 64
```

## Dimensionalidad y búsqueda en dos etapas

[Estudio de las 999 pistas](docs/cascada.md) · [Evaluación de una migración a Rust](docs/migracion-rust.md)

El índice `cascade` busca primero pistas con una versión reducida de la consulta.
Después compara cada posible inicio de las pistas seleccionadas con la huella
completa. Solo esa verificación es exacta. Una pista descartada durante la
selección ya no puede aparecer en el resultado final.

```bash
audioprox search data/ses.npz data/demo/query.wav --index cascade --candidates 64
audioprox compare data/demo/tracks --limit 6 --output data/etapas --indexes cascade --budgets 5 6
audioprox profile data/etapas
audioprox geometry data/demo/tracks --limit 6 --long-tes 12 --output data/geometria.json
```

- El número predeterminado de candidatas es 64. Se consideran al menos k pistas
  si están disponibles. La selección usa el mínimo de cada pista y desempata
  por ruta. Cada pista recibe una sola posición en la lista de candidatas.
- Para SES y TES se eligen hasta 384 posiciones de bit sin reemplazo con semilla
  fija 42. En consultas cortas de TES se conservan todos los bits, por lo que
  el filtro apenas aporta ahorro. Para SFS se promedia cada banda en hasta
  cuatro bloques temporales y se cuantiza cada promedio a un byte.
- `profile` lee un ensayo guardado. Calcula PCA sobre todas las ventanas por
  bloques y estima la concentración con 100 000 pares aleatorios por defecto.
- `geometry` calcula las distancias entre todas las parejas de recortes de pistas
  distintas, con coste cuadrático en el número de pistas. Además contrasta TES
  con los primeros 29 s de cada pista. Ajusta `--long-tes` si el audio es más corto.

## Comparar los catorce índices con un comando

[Resultados en 999 pistas](docs/resultados.md) · [Implementación de los índices](#índices-y-límites)

```bash
audioprox compare /ruta/a/los/wav --output data/ensayo --fingerprint ses
```

El comando exige 999 archivos por defecto. Con menos pistas, indica su número
con `--limit`. Por ejemplo, para una prueba breve usa
`audioprox compare data/demo/tracks --limit 6 --output data/prueba`.
Cada ejecución requiere una carpeta de salida nueva.

- `--seconds 5 --seed 42 --snr 15` son los valores predeterminados. Cada pista
  tiene una consulta limpia y otra con el mismo recorte y ruido blanco añadido.
- `--queries 100` selecciona sin reemplazo cien pistas de consulta y conserva
  el catálogo completo. Si se omite se consulta cada pista.
- `--indexes mvp lc hnsw` restringe los métodos. Siempre se incluye `linear`.
- Cada índice se construye una vez en un proceso independiente y se reutiliza
  para ambas condiciones. Se solicita un hilo a OpenMP y a las bibliotecas BLAS.
- `report.md` y `summary.json` contienen los resultados agregados. Los NPZ y
  archivos `linear-*.json` incluyen huellas o nombres de pista. Consérvalos en
  `data/`. Cada índice completado también deja su propio JSON.

**Top 1 y top 5** cuentan cuántas consultas recuperaron la pista de origen.
**Recall@5** mide qué proporción de las cinco pistas del recorrido exhaustivo
aparece entre las cinco devueltas. En catálogos menores se usa el número disponible.
Para cada índice exacto se verifica también la igualdad de orden, inicio y distancia.
El p50 y el p95 miden el tiempo por búsqueda, excluyendo lectura, extracción y
construcción. El pico de memoria es el máximo residente del proceso hasta terminar
la construcción, incluidos entorno, datos y temporales. La columna de distancias
cuenta evaluaciones de la métrica por consulta. En `cascade` y en los tres métodos nativos nuevos solo cuenta las
comparaciones completas de la segunda etapa. La selección de la cascada recorre todas las
ventanas con la representación reducida. Las operaciones auxiliares como
las proyecciones y la comparación de permutaciones solo se reflejan en el tiempo.

## Comparación rápida de huellas

```bash
audioprox benchmark data/demo/tracks --fingerprints ses sfs peaks --seed 42
audioprox benchmark data/demo/tracks --fingerprints ses sfs peaks --seed 42 --snr 15
audioprox benchmark data/demo/tracks --fingerprints tes --seconds 12 --aligned
python -m unittest discover -s tests -v
```

Se seleccionan los primeros WAV en orden de ruta (hasta `--limit`, 25 por defecto).
Cada pista aporta una consulta de cinco segundos en una posición aleatoria.
La semilla fija las posiciones independientemente del ruido blanco opcional.
Usa `--aligned` para empezar en cero y `--seconds` para cambiar la duración.
**Reserva TES para grabaciones largas y alineadas.** Cinco segundos producen
solo tres bits, con muchos empates.

Cada línea JSON muestra los conteos de aciertos entre las primeras 1 y 5 pistas,
el error absoluto mediano de inicio en los aciertos top 1, el tiempo de construcción
del índice y la mediana por búsqueda. La extracción se realiza antes de medir.
Este modo permite comparar también los pares de picos con su índice invertido.

## Cómo se calculan las huellas

- **Entrada.** Conversión a mono y remuestreo polifásico a 44 100 Hz. Se usan
  tramas completas. Un archivo vacío, constante o demasiado corto genera un error.
- **SES y SFS.** Ventana Hann de 16 384 muestras, salto de 8192 y 24 bandas Bark
  hasta 15.5 kHz. SES suma las entropías de Shannon de las componentes real e
  imaginaria de la DFT en cada banda. Cada bit indica si la entropía aumentó.
  Se eligieron 513 niveles uniformes de paso 1/8 con saturación en ±32 para
  los coeficientes de la DFT sin normalizar. SFS divide media geométrica entre
  media aritmética de la potencia, con piso numérico de 1e-16.
- **TES.** Histograma de amplitud con 256 niveles en ventanas de dos segundos
  con salto de un segundo. Se codifica cada incremento de entropía con un uno.
- **Pares.** Ventanas de 4096 muestras y salto de 512. Cada pico se asocia
  con hasta seis sucesores. Se buscan coincidencias exactas de los dos bins de
  frecuencia y su separación temporal. La moda del desfase determina el inicio.

## Índices y límites

Los catálogos NPZ guardan secuencias, rutas relativas y versión de formato.
Los bits de SES y TES se empaquetan en disco. Mantén los catálogos y el audio
en `data/` y usa archivos locales de confianza. El formato es independiente
de las bases de MiniShazam.

Para una consulta de N tramas, cada ventana de N tramas consecutivas dentro
de una pista es un punto. Se omiten pistas con menos de N tramas. Se retiene la mejor
ventana por pista y se desempata por ruta y después por inicio.

| Clave | Método | Estrategia |
|---|---|---|
| `linear` | Exhaustivo | Recorre todas las ventanas, con XOR y conteo de bits para Hamming. |
| `kd` | KD-tree | Divide por coordenadas y acumula una cota por los ejes separados. |
| `vp` | VP-tree | Separa dos regiones radiales respecto a un pivote. |
| `bk` | BK-tree | Agrupa por distancia entera. En L2 utiliza el techo de 16 veces la distancia para recorrer el árbol y la distancia original para ordenar. |
| `mvp` | MVP-tree | Dos pivotes por nodo, tres particiones por pivote y cotas para ambas distancias. |
| `lc` | List of Clusters | Extrae un centro y sus 1024 vecinos más próximos en cada paso. Usa el radio para excluir grupos. |
| `laesa` | LAESA | Precalcula distancias a 16 referencias aleatorias y descarta mediante desigualdad triangular. |
| `perm` | Permutaciones | Compara los rangos de 32 referencias con distancia de Spearman de tipo *footrule*. Revisa el 5 % de las ventanas, con mínimo de 256 si hay suficientes. |
| `lsh` | Locality-sensitive hashing | 24 tablas de 10 bits muestreados en Hamming o 8 proyecciones gaussianas de ancho 6 en L2. |
| `hnsw` | HNSW de FAISS | M de 16, efConstruction de 100 y efSearch de 128. Empieza con hasta 128 ventanas y amplía la consulta si aparecen menos de k pistas. |
| `cascade` | Dos etapas | Selección por pistas con códigos reducidos y verificación exhaustiva en cada candidata. |
| `hnsw-native` | HNSW | Cuatro grafos jerárquicos sobre descriptores temporales de 24 bytes. |
| `ivfpq` | IVF-PQ | Hasta 32 celdas y seis cuantizadores de residuos. Se consultan al menos cuatro celdas cuando existen. |
| `segments` | Segmentos binarios | 24 listas de coincidencias por posición y byte de la ventana. Cada pista conserva la mejor votación. |

Los siete últimos son aproximados. Recalculan distancias sobre candidatos y amplían
la búsqueda si faltan pistas distintas. HNSW de FAISS usa bits empaquetados para Hamming o planitud
cuantizada en 8 bits por componente para el grafo SFS y vuelve a evaluar las candidatas con la métrica original. Las evaluaciones
de HNSW incluyen el contador de FAISS, cuando está disponible, y el reordenamiento.

Los índices residen en RAM. Las ventanas de SFS comparten tramas. HNSW crea además
su propio grafo y copia los vectores. La búsqueda lineal puede ser más rápida que
los árboles en dimensiones altas, especialmente con códigos binarios compactos.
Para varias consultas de la misma longitud, reutiliza el índice en Python.

```python
from pathlib import Path
import numpy as np
from audioprox.catalog import Catalog
from audioprox.features import read_wav

catalog = Catalog.load("data/ses.npz")
query = catalog.feature.extract(read_wav(Path("data/demo/query.wav")))
index = catalog.index(len(query), "kd", threads=4)
print(index.search(query, k=3))
batch = np.stack([query, query])
print(index.search_batch(batch, k=3))
```

Para añadir una huella de tramas, registra en `audioprox/features.py` su extractor,
salto, dimensiones y métrica. Para otro índice, registra en `audioprox/indexes.py` un constructor
que acepte ventanas, identificadores de pista y métrica. El método `search(q, k)`
debe devolver pares de distancia e identificador de ventana, y registrar el número
de evaluaciones en `evaluations`. Declara si es exacto o aproximado y añade pruebas.

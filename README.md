# Audio Proximity Lab

Identifica una grabación a partir de un fragmento WAV y estima en qué segundo aparece.
El laboratorio permite cambiar la huella y el índice por separado para medir qué
afecta a los aciertos, la precisión temporal y el tiempo de búsqueda.

| Huella | Representación | Comparación | Índices |
| --- | --- | --- | --- |
| `ses` | Entropía espectral, 24 bits por paso | Hamming normalizada | `linear`, `kd`, `vp` |
| `sfs` | Planitud espectral, 24 valores por trama | Euclídea | `linear`, `kd`, `vp` |
| `tes` | Entropía temporal, un bit por segundo después de la primera trama | Hamming normalizada | `linear`, `kd`, `vp` |
| `peaks` | Pares de picos del espectrograma | Votos por desfase | `inverted` |

Las tres primeras siguen el manuscrito de Antonio Camarena-Ibarrola y Edgar Chávez,
[*Robust Audio-Fingerprinting With Spectral Entropy Signatures*](https://lc.fie.umich.mx/~camarena/MusicMatch10.pdf)
(2007, secciones I–III). La cuarta retoma el flujo de MiniShazam y el trabajo de
[Avery Li-Chun Wang](https://doi.org/10.5281/zenodo.1416340), con una implementación independiente.
Las decisiones de discretización y búsqueda de este proyecto se detallan más abajo.

## Primera búsqueda

Utiliza Python 3.11 o posterior. La demostración genera seis barridos de frecuencia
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

## Comparar métodos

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
El programa comprueba el orden, desfase y distancia de los resultados de los
árboles contra el recorrido exhaustivo. Un desacuerdo interrumpe el experimento.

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
de una pista es un punto. Se omiten pistas con menos de N tramas. El recorrido
lineal es la referencia. El KD-tree usa L1 sobre bits o L2 sobre números reales.
El VP-tree poda mediante la desigualdad triangular. Se retiene el mejor punto
por pista y se desempata por ruta y después por inicio.

Estos índices se construyen en RAM. El coste de materializar ventanas crece con
la duración de la consulta y el tamaño del catálogo. Comienza con una colección
pequeña. El recorrido lineal puede ser más rápido en dimensiones altas.
Para varias consultas de la misma longitud, reutiliza el índice en Python.

```python
from pathlib import Path
from audioprox.catalog import Catalog
from audioprox.features import read_wav

catalog = Catalog.load("data/ses.npz")
query = catalog.feature.extract(read_wav(Path("data/demo/query.wav")))
index = catalog.index(len(query), "kd")
print(index.search(query, k=3))
```

Para añadir una huella de tramas, registra en `audioprox/features.py` su extractor,
salto, dimensiones y métrica. Para otro índice, implementa la interfaz de
`Linear` en `audioprox/indexes.py` y verifica su equivalencia en las pruebas.

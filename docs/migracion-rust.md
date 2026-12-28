# ¿Qué costaría migrar el motor a Rust?

> Estimación histórica, anterior a la implementación. Consulta la [comparación de ambos motores](motores.md) para conocer los resultados medidos.

**Dificultad media para el núcleo lineal y la búsqueda en dos etapas. Media-alta
para sustituir toda la extensión con paridad de resultados y de rendimiento.**
Estimación de ingeniería para una persona con experiencia en Rust, C++ y Python.
El intervalo incluye pruebas locales y empaquetado para el entorno actual. En esta etapa
aún no se había implementado ni medido el motor Rust.

## Alcance

El módulo [native/index.cpp](../native/index.cpp) tiene 466 líneas. Expone dos
especializaciones mediante pybind11, `Binary` y `Euclidean`, ambas con construcción,
`search`, `shortlist` y `verify`. La frontera está concentrada en
[audioprox/indexes.py](../audioprox/indexes.py). Se conservarían la CLI, NumPy,
SciPy, los catálogos NPZ, extracción de huellas, experimentos y pruebas.

LSH y la gestión de los pares de picos están en Python. HNSW seguiría dependiendo
de FAISS, que contiene C++. Eliminar toda dependencia nativa de terceros requeriría
otro proyecto y cambiaría el alcance de esta estimación.

| Trabajo incremental | Días de desarrollo | Qué debe quedar probado |
|---|---:|---|
| Módulo paralelo, Hamming y recorrido lineal | 1–2 | Mismos bits, relleno y orden de empates |
| L2, ventanas compartidas, selección y verificación | 2–3 | Mismos tiempos de inicio, candidatos y distancias |
| KD, VP, MVP, BK y lista de clusters | 4–6 | Podas correctas en los límites y con duplicados |
| LAESA y permutaciones | 1–2 | Mismas referencias y orden de rangos |
| Integración, pruebas de regresión, empaquetado y perfilado | 2–4 | Instalación limpia y ensayos de 999 pistas |
| **Total orientativo** | **10–17** | **2–4 semanas a tiempo completo** |

## Primer corte de 3–5 días

1. Exponer `audioprox._rust` con [PyO3](https://pyo3.rs/main/) y construir
   una versión mixta con [maturin](https://www.maturin.rs/project_layout.html).
   Mantener disponible el binario C++ como referencia durante la transición.
2. Recibir las consultas con [PyReadonlyArray](https://docs.rs/numpy/latest/numpy/borrow/struct.PyReadonlyArray.html).
   Validar forma, tipo, continuidad y rangos. Usar datos propios para índices
   persistentes en la primera versión y medir el coste de copia. Conservar los
   inicios de pista y el almacenamiento compartido de tramas SFS.
3. Usar `u64::count_ones` sobre XOR para Hamming. En L2 conservar el orden de
   acumulación por ocho carriles. Verificar valores finitos antes de ordenar
   por distancia y posición. Evitar que un empate cambie de pista al migrar.
4. Trasladar primero las tres operaciones del recorrido lineal y la cascada.
   Comparar por consulta el conjunto de candidatas, las cinco pistas, los
   inicios y las distancias. Los resultados redondeados de una tabla pueden
   ocultar discrepancias.

## Cuándo completar la migración

Conservaría C++ hasta justificar la sustitución por mantenimiento, seguridad de
memoria o integración con otro consumidor Rust. La prueba de aceptación propuesta
es igualdad de pistas e inicios para los métodos exactos, Hamming idéntica,
L2 dentro de tolerancia numérica y mediciones repetidas de p50, p95, memoria y
construcción en compilación optimizada. Para las permutaciones conviene compartir
los pivotes elegidos, pues la misma semilla en bibliotecas distintas puede producir
órdenes diferentes. El rendimiento debe medirse en ambos motores.

# SIMD y paralelismo en C++ y Rust con 999 pistas

**Para una consulta exacta y rápida en este equipo elegiría SES lineal en C++ con ocho hilos.**
La mediana fue de 0,083 ms en C++ y 0,148 ms en Rust. Ambos acertaron la primera
pista en 913 de 999 recortes limpios y en 836 con ruido. La diferencia de memoria
fue pequeña. Los rangos del pico residente se solaparon.

**Para maximizar aciertos sin ruido elegiría SFS.** Con 64 candidatas, SFS bajó
de 1,743 a 0,373 ms en C++ y de 1,922 a 0,389 ms en Rust, conservando 998 aciertos
en limpio. El coste fue perder 36 aciertos con ruido frente a SFS lineal
(de 703 a 667) y usar unos 53 MiB más de pico por proceso. Con 128 candidatas
se recuperaron 13 de esos aciertos.

## Qué aceleró la búsqueda

- En SES lineal, NEON con un hilo redujo la mediana de C++ a la mitad.
  En Rust el cambio fue menor, de 0,497 a 0,446 ms. En ambos motores,
  el recorrido lineal con ocho hilos superó a la cascada con ocho hilos.
- En SFS lineal, gran parte de la mejora vino del reparto entre hilos.
  En Rust, la ruta portable con ocho hilos incluso midió 1,854 ms frente
  a 1,922 ms con NEON. El compilador también puede vectorizar la ruta portable.
- En SES con 64 candidatas, cuatro hilos dieron menor latencia que ocho en ambos
  motores. Una búsqueda corta puede dedicar una parte apreciable del tiempo
  a repartir trabajo y reunir resultados.
- No observamos una reducción sistemática de memoria al activar NEON y ocho
  hilos. Rust siguió compartiendo con NumPy 9 782 208 bytes en SES y
  30 689 280 en SFS por índice, independientemente del número de hilos.

## Consultas individuales

La primera tabla de cada huella presenta la mediana de latencia en limpio
en milisegundos. La aceleración divide la latencia portable de un hilo (P1)
entre la de NEON con ocho hilos (N8) del mismo motor e índice. La segunda
muestra el pico residente en MiB, el intervalo mínimo–máximo de los tres
picos N8, la construcción, otras latencias y el número de aciertos sobre 999
por condición. N8 usa la mediana de tres rondas para cada métrica. Los
otros modos se midieron una vez. Las diferencias pequeñas requieren más rondas.

### SES

| Índice | Motor | Portable 1 | NEON 1 | NEON 4 | Portable 8 | NEON 8 | Aceleración |
|---|---|---:|---:|---:|---:|---:|---:|
| linear | C++ | 0.485 | 0.242 | 0.099 | 0.130 | 0.083 | 5.85× |
| linear | Rust | 0.497 | 0.446 | 0.160 | 0.169 | 0.148 | 3.35× |
| cascade-64 | C++ | 0.426 | 0.179 | 0.101 | 0.149 | 0.117 | 3.64× |
| cascade-64 | Rust | 0.391 | 0.335 | 0.163 | 0.158 | 0.189 | 2.07× |
| cascade-128 | C++ | 0.468 | 0.206 | 0.114 | 0.155 | 0.123 | 3.81× |
| cascade-128 | Rust | 0.435 | 0.380 | 0.177 | 0.187 | 0.188 | 2.31× |

| Índice | Motor | Pico P1 | Pico N8 | Rango N8 | Construcción N8 (ms) | p95 limpio N8 (ms) | p50 ruido N8 (ms) | Top 1 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 188.9 | 188.8 | 187.8–190.3 | 38.7 | 0.123 | 0.083 | 913 / 836 |
| linear | Rust | 188.3 | 187.1 | 183.1–188.9 | 36.7 | 0.238 | 0.148 | 913 / 836 |
| cascade-64 | C++ | 178.7 | 197.7 | 195.1–198.3 | 125.0 | 0.152 | 0.117 | 913 / 835 |
| cascade-64 | Rust | 197.7 | 201.6 | 200.9–201.7 | 119.8 | 0.328 | 0.189 | 913 / 835 |
| cascade-128 | C++ | 199.0 | 197.4 | 189.9–200.7 | 127.3 | 0.160 | 0.122 | 913 / 837 |
| cascade-128 | Rust | 200.8 | 196.1 | 191.4–199.3 | 131.2 | 0.324 | 0.190 | 913 / 837 |

### SFS

| Índice | Motor | Portable 1 | NEON 1 | NEON 4 | Portable 8 | NEON 8 | Aceleración |
|---|---|---:|---:|---:|---:|---:|---:|
| linear | C++ | 11.996 | 10.902 | 2.955 | 1.843 | 1.743 | 6.88× |
| linear | Rust | 10.484 | 10.373 | 2.874 | 1.854 | 1.922 | 5.46× |
| cascade-64 | C++ | 1.436 | 1.252 | 0.405 | 0.343 | 0.373 | 3.85× |
| cascade-64 | Rust | 1.390 | 1.320 | 0.436 | 0.397 | 0.389 | 3.57× |
| cascade-128 | C++ | 2.282 | 2.024 | 0.618 | 0.546 | 0.473 | 4.83× |
| cascade-128 | Rust | 2.144 | 2.031 | 0.635 | 0.606 | 0.537 | 4.00× |

| Índice | Motor | Pico P1 | Pico N8 | Rango N8 | Construcción N8 (ms) | p95 limpio N8 (ms) | p50 ruido N8 (ms) | Top 1 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 155.7 | 156.9 | 151.7–157.6 | 13.1 | 2.539 | 1.747 | 998 / 703 |
| linear | Rust | 159.1 | 156.4 | 154.7–164.9 | 7.0 | 2.470 | 1.926 | 998 / 703 |
| cascade-64 | C++ | 203.7 | 209.6 | 192.1–209.8 | 217.9 | 0.471 | 0.373 | 998 / 667 |
| cascade-64 | Rust | 208.8 | 209.1 | 194.5–210.2 | 223.6 | 0.547 | 0.394 | 998 / 667 |
| cascade-128 | C++ | 200.0 | 209.6 | 197.2–209.7 | 206.2 | 0.627 | 0.476 | 998 / 680 |
| cascade-128 | Rust | 210.6 | 201.5 | 197.5–209.7 | 212.9 | 0.718 | 0.539 | 998 / 680 |

## Consultas por lotes

Cada índice procesó nueve lotes de 111 recortes por condición, con NEON y ocho
hilos. El rendimiento suma las 1 998 consultas y las divide por el tiempo total
de búsqueda de los 18 lotes, tras un lote de calentamiento. Se midió una ronda.
Estas cifras indican capacidad con varias consultas disponibles al mismo tiempo.
La latencia de una petición aislada se mide en la sección anterior.

### SES

| Índice | C++ consultas/s | Rust consultas/s | C++ pico (MiB) | Rust pico (MiB) |
|---|---:|---:|---:|---:|
| linear | 18465.0 | 12839.8 | 186.7 | 181.8 |
| vp | 5382.8 | 4168.4 | 195.7 | 194.6 |
| mvp | 4034.2 | 5111.9 | 189.8 | 181.5 |
| kd | 5445.7 | 5342.2 | 167.9 | 197.6 |
| laesa | 3871.5 | 3965.8 | 205.8 | 207.0 |
| lc | 6745.9 | 5840.1 | 177.9 | 166.9 |
| perm | 2763.6 | 2953.8 | 238.2 | 213.7 |
| bk | 475.7 | 620.7 | 192.7 | 202.5 |

### SFS

| Índice | C++ consultas/s | Rust consultas/s | C++ pico (MiB) | Rust pico (MiB) |
|---|---:|---:|---:|---:|
| linear | 605.6 | 583.0 | 153.4 | 148.7 |
| vp | 341.5 | 346.3 | 175.1 | 168.2 |
| mvp | 290.8 | 294.5 | 151.9 | 150.9 |
| kd | 166.5 | 172.7 | 167.9 | 173.4 |
| laesa | 546.6 | 554.6 | 181.8 | 168.3 |
| lc | 307.7 | 277.6 | 148.2 | 171.7 |
| perm | 2167.5 | 2267.7 | 211.1 | 216.3 |
| bk | 201.6 | 200.0 | 180.4 | 156.0 |

Entre los índices exactos, el recorrido lineal tuvo el mayor rendimiento por
lotes en las dos huellas. En SFS, `perm` procesó más de 2 100 consultas por
segundo en ambos motores, pero acertó solo 463 de las 999 consultas con ruido
frente a las 703 del recorrido exhaustivo.

## Protocolo y comprobaciones

- Reutilizamos los catálogos y las consultas de Shazam app del
  [ensayo anterior](memoria.md). Son 999 pistas y 135 864 ventanas por huella.
  Cada pista aporta un recorte de cinco segundos y el mismo recorte con ruido
  blanco a 15 dB de relación señal/ruido. La semilla fue 42. Se leyeron los
  archivos originales de consultas, sin volver a elegir ni extraer los recortes.
- Los nueve índices nativos dan diez configuraciones al incluir dos presupuestos
  de cascada. Con dos huellas y 1 998 consultas por huella son 39 960 búsquedas
  por motor, contando una sola vez cada combinación y excluyendo calentamientos.
  Comparamos las 199 800 posiciones de los cinco primeros resultados por motor
  con la versión 0.5. Coincidieron pista, orden e inicio. El error absoluto
  máximo entre motores y frente a la versión anterior fue cero en SES y
  8,89 × 10⁻¹⁶ como cota superior en SFS. Los índices exactos también se
  comprobaron contra el recorrido lineal. Para los aproximados se cotejó cada
  configuración con su propia referencia.
- Se midió en macOS 26.5.2 ARM64 con 12 CPU lógicas, Python 3.13.3, NumPy 2.4.6,
  Apple Clang 21 y Rust 1.100.1 en modo optimizado. Un proceso nuevo por
  índice, motor y configuración, ejecutados sucesivamente. Se rotó qué motor
  empezaba y se pidió un hilo a BLAS y OpenMP. Cada proceso calentó el índice
  con tres consultas individuales o un lote antes de alternar limpio y ruido.
- El cronómetro incluye la llamada desde Python, la preparación de la consulta
  ya extraída y la devolución de resultados. La lectura, extracción y construcción
  se excluyen. El pico de RSS incluye el proceso completo hasta terminar las
  consultas, con Python, catálogos, hilos y memoria temporal. Es sensible a
  variaciones del sistema. El consumo del índice por sí solo puede ser mucho menor.
- Las aceleraciones se calculan dentro de la versión 0.6. C++ ahora conserva
  un mínimo por pista antes de ordenar, lo cual también beneficia a la ruta
  portable. Comparar directamente con la versión 0.5 mezclaría esa mejora con
  el efecto de SIMD y de los hilos.

## Implementación

Las instrucciones NEON procesan el XOR y el conteo de bits en SES y TES,
la distancia euclídea en doble precisión en SFS y los cuadrados de las
diferencias entre bytes en la selección reducida de SFS. Los bloques de
Hamming acumulan hasta 31 vectores antes de sumar sus componentes para evitar
desbordamientos. Se procesan por separado los elementos finales que no completan
un vector. Solo se midió ARM64. Otras arquitecturas usan la ruta portable
con `--kernel auto`. No se implementaron instrucciones AVX específicas.

C++ reutiliza hilos de `std::thread` y cuenta al hilo que llama entre los que
procesan pistas. Rust reutiliza un grupo de Rayon por índice. En la búsqueda
lineal y en las dos etapas de la cascada se reparten pistas. La fusión
desempata por posición global y conserva la primera ventana en caso de empate.
En un lote, los árboles, las tablas, los grupos y el recorrido lineal reparten
consultas independientes. La cascada mantiene el reparto por pistas.
Se evita crear un segundo grupo de hilos dentro de los lotes y cada índice
comparte la misma matriz entre sus hilos.

## Repetir la medición

Actualiza las extensiones y reutiliza las carpetas del
[procedimiento de MiniShazam](motores.md#repetir-la-medición) en un equipo
ARM64 con NEON. Cada salida debe ser nueva. El programa ejecuta los modos,
verifica la equivalencia entre ellos y escribe `study.md`. Para volver a
auditar las salidas de la versión 0.6, omite `--trial`. El cotejo histórico
requiere además las salidas locales de la versión 0.5.

```bash
python -m pip install -e .
python -m pip install ./rust
python examples/simd_study.py data/estudio-ses --trial data/app-ses
python examples/simd_study.py data/estudio-sfs --trial data/app-sfs
python examples/simd_study.py data/estudio-ses
```

Para una comparación breve en cualquier arquitectura, usa un ensayo existente
y deja que cada extensión elija la ruta disponible.

```bash
audioprox engines data/app-ses --output data/individual --indexes linear cascade \
  --budgets 64 128 --kernel auto --threads 8
audioprox engines data/app-ses --output data/lotes-ses --indexes linear vp kd \
  --kernel auto --threads 8 --batch-size 111
```

Conserva en local el audio, los catálogos y los archivos NPZ de resultados.

# Memoria compartida entre Rust y NumPy en 999 pistas

Este informe corresponde a la versión 0.5. Consulta también la [comparación con SIMD e hilos de la versión 0.6](simd.md).

**La búsqueda lineal en Rust evita copiar 9,33 MiB por índice SES y
29,27 MiB por índice SFS.** En el ensayo controlado, la mediana del pico
residente del proceso bajó de 197,7 a 185,1 MiB en SES y de 193,6 a
161,7 MiB en SFS. Las tres rondas reutilizaron exactamente las consultas
de Shazam app guardadas en el ensayo anterior.

- **Latencia.** Con los 999 recortes limpios, la mediana de Rust compartido
  fue un 40,9 % menor que la de C++ en SES lineal y un 16,5 % menor en SFS
  lineal. Rust con copia ya tenía una ventaja similar. La diferencia entre
  ambas variantes de Rust fue inferior al 1 % en estas búsquedas lineales.
- **Construcción.** Crear el índice SFS lineal tomó 6,65 ms con memoria
  compartida, 14,94 ms con copia en Rust y 13,18 ms en C++. En SES predominan
  el coste de formar ventanas y el empaquetado de bits.
- **Memoria.** Compartir la matriz redujo el pico mediano frente a Rust con
  copia en cinco de seis configuraciones. En SES con 128 candidatas observamos
  un aumento de 2,72 MiB, con rangos solapados. Frente a C++ hubo tres
  configuraciones con menor pico y tres con mayor pico.
- **Elección.** Para búsquedas exactas con ruido usaría SES lineal en Rust.
  Para recortes limpios usaría SFS con 64 candidatas. Esta última configuración
  conservó los 998 aciertos y redujo la mediana de 10,661 a 1,351 ms en Rust.
  Con ruido perdió 36 aciertos frente a SFS lineal. C++ sigue disponible
  como motor predeterminado.

## Identificación en las mismas consultas

Los nueve índices se probaron con diez configuraciones, incluidos los dos
tamaños de la cascada. Con dos huellas y 1 998 consultas se compararon
39 960 búsquedas por motor, sin contar las repeticiones. C++ y Rust compartido
coincidieron en las 199 800 posiciones de la clasificación y sus inicios.
El máximo error absoluto entre distancias fue cero en SES y 8,88 × 10⁻¹⁶
en SFS, con tolerancia absoluta y relativa de 10⁻¹² para L2.

En las seis configuraciones principales, las dos variantes de Rust coincidieron exactamente en los cinco resultados,
sus inicios y sus distancias. También se reprodujeron los resultados
guardados de la versión 0.4. La misma pista puede tener diferentes vecinos
si cambia el índice aproximado. La tabla cuenta aciertos de la pista de
origen en primera posición o entre las cinco primeras.

| Huella | Índice | Top 1 limpio | Top 1 con ruido | Top 5 limpio | Top 5 con ruido |
|---|---|---:|---:|---:|---:|
| SES | Lineal | 913 | 836 | 961 | 899 |
| SES | Cascada 64 | 913 | 835 | 959 | 898 |
| SES | Cascada 128 | 913 | 837 | 960 | 900 |
| SFS | Lineal | 998 | 703 | 999 | 749 |
| SFS | Cascada 64 | 998 | 667 | 999 | 700 |
| SFS | Cascada 128 | 998 | 680 | 999 | 714 |

## Cómo se comparte el catálogo

El adaptador construye una matriz contigua privada en NumPy y desactiva la
escritura. Para SES y TES congela también el arreglo de bytes que respalda la
vista `uint64`. Para SFS usa las tramas concatenadas en `float64` y comparte
las tramas solapadas entre ventanas. Los arreglos originales de quien llama a
`Catalog.index` siguen siendo independientes.

El índice conserva una referencia fuerte de PyO3 al arreglo. Cada búsqueda o
verificación comprueba tipo, dimensiones, alineación, continuidad, permiso de
escritura y número de elementos. Rust toma un préstamo de lectura durante
esa llamada. Al destruir el índice se libera su referencia a NumPy. Las pruebas
comprueban ambos extremos de la vida útil con referencias débiles.

La versión 0.5 evita una segunda asignación de la matriz de búsqueda dentro
del mismo proceso. Todavía se prepara la matriz desde las secuencias originales,
y se asignan metadatos, árboles, tablas y códigos de la cascada. Cada proceso
de medición carga su propio catálogo.

| Huella | Matriz de búsqueda por índice | Bytes que Rust deja de copiar |
|---|---|---:|
| SES | 135 864 ventanas × 9 palabras de 64 bits | 9 782 208 |
| SFS | 159 840 tramas × 24 bandas × 8 bytes | 30 689 280 |

En la API nativa de bajo nivel, `Binary` y `Euclidean` conservan la copia
predeterminada por compatibilidad. Para pasar `shared=True` se necesita un
arreglo de solo lectura sin alias que puedan modificarlo durante la vida del
índice. La API habitual `catalog.index(..., engine="rust")` prepara este arreglo
automáticamente. La propiedad `shared_bytes` cuenta sus bytes y vale cero para
el control con copia.

## Protocolo

Se reutilizaron los NPZ del [ensayo de MiniShazam](motores.md), sin extraer
huellas nuevas ni cambiar los recortes. Cada pista aporta una consulta de
cinco segundos y la misma consulta con ruido blanco a 15 dB de relación
señal/ruido. Se intercalan ambas condiciones tras tres consultas de
calentamiento. Se compara la búsqueda sobre huellas ya extraídas, con el
índice en memoria. Se pidió un hilo a BLAS y OpenMP en macOS 26.5.2 arm64. Se usaron
Python 3.13.3, NumPy 2.4.6, Apple Clang 21.0.0 y Rust 1.100.1 en modo release.

En la búsqueda lineal y en la cascada se hicieron tres rondas por huella,
con un proceso nuevo para cada motor e índice y sin ejecución simultánea
de esos procesos. En cada ronda rotamos el orden de C++, Rust compartido y
Rust con copia. El control usa el mismo binario de Rust y conserva una
copia privada al construir el índice. La tabla usa la mediana de los tres
valores de cada métrica, incluido el p95 de cada ronda.

El RSS listo mide la memoria residente tras construir el índice. Δ RSS es
el cambio respecto al proceso con el catálogo y las consultas ya cargadas. El pico
es el máximo del proceso hasta completar las consultas, con Python, NumPy,
datos y temporales. El rango muestra el menor y mayor pico de las tres
rondas. El sistema operativo puede liberar páginas entre muestras, de modo
que el cambio del RSS puede diferir del tamaño exacto de la copia eliminada.

## Resultados de las tres rondas secuenciales

### SES

3 rondas de 999 consultas por condición. Rust comparte 9.33 MiB por índice.

| Índice | Motor | Construcción (ms) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | RSS listo (MiB) | Δ RSS (MiB) | Pico (MiB) | Rango del pico (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 35.0 | 0.842 | 0.943 | 0.841 | 188.9 | 86.7 | 189.0 | 185.9–189.1 |
| linear | Rust compartido | 32.1 | 0.498 | 0.586 | 0.498 | 185.0 | 83.4 | 185.1 | 184.2–188.4 |
| linear | Rust con copia | 30.7 | 0.495 | 0.585 | 0.493 | 197.6 | 95.4 | 197.7 | 192.8–198.4 |
| cascade-64 | C++ | 123.1 | 0.413 | 0.524 | 0.407 | 199.7 | 96.7 | 199.8 | 192.1–201.5 |
| cascade-64 | Rust compartido | 124.8 | 0.425 | 0.527 | 0.419 | 190.1 | 88.0 | 190.6 | 187.0–201.4 |
| cascade-64 | Rust con copia | 119.8 | 0.417 | 0.524 | 0.411 | 203.8 | 100.8 | 203.9 | 196.4–204.2 |
| cascade-128 | C++ | 127.2 | 0.494 | 0.657 | 0.486 | 193.6 | 96.6 | 193.7 | 186.4–200.3 |
| cascade-128 | Rust compartido | 121.9 | 0.469 | 0.604 | 0.459 | 197.1 | 98.3 | 197.2 | 193.3–201.9 |
| cascade-128 | Rust con copia | 127.7 | 0.473 | 0.634 | 0.463 | 194.3 | 91.0 | 194.5 | 184.4–201.1 |

### SFS

3 rondas de 999 consultas por condición. Rust comparte 29.27 MiB por índice.

| Índice | Motor | Construcción (ms) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | RSS listo (MiB) | Δ RSS (MiB) | Pico (MiB) | Rango del pico (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | C++ | 13.2 | 12.765 | 13.260 | 12.754 | 154.4 | 28.2 | 156.7 | 150.5–164.6 |
| linear | Rust compartido | 6.6 | 10.661 | 11.067 | 10.642 | 161.6 | 31.5 | 161.7 | 155.9–165.1 |
| linear | Rust con copia | 14.9 | 10.627 | 11.061 | 10.625 | 193.6 | 61.4 | 193.6 | 182.6–194.7 |
| cascade-64 | C++ | 218.7 | 1.528 | 1.800 | 1.515 | 198.3 | 72.8 | 199.1 | 198.5–202.3 |
| cascade-64 | Rust compartido | 228.4 | 1.351 | 1.605 | 1.339 | 181.5 | 57.0 | 182.8 | 178.1–189.5 |
| cascade-64 | Rust con copia | 219.2 | 1.351 | 1.603 | 1.350 | 227.6 | 101.1 | 227.7 | 213.6–228.1 |
| cascade-128 | C++ | 215.7 | 2.399 | 2.686 | 2.382 | 187.1 | 52.0 | 191.1 | 169.1–199.1 |
| cascade-128 | Rust compartido | 217.8 | 2.082 | 2.386 | 2.069 | 207.6 | 74.0 | 207.7 | 189.0–209.8 |
| cascade-128 | Rust con copia | 208.0 | 2.077 | 2.438 | 2.058 | 217.4 | 84.7 | 219.9 | 212.3–238.1 |

## Otros siete índices con las mismas consultas

La siguiente comparación usa C++ y Rust compartido. Se ejecutó una ronda
adicional en procesos concurrentes, con hasta tres parejas de motores
compartiendo CPU y memoria. Los tiempos y picos bajo esa carga deben
considerarse por separado de las mediciones secuenciales. Las columnas
de aciertos siguen el orden limpio y ruido.

### SES

| Índice | Motor | Construcción (s) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vp | C++ | 0.131 | 2.070 | 5.867 | 2.110 | 179.7 | 913 / 836 | 961 / 899 |
| vp | Rust | 0.108 | 5.159 | 7.662 | 5.276 | 180.8 | 913 / 836 | 961 / 899 |
| mvp | C++ | 0.112 | 5.528 | 6.597 | 5.569 | 183.0 | 913 / 836 | 961 / 899 |
| mvp | Rust | 0.092 | 6.614 | 8.108 | 6.637 | 184.1 | 913 / 836 | 961 / 899 |
| kd | C++ | 0.052 | 5.295 | 6.471 | 5.346 | 177.9 | 913 / 836 | 961 / 899 |
| kd | Rust | 0.053 | 6.410 | 7.896 | 6.501 | 183.1 | 913 / 836 | 961 / 899 |
| laesa | C++ | 0.076 | 1.882 | 2.112 | 1.884 | 196.8 | 913 / 836 | 961 / 899 |
| laesa | Rust | 0.069 | 2.074 | 2.291 | 2.070 | 191.4 | 913 / 836 | 961 / 899 |
| lc | C++ | 0.264 | 1.883 | 4.054 | 1.871 | 190.2 | 913 / 836 | 961 / 899 |
| lc | Rust | 0.196 | 2.320 | 5.598 | 2.365 | 194.4 | 913 / 836 | 961 / 899 |
| bk | C++ | 0.120 | 30.787 | 35.832 | 30.809 | 193.8 | 913 / 836 | 961 / 899 |
| bk | Rust | 0.109 | 22.005 | 25.528 | 22.081 | 195.3 | 913 / 836 | 961 / 899 |
| perm | C++ | 0.228 | 2.321 | 3.066 | 2.332 | 193.4 | 861 / 760 | 910 / 822 |
| perm | Rust | 0.180 | 2.135 | 2.758 | 2.120 | 187.5 | 861 / 760 | 910 / 822 |

### SFS

| Índice | Motor | Construcción (s) | p50 limpio (ms) | p95 limpio (ms) | p50 ruido (ms) | Pico (MiB) | Top 1 limpio / ruido | Top 5 limpio / ruido |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| vp | C++ | 0.533 | 29.634 | 38.706 | 30.219 | 161.2 | 998 / 703 | 999 / 749 |
| vp | Rust | 0.470 | 29.814 | 38.225 | 29.607 | 158.1 | 998 / 703 | 999 / 749 |
| mvp | C++ | 0.385 | 41.824 | 53.196 | 41.943 | 150.2 | 998 / 703 | 999 / 749 |
| mvp | Rust | 0.361 | 41.533 | 53.080 | 41.856 | 149.9 | 998 / 703 | 999 / 749 |
| kd | C++ | 0.058 | 50.590 | 68.087 | 51.349 | 147.7 | 998 / 703 | 999 / 749 |
| kd | Rust | 0.046 | 50.909 | 67.021 | 51.046 | 152.6 | 998 / 703 | 999 / 749 |
| laesa | C++ | 0.262 | 15.067 | 19.819 | 14.971 | 161.8 | 998 / 703 | 999 / 749 |
| laesa | Rust | 0.235 | 12.486 | 16.995 | 12.393 | 152.7 | 998 / 703 | 999 / 749 |
| lc | C++ | 3.484 | 42.651 | 53.173 | 42.865 | 149.4 | 998 / 703 | 999 / 749 |
| lc | Rust | 3.884 | 43.849 | 55.471 | 43.995 | 149.6 | 998 / 703 | 999 / 749 |
| bk | C++ | 0.359 | 66.169 | 85.378 | 64.421 | 155.0 | 998 / 703 | 999 / 749 |
| bk | Rust | 0.334 | 61.219 | 80.151 | 60.010 | 152.0 | 998 / 703 | 999 / 749 |
| perm | C++ | 0.594 | 3.075 | 4.366 | 3.106 | 181.6 | 998 / 463 | 999 / 499 |
| perm | Rust | 0.561 | 2.901 | 3.922 | 2.873 | 154.2 | 998 / 463 | 999 / 499 |

## Reproducción

Actualiza ambos paquetes desde la raíz en el mismo entorno de Python.
Usa las carpetas de consultas guardadas por el [procedimiento de MiniShazam](motores.md#repetir-la-medición).
El comando `engines` nunca modifica esas carpetas. Cada salida debe ser nueva.

```bash
python -m pip install -e .
python -m pip install ./rust
for ronda in 1 2 3; do
  for fp in ses sfs; do
    audioprox engines "data/app-$fp" --output "data/mem-$fp-$ronda" \
      --indexes linear cascade --budgets 64 128 --include-copy --round "$ronda"
  done
done
for fp in ses sfs; do
  python examples/memory_report.py "data/mem-$fp-1" "data/mem-$fp-2" "data/mem-$fp-3"
done
```

El informe vuelve a cotejar las cinco posiciones de cada consulta de todas
las rondas. Las salidas NPZ se mantienen en local. Para comparar los demás
índices se pueden ejecutar las siguientes órdenes. En el ensayo se permitieron
hasta tres de estas órdenes a la vez. Ejecutarlas en serie reduce la carga.

```bash
audioprox engines data/app-sfs --output data/mem-sfs-a --indexes bk kd --parallel
audioprox engines data/app-sfs --output data/mem-sfs-b --indexes mvp vp perm --parallel
audioprox engines data/app-sfs --output data/mem-sfs-c --indexes lc laesa --parallel
audioprox engines data/app-ses --output data/mem-ses-all --indexes bk vp kd mvp perm lc laesa --parallel
```

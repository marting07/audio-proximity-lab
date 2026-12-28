"""Render the largest catalog comparison as a self-contained SVG for GitHub."""
from html import escape


def chart(runs, methods, size, *, global_index=False):
    first = runs[size, "linear", "cpp"]
    heading = f'{first["kind"].upper()} · {size:,} entradas'.replace(",", " ")
    blue, orange, dark, muted = "#17638a", "#bd4b1e", "#122b40", "#485e70"
    height = 134 + 56*len(methods)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="742" height="{height * .7:.1f}" '
           f'viewBox="0 0 1060 {height}" role="img" aria-labelledby="title desc">',
           f'<title id="title">{escape(heading)}</title>',
           '<desc id="desc">Rendimiento por lote y pico de memoria por motor. '
           'Ambos coinciden en la precisión. Véanse los valores en las tablas.</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" font-size="16">']

    def label(x, y, text, color=dark, weight=400, font=16, align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}" '
                   f'font-size="{font}" fill="{color}">{escape(str(text))}</text>')

    def bar(x, y, w, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="10" rx="2" fill="{color}"/>')

    label(20, 35, heading, weight=700, font=24)
    for x, color, lang in [(815, blue, "C++"), (925, orange, "Rust")]:
        bar(x, 23, 22, color)
        label(x+30, 35, lang, color, 700)
    for x, text in [(20, "Método"), (207, "Consultas/s"), (486, "Top 1"), (597, "Recall@5"),
                    (805, "Pico RSS (MiB)")]:
        label(x, 75, text, muted, 700)
    rows = [runs[size, m, e] for m in methods for e in ("cpp", "rust")]
    qmax = max(r["qps"] for r in rows)
    mmax = max(r["peak_mib"] for r in rows)
    for i, method in enumerate(methods):
        a, b = rows[2*i:2*i+2]
        y = 111 + 56*i
        if i % 2 == 0:
            svg.append(f'<rect y="{y-26}" width="1060" height="54" fill="#f1f6fa"/>')
        key = method.removesuffix(f'-{a["candidates"]}')
        name = {"hnsw-native": "HNSW", "hnsw": "HNSW", "linear": "SIMD lineal", "segments": "Segmentos",
                "ivfpq": "IVF-PQ"}[key]
        if a["candidates"]:
            name += f' · {a["candidates"]}'
        label(20, y+6, name, weight=700)
        label(510, y+6, f'{sum(a["top1"])} / {first["queries"]}', align="middle")
        bar(597, y-5, 110, "#dde6eb")
        bar(597, y-5, 110*a["recall5"], "#247765")
        label(774, y+6, f'{100*a["recall5"]:.1f}%', align="end")
        for row, color, dy in [(a, blue, -10), (b, orange, 11)]:
            bar(207, y+dy-5, max(1, 177*row["qps"]/qmax), color)
            label(455, y+dy+5, f'{row["qps"]:.2f}', color, 700, align="end")
            bar(805, y+dy-5, 165*row["peak_mib"]/mmax, color)
            label(1039, y+dy+5, f'{row["peak_mib"]:.1f}', color, 700, align="end")
    unit = "globales" if global_index else "por partición"
    label(20, height-13, f"El número junto al método indica candidatas {unit}. "
          "Las barras de velocidad y memoria parten de cero y usan el máximo de su columna.", muted, font=14)
    return "\n".join([*svg, "</g></svg>", ""])

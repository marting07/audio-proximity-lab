"""Compact comparison of recall, recognition and resource use in one mapped catalog."""
from html import escape


def chart(stats, size):
    rows = [row for row in stats if row['size'] == size and row['budget'] in (0, 4096)]
    fp = rows[0]['kind'].upper()
    labels = {'linear': 'SIMD exhaustivo', 'binary-hnsw': 'HNSW binario',
              'mih': 'MIH', 'ivfpq': 'IVF-PQ', 'opq': 'IVF-PQ con OPQ'}
    by_method = {(r['method'], r['finalists'], r['engine']): r for r in rows}
    methods = list(dict.fromkeys(r['method'] for r in rows))
    width, height = 1120, 514
    ink, grey, blue, green = '#122b40', '#40596c', '#18658c', '#087462'
    name = f'{fp} · {size:,} pistas'.replace(',', ' ')
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*.67:.1f}" height="{height*.67:.2f}" '
             f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
             f'<title id="title">{name}</title>',
             '<desc id="desc">Verificación completa y temporal con 4 096 candidatas por índice. '
             'Los valores exactos de cada lote figuran en las tablas.</desc>',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             '<g font-family="Arial, sans-serif">']

    def label(x, y, value, color=ink, font=18, weight=400, align='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{font}" fill="{color}" '
                     f'text-anchor="{align}" font-weight="{weight}">{escape(str(value))}</text>')

    def bar(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    label(20, 34, name, font=25, weight=700)
    label(1100, 32, '4 096 candidatas por índice  ·  8 hilos  ·  32 consultas', grey, 17, align='end')
    bar(0, 52, width, 58, ink)
    for x, header in [(20, 'Método'), (215, 'Finalistas'), (343, 'Aciertos'),
                      (506, 'Recall@5'), (710, 'Consultas/s'), (938, 'Pico (MiB)')]:
        label(x, 77, header, '#ffffff', 17, 700)
    for x, unit in [(343, 'de 32'), (506, 'de 160 vecinos'), (710, 'C++  /  Rust'), (938, 'C++  /  Rust')]:
        label(x, 99, unit, '#c9dfeb', 15)
    y = 141
    for j, method in enumerate(methods):
        if j == 1:
            bar(0, y-30, width, 144, '#edf4f8')
        label(20, y, labels[method], weight=700)
        for keep in ([0] if method == 'linear' else [0, 5, 32]):
            a, b = [by_method[method, keep, e] for e in ('cpp', 'rust')]
            label(215, y, keep or 'Sin votos', grey)
            for x, value, total, color in [(343, sum(a['top1']), 32, blue),
                                            (506, a['neighbors'], 160, green)]:
                bar(x, y-13, 86, 11, '#d3e1e6')
                bar(x, y-13, 86*value/total, 11, color)
                label(x+96, y, value, color, 18, 700)
            label(710, y, f"{a['repeat']:.2f} / {b['repeat']:.2f}")
            label(938, y, f"{a['repeat_mib']:.0f} / {b['repeat_mib']:.0f}")
            y += 48
    bar(20, 455, 1080, 1, '#c7d4da')
    label(20, 479, 'Velocidad del segundo lote. Las finalistas se verifican en todos los inicios. '
          'El exhaustivo evalúa todas las pistas.', grey, 16)
    label(20, 501, 'El pico de memoria incluye páginas mapeadas y temporales del proceso.', grey, 16)
    return '\n'.join([*parts, '</g></svg>', ''])

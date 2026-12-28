//! Candidate indexes over 24-byte descriptors. The caller reranks whole tracks.
use crate::execution::Execution;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub type Code = [u8; 24];
type Score = (i32, usize);

fn squared<const N: usize, T: Copy + Into<i32>>(a: &[T; N], b: &[T; N]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x.into() - y.into();
            d * d
        })
        .sum()
}

pub(crate) fn hamming(a: &Code, b: &Code) -> i32 {
    a.as_chunks::<8>()
        .0
        .iter()
        .zip(b.as_chunks::<8>().0)
        .map(|(&x, &y)| (u64::from_ne_bytes(x) ^ u64::from_ne_bytes(y)).count_ones() as i32)
        .sum()
}

struct Hnsw {
    binary: bool,
    base: usize,
    points: Vec<Code>,
    graph: Vec<Vec<Vec<usize>>>,
    entry: usize,
}

impl Hnsw {
    fn distance(&self, a: &Code, b: &Code) -> i32 {
        if self.binary {
            hamming(a, b)
        } else {
            squared(a, b)
        }
    }
    fn descend(&self, q: &Code, start: usize, l: usize) -> usize {
        let mut best = (self.distance(q, &self.points[start]), start);
        loop {
            let node = best.1;
            for &j in &self.graph[node][l] {
                best = best.min((self.distance(q, &self.points[j]), j));
            }
            if best.1 == node {
                return node;
            }
        }
    }

    fn beam(
        &self,
        q: &Code,
        start: usize,
        l: usize,
        ef: usize,
        seen: &mut [u32],
        stamp: u32,
    ) -> Vec<Score> {
        let mut todo = BinaryHeap::new();
        let mut best = BinaryHeap::new();
        let mut add =
            |id: usize, todo: &mut BinaryHeap<Reverse<Score>>, best: &mut BinaryHeap<Score>| {
                if seen[id] == stamp {
                    return;
                }
                seen[id] = stamp;
                let s = (self.distance(q, &self.points[id]), id);
                if best.len() < ef || s < *best.peek().unwrap() {
                    best.push(s);
                    todo.push(Reverse(s));
                    if best.len() > ef {
                        best.pop();
                    }
                }
            };
        add(start, &mut todo, &mut best);
        while let Some(Reverse(s)) = todo.pop() {
            if s > *best.peek().unwrap() {
                break;
            }
            let i = s.1;
            for &j in &self.graph[i][l] {
                add(j, &mut todo, &mut best);
            }
            // A chain at level zero preserves connectivity after pruning.
            if l == 0 && i > 0 {
                add(i - 1, &mut todo, &mut best);
            }
            if l == 0 && i + 1 < self.graph.len() {
                add(i + 1, &mut todo, &mut best);
            }
        }
        best.into_sorted_vec()
    }

    fn build(data: &[Code], base: usize) -> Self {
        Self::with_metric(data, base, false)
    }
    fn with_metric(data: &[Code], base: usize, binary: bool) -> Self {
        let mut g = Self {
            binary,
            base,
            points: data.to_vec(),
            graph: Vec::with_capacity(data.len()),
            entry: 0,
        };
        // Reuse visitation marks across all graph insertions.
        let mut seen = vec![0; data.len()];
        let mut stamp = 0u32;
        for (i, q) in data.iter().enumerate() {
            let z = ((base + i + 1) as u32).wrapping_mul(0x9e3779b9);
            let h = (((z ^ (z >> 16)).trailing_zeros() / 3) as usize).min(8);
            let mut links = vec![vec![]; h + 1];
            let levels = g.graph.first().map_or(0, |_| g.graph[g.entry].len());
            let mut p = g.entry;
            for l in (h + 1..levels).rev() {
                p = g.descend(q, p, l);
            }
            for l in (0..levels.min(h + 1)).rev() {
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen.fill(0);
                    stamp = 1;
                }
                let near = g.beam(q, p, l, 24, &mut seen, stamp);
                p = near[0].1;
                for &(_, v) in near.iter().take(8) {
                    links[l].push(v);
                    let back = &mut g.graph[v][l];
                    back.push(i);
                    if back.len() > if l == 0 { 16 } else { 8 } {
                        let pos = back
                            .iter()
                            .enumerate()
                            .max_by_key(|&(_, &id)| {
                                (
                                    if binary {
                                        hamming(&data[v], &data[id])
                                    } else {
                                        squared(&data[v], &data[id])
                                    },
                                    id,
                                )
                            })
                            .unwrap()
                            .0;
                        back.swap_remove(pos);
                    }
                }
            }
            if h >= levels {
                g.entry = i;
            }
            g.graph.push(links);
        }
        g
    }

    fn search(&self, q: &Code, ef: usize) -> Vec<Score> {
        let mut p = self.entry;
        for l in (1..self.graph[p].len()).rev() {
            p = self.descend(q, p, l);
        }
        self.beam(q, p, 0, ef, &mut vec![0; self.graph.len()], 1)
    }
}

fn nearest<const D: usize>(x: &[i32; D], book: &[[i32; D]]) -> usize {
    book.iter()
        .enumerate()
        .min_by_key(|(_, c)| squared(x, c))
        .unwrap()
        .0
}

// Integer centroids keep assignment, ties and residuals reproducible across engines.
fn train<const D: usize>(data: &[[i32; D]], k: usize) -> Vec<[i32; D]> {
    let k = k.min(data.len());
    let mut book: Vec<_> = (0..k).map(|j| data[j * data.len() / k]).collect();
    for _ in 0..5 {
        let mut sums = vec![[0; D]; k];
        let mut counts = vec![0; k];
        for x in data {
            let i = nearest(x, &book);
            counts[i] += 1;
            for (s, v) in sums[i].iter_mut().zip(x) {
                *s += v;
            }
        }
        for j in 0..k {
            if counts[j] > 0 {
                book[j] = sums[j].map(|s| s / counts[j]);
            }
        }
    }
    book
}

fn residual(x: &[i32; 24], center: &[i32; 24], j: usize) -> [i32; 4] {
    std::array::from_fn(|d| x[j * 4 + d] - center[j * 4 + d])
}

// OPQ on coarse residuals. Q15 matches the rounding in native/ann.hpp.
pub(crate) type Rotation = [[i32; 24]; 24];
pub(crate) fn project(x: &[i32; 24], r: &Rotation) -> [i32; 24] {
    r.map(|row| {
        let sum: i32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
        (sum + if sum < 0 { -16384 } else { 16384 }) / 32768
    })
}
fn part(x: &[i32; 24], j: usize) -> [i32; 4] {
    x[j * 4..j * 4 + 4].try_into().unwrap()
}
fn fit_books(samples: &[[i32; 24]]) -> [Vec<[i32; 4]>; 6] {
    std::array::from_fn(|j| {
        let rows: Vec<_> = samples.iter().map(|x| part(x, j)).collect();
        train(&rows, 16)
    })
}
fn optimize(samples: &[[i32; 24]]) -> Rotation {
    let mut r = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 32768 } else { 0 }));
    let mut best = r;
    let mut lowest = i64::MAX;
    for pass in 0..=6 {
        let y: Vec<_> = samples.iter().map(|x| project(x, &r)).collect();
        let books = fit_books(&y);
        let mut cross = [[0f64; 24]; 24];
        let mut loss = 0i64;
        for row in y {
            for (j, book) in books.iter().enumerate() {
                let x = part(&row, j);
                let code = &book[nearest(&x, book)];
                loss += i64::from(squared(&x, code));
                for (a, &v) in row.iter().enumerate() {
                    for (b, &z) in code.iter().enumerate() {
                        cross[a][4 * j + b] += f64::from(v * z);
                    }
                }
            }
        }
        if loss < lowest {
            lowest = loss;
            best = r;
        }
        if pass == 6 {
            break;
        }
        // Improve the orthogonal fit with a cyclic sweep of plane rotations.
        let mut matrix = r.map(|row| row.map(f64::from));
        for i in 0..24 {
            for j in i + 1..24 {
                let mut c = cross[i][i] + cross[j][j];
                let mut s = cross[j][i] - cross[i][j];
                let norm = (c * c + s * s).sqrt();
                if norm == 0. {
                    continue;
                }
                c /= norm;
                s /= norm;
                for rows in [&mut cross, &mut matrix] {
                    for k in 0..24 {
                        let (a, b) = (rows[i][k], rows[j][k]);
                        rows[i][k] = c * a + s * b;
                        rows[j][k] = c * b - s * a;
                    }
                }
            }
        }
        r = matrix.map(|row| row.map(|v| v.round() as i32));
    }
    best
}

struct IvfPq {
    coarse: Vec<[i32; 24]>,
    books: [Vec<[i32; 4]>; 6],
    lists: Vec<Vec<(u32, [u8; 6])>>,
}

impl IvfPq {
    fn build(data: &[Code]) -> Self {
        Self::with_cells(data, 32, false).0
    }
    fn with_cells(data: &[Code], cells: usize, opq: bool) -> (Self, Option<Rotation>) {
        let n = data.len().min(32 * cells);
        let sample: Vec<_> = (0..n)
            .map(|i| data[i * data.len() / n].map(i32::from))
            .collect();
        let coarse = train(&sample, cells);
        let mut rows: Vec<[i32; 24]> = sample
            .iter()
            .map(|x| {
                let center = &coarse[nearest(x, &coarse)];
                std::array::from_fn(|j| x[j] - center[j])
            })
            .collect();
        let rotation = opq.then(|| optimize(&rows));
        if let Some(r) = &rotation {
            for x in &mut rows {
                *x = project(x, r);
            }
        }
        let books = fit_books(&rows);
        let mut lists = vec![vec![]; coarse.len()];
        for (id, code) in data.iter().enumerate() {
            let x = code.map(i32::from);
            let c = nearest(&x, &coarse);
            let mut diff = std::array::from_fn(|j| x[j] - coarse[c][j]);
            if let Some(r) = &rotation {
                diff = project(&diff, r);
            }
            let codes = std::array::from_fn(|j| nearest(&part(&diff, j), &books[j]) as u8);
            lists[c].push((id as u32, codes));
        }
        (
            Self {
                coarse,
                books,
                lists,
            },
            rotation,
        )
    }

    fn search(&self, q: &Code, owners: &[usize], costs: &mut [i32], budget: usize) {
        let x = q.map(i32::from);
        let mut probes: Vec<_> = self
            .coarse
            .iter()
            .enumerate()
            .map(|(i, c)| (squared(&x, c), i))
            .collect();
        probes.sort_unstable();
        let mut found = 0;
        for (visited, (_, c)) in probes.into_iter().enumerate() {
            let mut lut = [[0; 16]; 6];
            for (j, book) in self.books.iter().enumerate() {
                let r = residual(&x, &self.coarse[c], j);
                for (z, center) in book.iter().enumerate() {
                    lut[j][z] = squared(&r, center);
                }
            }
            for &(id, code) in &self.lists[c] {
                let d = code
                    .iter()
                    .enumerate()
                    .map(|(j, &z)| lut[j][z as usize])
                    .sum();
                let score = &mut costs[owners[id as usize]];
                found += usize::from(*score == i32::MAX);
                *score = (*score).min(d);
            }
            if visited >= 3 && found >= budget {
                break;
            }
        }
    }
}

enum Structure {
    Graphs(Vec<Hnsw>),
    Pq(IvfPq),
    Postings(Vec<Vec<Vec<u32>>>),
}

#[pyo3::pyclass(module = "audioprox_rust", frozen)]
pub struct Router {
    owners: Vec<usize>,
    pub tracks: usize,
    index: Structure,
}

impl Router {
    pub fn build(
        data: &[Code],
        ids: &[i64],
        method: &str,
        tracks: usize,
        execution: &Execution,
    ) -> Result<Self, &'static str> {
        if data.len() != ids.len()
            || ids.len() > i32::MAX as usize
            || ids.first() != Some(&0)
            || ids.last() != Some(&(tracks as i64 - 1))
            || ids
                .windows(2)
                .any(|p| p[1] < p[0] || p[1] >= tracks as i64 || p[1] - p[0] > 1)
        {
            return Err("Invalid descriptor owners");
        }
        let owners = ids.iter().map(|&x| x as usize).collect();
        let n = data.len();
        let index = match method {
            "hnsw-native" => {
                let parts = n.min(4);
                Structure::Graphs(execution.map(parts, |j| {
                    let start = j * n / parts;
                    Hnsw::build(&data[start..(j + 1) * n / parts], start)
                }))
            }
            "ivfpq" => Structure::Pq(IvfPq::build(data)),
            "segments" => Structure::Postings(execution.map(24, |j| {
                let mut lists = vec![vec![]; 256];
                for (i, x) in data.iter().enumerate() {
                    lists[x[j] as usize].push(i as u32);
                }
                lists
            })),
            _ => return Err("Unknown router"),
        };
        Ok(Self {
            owners,
            tracks,
            index,
        })
    }

    pub fn select(&self, q: &Code, budget: usize) -> Vec<usize> {
        let budget = budget.min(self.tracks);
        let mut costs = vec![i32::MAX; self.tracks];
        match &self.index {
            Structure::Graphs(graphs) => {
                for g in graphs {
                    for (d, i) in g.search(q, budget.max(96)) {
                        let score = &mut costs[self.owners[g.base + i]];
                        *score = (*score).min(d);
                    }
                }
            }
            Structure::Postings(lists) => {
                let mut votes = vec![0u8; self.owners.len()];
                costs.fill(0);
                for (j, &v) in q.iter().enumerate() {
                    for &i in &lists[j][v as usize] {
                        let i = i as usize;
                        let score = &mut costs[self.owners[i]];
                        votes[i] += 1;
                        *score = (*score).min(-i32::from(votes[i]));
                    }
                }
            }
            Structure::Pq(pq) => pq.search(q, &self.owners, &mut costs, budget),
        }
        let mut ids: Vec<_> = (0..self.tracks).collect();
        if budget < ids.len() {
            ids.select_nth_unstable_by_key(budget, |&t| (costs[t], t));
            ids.truncate(budget);
        }
        ids
    }
}

pub(crate) const BUCKETS: usize = 12 * 65536;
pub(crate) fn key(x: &Code, j: usize) -> usize {
    (j << 16) + usize::from(u16::from_be_bytes([x[2 * j], x[2 * j + 1]]))
}

// Identical int32 layout in native/mapped.hpp. All offsets count words.
#[pyo3::pyfunction]
pub fn mapped_build<'py>(
    py: pyo3::Python<'py>,
    codes: numpy::PyReadonlyArray2<'py, u8>,
    method: &str,
) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<i32>>> {
    use numpy::{IntoPyArray, PyUntypedArrayMethods};
    use pyo3::exceptions::PyValueError;
    let n = codes.shape()[0];
    if !(1..=20_000_000).contains(&n) || codes.shape()[1] != 24 || !codes.is_c_contiguous() {
        return Err(PyValueError::new_err("Invalid descriptors"));
    }
    let data = codes.as_slice()?.as_chunks::<24>().0;
    let mut w = Vec::new();
    match method {
        "hnsw" | "binary-hnsw" => {
            let h = Hnsw::with_metric(data, 0, method == "binary-hnsw");
            w.reserve(19 * n + 2);
            w.resize(n + 2, 0);
            w[0] = h.entry as i32;
            for (i, node) in h.graph.iter().enumerate() {
                w[i + 1] = w.len() as i32;
                for (l, links) in node.iter().enumerate() {
                    let end = w.len() + if l == 0 { 16 } else { 8 };
                    w.extend(links.iter().map(|&v| v as i32));
                    w.resize(end, -1);
                }
            }
            w[n + 1] = w.len() as i32;
        }
        "mih" => {
            w.resize(BUCKETS + 1 + 12 * n, 0);
            w[0] = (BUCKETS + 1) as i32;
            for x in data {
                for j in 0..12 {
                    w[key(x, j) + 1] += 1;
                }
            }
            for i in 1..=BUCKETS {
                w[i] += w[i - 1];
            }
            let mut cursor = w[..BUCKETS].to_vec();
            for (i, x) in data.iter().enumerate() {
                for j in 0..12 {
                    let b = key(x, j);
                    w[cursor[b] as usize] = i as i32;
                    cursor[b] += 1;
                }
            }
        }
        "ivfpq" | "opq" => {
            let (pq, rotation) = IvfPq::with_cells(data, 128, method == "opq");
            if let Some(r) = rotation {
                w.extend_from_slice(r.as_flattened());
            }
            w.reserve(2 * n + 4096);
            w.push(pq.coarse.len() as i32);
            w.push(pq.books[0].len() as i32);
            w.extend_from_slice(pq.coarse.as_flattened());
            for book in pq.books {
                w.extend_from_slice(book.as_flattened());
            }
            let offsets = w.len();
            w.resize(offsets + pq.lists.len() + 1, 0);
            for (j, list) in pq.lists.iter().enumerate() {
                w[offsets + j] = w.len() as i32;
                for &(id, code) in list {
                    let packed = code
                        .iter()
                        .enumerate()
                        .fold(0, |acc, (r, &z)| acc | (i32::from(z) << (4 * r)));
                    w.push(id as i32);
                    w.push(packed);
                }
            }
            w[offsets + pq.lists.len()] = w.len() as i32;
        }
        _ => return Err(PyValueError::new_err("Invalid mapped index")),
    }
    Ok(w.into_pyarray(py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_bounds_and_layer_membership() {
        let data: Vec<Code> = (0..1024)
            .map(|i| std::array::from_fn(|j| ((i * 43 + j * 17) % 251) as u8))
            .collect();
        let g = Hnsw::build(&data, 0);
        assert!(g.graph[g.entry].len() > 1);
        for (i, levels) in g.graph.iter().enumerate() {
            assert!(levels.len() <= g.graph[g.entry].len());
            for (l, links) in levels.iter().enumerate() {
                assert!(links.len() <= if l == 0 { 16 } else { 8 });
                for &id in links {
                    assert_ne!(i, id);
                    assert!(g.graph[id].len() > l);
                }
            }
        }
        let mut brute: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(i, x)| (squared(x, &data[23]), i))
            .collect();
        brute.sort_unstable();
        assert_eq!(g.search(&data[23], data.len()), brute);
    }

    #[test]
    fn residual_codebooks_and_empty_cells() {
        let mut data = vec![[0; 24]; 128];
        data[127] = [255; 24];
        let index = IvfPq::build(&data);
        assert_eq!(index.lists.iter().map(Vec::len).sum::<usize>(), data.len());
        assert!(index.lists.iter().any(Vec::is_empty));
        let mut costs = vec![i32::MAX; data.len()];
        let owners: Vec<_> = (0..data.len()).collect();
        index.search(&data[127], &owners, &mut costs, data.len());
        assert_eq!(costs[127], 0);
        assert!(costs[..127].iter().all(|&c| c == 24 * 255 * 255));
    }
}

//! Query flat routing tables and fixed-length, memory-mapped track matrices.
//! NumPy owns the read-only mappings throughout each call.
use crate::ann::Code;
use crate::execution::{Execution, HAS_NEON};
use crate::metric::Metric;
use numpy::PyArrayMethods;
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

type Score = (i32, usize);
type Check<T> = Result<T, &'static str>;
const INVALID: &str = "Invalid persistent index or query";

struct View<'a> {
    w: &'a [i32],
    codes: &'a [Code],
}

impl View<'_> {
    fn score(&self, q: &Code, i: usize) -> Check<Score> {
        let x = self.codes.get(i).ok_or(INVALID)?;
        Ok((u8_distance(q, x), i))
    }
    fn node(&self, i: usize) -> Check<&[i32]> {
        if i >= self.codes.len() {
            return Err(INVALID);
        }
        let a = self.w[i + 1] as usize;
        let end = self.w[i + 2] as usize;
        let node = self.w.get(a..end).ok_or(INVALID)?;
        if a < self.codes.len() + 2 || !(16..=80).contains(&node.len()) || node.len() % 8 != 0 {
            return Err(INVALID);
        }
        Ok(node)
    }
    fn graph(&self, q: &Code, ef: usize) -> Check<Vec<Score>> {
        let n = self.codes.len();
        if self.w.len() < n + 2
            || self.w[1] as usize != n + 2
            || self.w[n + 1] as usize != self.w.len()
        {
            return Err(INVALID);
        }
        let mut start = self.score(q, self.w[0] as usize)?;
        for l in (1..self.node(start.1)?.len() / 8 - 1).rev() {
            loop {
                let prev = start.1;
                let layer = self.node(prev)?.get(8 + 8 * l..16 + 8 * l).ok_or(INVALID)?;
                for &v in layer.iter().take_while(|&&v| v != -1) {
                    start = start.min(self.score(q, v as usize)?);
                }
                if prev == start.1 {
                    break;
                }
            }
        }
        let mut seen = HashSet::new();
        let mut todo = BinaryHeap::new();
        let mut best = BinaryHeap::new();
        let mut add = |id: usize,
                       todo: &mut BinaryHeap<Reverse<Score>>,
                       best: &mut BinaryHeap<Score>|
         -> Check<()> {
            if seen.insert(id) {
                let s = self.score(q, id)?;
                if best.len() < ef || s < *best.peek().unwrap() {
                    todo.push(Reverse(s));
                    best.push(s);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
            Ok(())
        };
        add(start.1, &mut todo, &mut best)?;
        while let Some(Reverse(s)) = todo.pop() {
            if s > *best.peek().unwrap() {
                break;
            }
            let i = s.1;
            for &v in self.node(i)?[..16].iter().take_while(|&&v| v != -1) {
                add(v as usize, &mut todo, &mut best)?;
            }
            if i > 0 {
                add(i - 1, &mut todo, &mut best)?;
            }
            if i + 1 < n {
                add(i + 1, &mut todo, &mut best)?;
            }
        }
        Ok(best.into_sorted_vec())
    }

    fn pq(&self, q: &Code, need: usize) -> Check<Vec<Score>> {
        let w = self.w;
        let n = self.codes.len();
        let k = n.min(128);
        let b = n.min(16);
        let books = 2 + 24 * k;
        let off = books + 24 * b;
        if w.len() != off + k + 1 + 2 * n
            || w[0] as usize != k
            || w[1] as usize != b
            || w[off] as usize != off + k + 1
            || w[off + k] as usize != w.len()
            || w[2..off].iter().any(|v| !(-255..=255).contains(v))
        {
            return Err(INVALID);
        }
        let centers = w[2..books].as_chunks::<24>().0;
        let mut probes: Vec<Score> = centers
            .iter()
            .enumerate()
            .map(|(i, x)| {
                (
                    q.iter()
                        .zip(x)
                        .map(|(&a, &v)| (i32::from(a) - v).pow(2))
                        .sum(),
                    i,
                )
            })
            .collect();
        probes.sort_unstable();
        // Keeping anchors * limit rows guarantees at least limit distinct
        // tracks without materializing every row of the cells we probe.
        let mut out = BinaryHeap::with_capacity(need);
        for (visited, (_, c)) in probes.into_iter().enumerate() {
            let mut lut = [[0; 16]; 6];
            for (j, row) in lut.iter_mut().enumerate() {
                for (z, d) in row.iter_mut().take(b).enumerate() {
                    for t in 0..4 {
                        let col = 4 * j + t;
                        *d +=
                            (i32::from(q[col]) - centers[c][col] - w[books + 4 * (j * b + z) + t])
                                .pow(2);
                    }
                }
            }
            let a = w[off + c] as usize;
            let end = w[off + c + 1] as usize;
            let list = w.get(a..end).ok_or(INVALID)?;
            if a < off + k + 1 || list.len() % 2 != 0 {
                return Err(INVALID);
            }
            for &[id, packed] in list.as_chunks::<2>().0 {
                if id as usize >= n || !(0..1 << 24).contains(&packed) {
                    return Err(INVALID);
                }
                let mut d = 0;
                for (j, row) in lut.iter().enumerate() {
                    let z = ((packed >> (4 * j)) & 15) as usize;
                    if z >= b {
                        return Err(INVALID);
                    }
                    d += row[z];
                }
                let score = (d, id as usize);
                if out.len() < need {
                    out.push(score);
                } else if score < *out.peek().unwrap() {
                    *out.peek_mut().unwrap() = score;
                }
            }
            if visited >= 3 && out.len() >= need {
                break;
            }
        }
        Ok(out.into_sorted_vec())
    }
    fn select(&self, q: &Code, method: &str, anchors: usize, limit: usize) -> Check<Vec<usize>> {
        let mut ef = 96.max(2 * limit);
        loop {
            let scores = if method == "hnsw" {
                self.graph(q, ef)?
            } else {
                self.pq(q, limit * anchors)?
            };
            let mut seen = HashSet::new();
            let ids: Vec<_> = scores
                .into_iter()
                .map(|(_, id)| id / anchors)
                .filter(|&t| seen.insert(t))
                .take(limit)
                .collect();
            if ids.len() == limit {
                return Ok(ids);
            }
            if method != "hnsw" || ef >= self.codes.len() {
                return Err(INVALID);
            }
            ef *= 2;
        }
    }
}

fn u8_distance(q: &Code, x: &Code) -> i32 {
    q.iter()
        .zip(x)
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).pow(2))
        .sum()
}

#[pyfunction]
pub fn mapped_select(
    words: PyReadonlyArray1<'_, i32>,
    codes: PyReadonlyArray2<'_, u8>,
    queries: PyReadonlyArray2<'_, u8>,
    method: &str,
    anchors: usize,
    limit: usize,
    threads: usize,
) -> PyResult<Vec<Vec<usize>>> {
    let n = codes.shape()[0];
    if !(1..=20_000_000).contains(&n)
        || codes.shape()[1] != 24
        || queries.shape()[1] != 24
        || !matches!(method, "hnsw" | "ivfpq")
        || !(1..=7).contains(&anchors)
        || !n.is_multiple_of(anchors)
        || !(1..=n / anchors).contains(&limit)
        || !words.data().is_aligned()
        || !codes.is_c_contiguous()
        || !queries.is_c_contiguous()
    {
        return Err(PyValueError::new_err(INVALID));
    }
    let view = View {
        w: words.as_slice()?,
        codes: codes.as_slice()?.as_chunks::<24>().0,
    };
    let qs = queries.as_slice()?.as_chunks::<24>().0;
    let ex = Execution::new("auto", threads).map_err(PyValueError::new_err)?;
    ex.map(qs.len(), |i| view.select(&qs[i], method, anchors, limit))
        .into_iter()
        .collect::<Check<_>>()
        .map_err(PyValueError::new_err)
}

type Hit = (f64, usize, usize);
fn offer(hits: &mut Vec<Hit>, hit: Hit, k: usize) {
    if hits.len() == k && hits[k - 1] <= hit {
        return;
    }
    let pos = hits.partition_point(|&h| h < hit);
    hits.insert(pos, hit);
    hits.truncate(k);
}
trait Track: numpy::Element + Sync {
    const WIDTH: usize;
    const STEP: usize;
    fn evaluate(track: &[Self], q: &[Self], id: usize) -> Hit;
}
impl Track for f64 {
    const WIDTH: usize = 600;
    const STEP: usize = 24;
    fn evaluate(track: &[Self], q: &[Self], id: usize) -> Hit {
        let mut best = (f64::INFINITY, id, 0);
        for (i, row) in track.windows(600).step_by(24).enumerate() {
            let d = f64::distance(row, q, HAS_NEON);
            if d < best.0 {
                best = (d, id, i);
            }
        }
        best
    }
}
fn words9(row: &[u8]) -> [u64; 9] {
    std::array::from_fn(|j| u64::from_ne_bytes(row[8 * j..8 * j + 8].try_into().unwrap()))
}
impl Track for u8 {
    const WIDTH: usize = 72;
    const STEP: usize = 3;
    fn evaluate(track: &[Self], q: &[Self], id: usize) -> Hit {
        let query = words9(q);
        let mut best = (f64::INFINITY, id, 0);
        for (i, row) in track.windows(72).step_by(3).enumerate() {
            let d = u64::distance(&words9(row), &query, HAS_NEON);
            if d < best.0 {
                best = (d, id, i);
            }
        }
        best.0 /= 576.;
        best
    }
}
fn scan<T: Track>(
    data: PyReadonlyArray2<'_, T>,
    queries: PyReadonlyArray2<'_, T>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    let tracks = data.shape()[0];
    let stride = data.shape()[1];
    let count = queries.shape()[0];
    let m = ids.shape()[1];
    if tracks > 20_000_000
        || stride < T::WIDTH
        || !stride.is_multiple_of(T::STEP)
        || queries.shape()[1] != T::WIDTH
        || ids.shape()[0] != count
        || !(1..=tracks).contains(&k)
        || (m != 0 && m < k)
        || !data.is_c_contiguous()
        || !queries.is_c_contiguous()
        || !ids.is_c_contiguous()
        || !data.data().is_aligned()
        || !queries.data().is_aligned()
        || !ids.data().is_aligned()
    {
        return Err(PyValueError::new_err(INVALID));
    }
    let db = data.as_slice()?;
    let qs = queries.as_slice()?;
    let selected = ids.as_slice()?;
    let ex = Execution::new("auto", threads).map_err(PyValueError::new_err)?;
    let eval = |i: usize, t: usize| {
        T::evaluate(
            &db[t * stride..(t + 1) * stride],
            &qs[i * T::WIDTH..(i + 1) * T::WIDTH],
            t,
        )
    };
    if m > 0 {
        if selected.iter().any(|&v| v as usize >= tracks) {
            return Err(PyValueError::new_err(INVALID));
        }
        return Ok(ex.map(count, |i| {
            let mut hits = vec![];
            for &v in &selected[i * m..(i + 1) * m] {
                offer(&mut hits, eval(i, v as usize), k);
            }
            hits
        }));
    }
    let parts = ex.map(threads, |s| {
        let mut out = vec![vec![]; count];
        for t in tracks * s / threads..tracks * (s + 1) / threads {
            for (i, hits) in out.iter_mut().enumerate() {
                offer(hits, eval(i, t), k);
            }
        }
        out
    });
    let mut out = vec![vec![]; count];
    for part in parts {
        for (result, hits) in out.iter_mut().zip(part) {
            for hit in hits {
                offer(result, hit, k);
            }
        }
    }
    Ok(out)
}
#[pyfunction]
pub fn mapped_ses(
    data: PyReadonlyArray2<'_, u8>,
    queries: PyReadonlyArray2<'_, u8>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    scan(data, queries, ids, k, threads)
}
#[pyfunction]
pub fn mapped_sfs(
    data: PyReadonlyArray2<'_, f64>,
    queries: PyReadonlyArray2<'_, f64>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    scan(data, queries, ids, k, threads)
}

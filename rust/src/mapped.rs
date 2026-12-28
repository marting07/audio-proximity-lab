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
    binary: bool,
    rotation: Option<&'a crate::ann::Rotation>,
}

impl View<'_> {
    fn score(&self, q: &Code, i: usize) -> Check<Score> {
        let x = self.codes.get(i).ok_or(INVALID)?;
        Ok((
            if self.binary {
                crate::ann::hamming(q, x)
            } else {
                u8_distance(q, x)
            },
            i,
        ))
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

    fn mih(&self, q: &Code, limit: usize, anchors: usize) -> Check<Vec<Score>> {
        let need = limit * anchors;
        use crate::ann::{key, BUCKETS};
        let n = self.codes.len();
        let w = self.w;
        if w.len() != BUCKETS + 1 + 12 * n
            || w[0] as usize != BUCKETS + 1
            || w[BUCKETS] as usize != w.len()
        {
            return Err(INVALID);
        }
        let mut seen = vec![0u64; n.div_ceil(64)];
        let mut best = BinaryHeap::with_capacity(need);
        let mut visit = |id: usize, best: &mut BinaryHeap<Score>| -> Check<()> {
            if id >= n {
                return Err(INVALID);
            }
            let mask = 1u64 << (id % 64);
            if seen[id / 64] & mask != 0 {
                return Ok(());
            }
            seen[id / 64] |= mask;
            let score = self.score(q, id)?;
            if best.len() < need {
                best.push(score);
            } else if score < *best.peek().unwrap() {
                *best.peek_mut().unwrap() = score;
            }
            Ok(())
        };
        for j in 0..12 {
            for bit in 0..=16 {
                let b = key(q, j) ^ if bit == 16 { 0 } else { 1 << bit };
                let a = w[b] as usize;
                if a <= BUCKETS {
                    return Err(INVALID);
                }
                for &v in w.get(a..w[b + 1] as usize).ok_or(INVALID)? {
                    visit(v as usize, &mut best)?;
                }
            }
        }
        if best.len() < need
            && best
                .iter()
                .map(|&(_, id)| id / anchors)
                .collect::<HashSet<_>>()
                .len()
                < limit
        {
            for i in 0..n {
                visit(i, &mut best)?;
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
        let prefix = if self.rotation.is_some() { 576 } else { 0 };
        if w.len() != off + k + 1 + 2 * n
            || w[0] as usize != k
            || w[1] as usize != b
            || w[off] as usize != prefix + off + k + 1
            || w[off + k] as usize != prefix + w.len()
            || w[2..books].iter().any(|v| !(0..=255).contains(v))
            || w[books..off].iter().any(|v| {
                let bound = if self.rotation.is_some() { 1300 } else { 255 };
                !(-bound..=bound).contains(v)
            })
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
            let mut diff = std::array::from_fn(|i| i32::from(q[i]) - centers[c][i]);
            if let Some(r) = self.rotation {
                diff = crate::ann::project(&diff, r);
            }
            let mut lut = [[0; 16]; 6];
            for (j, row) in lut.iter_mut().enumerate() {
                for (z, d) in row.iter_mut().take(b).enumerate() {
                    for t in 0..4 {
                        let col = 4 * j + t;
                        *d += (diff[col] - w[books + 4 * (j * b + z) + t]).pow(2);
                    }
                }
            }
            let a = (w[off + c] as usize).checked_sub(prefix).ok_or(INVALID)?;
            let end = (w[off + c + 1] as usize)
                .checked_sub(prefix)
                .ok_or(INVALID)?;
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
            let scores = if matches!(method, "hnsw" | "binary-hnsw") {
                self.graph(q, ef)?
            } else if method == "mih" {
                self.mih(q, limit, anchors)?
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
            if matches!(method, "ivfpq" | "opq" | "mih") || ef >= self.codes.len() {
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
        || !matches!(method, "hnsw" | "binary-hnsw" | "ivfpq" | "opq" | "mih")
        || !(1..=64).contains(&anchors)
        || !n.is_multiple_of(anchors)
        || !(1..=n / anchors).contains(&limit)
        || !words.data().is_aligned()
        || !codes.is_c_contiguous()
        || !queries.is_c_contiguous()
    {
        return Err(PyValueError::new_err(INVALID));
    }
    let mut w = words.as_slice()?;
    let rotation = if method == "opq" {
        if w.len() < 576 || w[..576].iter().any(|v| !(-32780..=32780).contains(v)) {
            return Err(PyValueError::new_err(INVALID));
        }
        let (matrix, rest) = w.split_at(576);
        w = rest;
        Some(matrix.as_chunks::<24>().0.try_into().unwrap())
    } else {
        None
    };
    let view = View {
        rotation,
        binary: matches!(method, "binary-hnsw" | "mih"),
        w,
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
    const GROUPS: usize;
    fn fragment(track: &[Self], q: &[Self], j: usize) -> i32;
    fn evaluate(track: &[Self], q: &[Self], id: usize) -> Hit;
}
impl Track for f64 {
    const WIDTH: usize = 600;
    const STEP: usize = 24;
    const GROUPS: usize = 5;
    fn fragment(track: &[Self], q: &[Self], j: usize) -> i32 {
        let a = (5 * j + 2) * 24;
        let d = f64::distance(&track[a..a + 24], &q[a..a + 24], HAS_NEON);
        (d * 4096.).round().min(1_000_000.) as i32
    }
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
    const GROUPS: usize = 6;
    fn fragment(track: &[Self], q: &[Self], j: usize) -> i32 {
        let a = 12 * j;
        track[a..a + 12]
            .iter()
            .zip(&q[a..a + 12])
            .map(|(&x, &y)| (x ^ y).count_ones() as i32)
            .sum()
    }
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
// Integer thresholds give the same offset votes across the two engines.
fn temporal<T: Track>(track: &[T], q: &[T], id: usize) -> Hit {
    let n = (track.len() - T::WIDTH) / T::STEP + 1;
    let mut ranks: Vec<_> = (0..n).map(|i| (0i32, 0i32, i)).collect();
    let mut errors = vec![0; n];
    for j in 0..T::GROUPS {
        let mut low = i32::MAX;
        let mut sum = 0i64;
        for (i, e) in errors.iter_mut().enumerate() {
            *e = T::fragment(&track[i * T::STEP..], q, j);
            low = low.min(*e);
            sum += i64::from(*e);
            ranks[i].1 += *e;
        }
        for (r, &e) in ranks.iter_mut().zip(&errors) {
            if i64::from(e - low) * 5 * n as i64 <= 2 * (sum - i64::from(low) * n as i64) {
                r.0 -= 1;
            }
        }
    }
    if n > 8 {
        ranks.select_nth_unstable(8);
        ranks.truncate(8);
    }
    let mut best = (f64::INFINITY, id, 0);
    for (_, _, i) in ranks {
        let a = i * T::STEP;
        let d = T::evaluate(&track[a..a + T::WIDTH], q, id).0;
        if (d, id, i) < best {
            best = (d, id, i);
        }
    }
    best
}

fn scan<T: Track, const VOTE: bool>(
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
    if (VOTE && m == 0)
        || tracks > 20_000_000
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
                let t = v as usize;
                let hit = if VOTE {
                    temporal(
                        &db[t * stride..(t + 1) * stride],
                        &qs[i * T::WIDTH..(i + 1) * T::WIDTH],
                        t,
                    )
                } else {
                    eval(i, t)
                };
                offer(&mut hits, hit, k);
            }
            if VOTE {
                let mut exact = vec![];
                for (_, t, _) in hits {
                    offer(&mut exact, eval(i, t), k);
                }
                exact
            } else {
                hits
            }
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
    scan::<_, false>(data, queries, ids, k, threads)
}
#[pyfunction]
pub fn mapped_sfs(
    data: PyReadonlyArray2<'_, f64>,
    queries: PyReadonlyArray2<'_, f64>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    scan::<_, false>(data, queries, ids, k, threads)
}
#[pyfunction]
pub fn temporal_ses(
    data: PyReadonlyArray2<'_, u8>,
    queries: PyReadonlyArray2<'_, u8>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    scan::<_, true>(data, queries, ids, k, threads)
}
#[pyfunction]
pub fn temporal_sfs(
    data: PyReadonlyArray2<'_, f64>,
    queries: PyReadonlyArray2<'_, f64>,
    ids: PyReadonlyArray2<'_, i32>,
    k: usize,
    threads: usize,
) -> PyResult<Vec<Vec<Hit>>> {
    scan::<_, true>(data, queries, ids, k, threads)
}

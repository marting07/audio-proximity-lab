//! Shared storage and metrics for both the exhaustive and indexed paths.
use crate::execution::Execution;
use std::ops::{Deref, Range};

pub trait Metric: Copy + Send + Sync {
    type Code: Copy + Sync;
    const BINARY: bool;
    fn distance(x: &[Self], y: &[Self], neon: bool) -> f64;
    fn screen(x: &[Self::Code], y: &[Self::Code], neon: bool) -> u32;
    fn coordinate(x: &[Self], axis: usize) -> f64;
}

impl Metric for u64 {
    type Code = u64;
    const BINARY: bool = true;

    #[inline]
    fn distance(x: &[Self], y: &[Self], neon: bool) -> f64 {
        Self::screen(x, y, neon) as f64
    }
    #[inline]
    fn screen(x: &[u64], y: &[u64], neon: bool) -> u32 {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if neon {
            return crate::neon::bits(x, y);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let _ = neon;
        #[inline]
        fn count(x: &[u64], y: &[u64]) -> u32 {
            x.iter().zip(y).map(|(a, b)| (a ^ b).count_ones()).sum()
        }
        // Unroll the common 384-bit screen and 576-bit SES distance.
        match (x.len(), y.len()) {
            (6, 6) => count(&x[..6], &y[..6]),
            (9, 9) => count(&x[..9], &y[..9]),
            _ => count(x, y),
        }
    }
    fn coordinate(x: &[Self], axis: usize) -> f64 {
        ((x[axis / 64] >> (axis % 64)) & 1) as f64
    }
}

impl Metric for f64 {
    type Code = u8;
    const BINARY: bool = false;

    #[inline]
    fn distance(x: &[Self], y: &[Self], neon: bool) -> f64 {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if neon {
            return crate::neon::l2(x, y);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let _ = neon;
        // Same eight accumulators and reduction order as the C++ kernel.
        let mut lanes = [0.0; 8];
        let (xs, tail_x) = x.as_chunks::<8>();
        let (ys, tail_y) = y.as_chunks::<8>();
        for (a, b) in xs.iter().zip(ys) {
            for i in 0..8 {
                let d = a[i] - b[i];
                lanes[i] += d * d;
            }
        }
        let mut sum: f64 = lanes.into_iter().sum();
        for (a, b) in tail_x.iter().zip(tail_y) {
            sum += (a - b) * (a - b);
        }
        sum.sqrt()
    }

    #[inline]
    fn screen(x: &[u8], y: &[u8], neon: bool) -> u32 {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if neon {
            return crate::neon::quantized(x, y);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let _ = neon;
        #[inline]
        fn squared(x: &[u8], y: &[u8]) -> u32 {
            x.iter()
                .zip(y)
                .map(|(&a, &b)| {
                    let delta = u16::from(a.abs_diff(b));
                    u32::from(delta * delta)
                })
                .sum()
        }
        if x.len() == 96 && y.len() == 96 {
            squared(&x[..96], &y[..96])
        } else {
            squared(x, y)
        }
    }
    fn coordinate(x: &[Self], axis: usize) -> f64 {
        x[axis]
    }
}

pub type Hit = (f64, usize);
pub type Results = (Vec<Hit>, usize);

/// Independent of the sample buffer, so the index can outlive a NumPy borrow.
pub struct Layout {
    pub exec: Execution,
    sample_count: usize,
    pub owners: Vec<u32>,
    starts: Vec<usize>,
    pub dim: usize,
    stride: usize,
}

impl Layout {
    pub fn new<T: Metric>(
        samples: &[T],
        stride: usize,
        labels: &[i64],
        width: usize,
    ) -> Result<Self, &'static str> {
        let dim = stride.checked_mul(width).ok_or("Window too wide")?;
        if dim == 0
            || dim > i32::MAX as usize / 64
            || (T::BINARY && width != 1)
            || labels.is_empty()
            || labels.len() > i32::MAX as usize
        {
            return Err("Invalid window dimensions");
        }
        let mut starts = Vec::new();
        let mut owners = Vec::with_capacity(labels.len());
        for (i, &owner) in labels.iter().enumerate() {
            if owner == starts.len() as i64 {
                starts.push(i);
            } else if owner < 0 || owner != starts.len() as i64 - 1 {
                return Err("Expected contiguous track IDs starting at zero");
            }
            owners.push(owner as u32);
        }
        let required = (labels.len() + starts.len() * (width - 1)).checked_mul(stride);
        if required != Some(samples.len()) {
            return Err("Invalid frame layout");
        }
        starts.push(labels.len());
        Ok(Self {
            exec: Execution::default(),
            sample_count: samples.len(),
            owners,
            starts,
            dim,
            stride,
        })
    }
    pub fn bytes<T>(&self) -> usize {
        self.sample_count * std::mem::size_of::<T>()
    }
    pub fn tracks(&self) -> usize {
        self.starts.len() - 1
    }
    pub fn len(&self) -> usize {
        self.owners.len()
    }
    fn range(&self, track: usize) -> Range<usize> {
        self.starts[track]..self.starts[track + 1]
    }
    pub fn shortlist<T: Metric>(
        &self,
        codes: &[T::Code],
        q: &[T::Code],
        budget: usize,
    ) -> Result<Vec<usize>, &'static str> {
        if q.is_empty() || q.len() > 32768 || codes.len() != self.len() * q.len() || budget == 0 {
            return Err("Invalid screen dimensions or candidate count");
        }
        let mut scores = self.exec.map(self.tracks(), |t| {
            let r = self.range(t);
            let block = &codes[r.start * q.len()..r.end * q.len()];
            let min = block
                .chunks_exact(q.len())
                .map(|x| T::screen(x, q, self.exec.neon))
                .min()
                .unwrap();
            (min, t)
        });
        if budget < scores.len() {
            scores.select_nth_unstable(budget);
            scores.truncate(budget);
        }
        Ok(scores.into_iter().map(|(_, t)| t).collect())
    }

    pub fn view<'a, T>(&'a self, samples: &'a [T]) -> Result<Corpus<'a, T>, &'static str> {
        if samples.len() != self.sample_count {
            return Err("Catalog buffer size changed");
        }
        Ok(Corpus {
            layout: self,
            samples,
        })
    }
}

pub struct Corpus<'a, T> {
    layout: &'a Layout,
    samples: &'a [T],
}

impl<T> Deref for Corpus<'_, T> {
    type Target = Layout;
    fn deref(&self) -> &Layout {
        self.layout
    }
}

impl<T: Metric> Corpus<'_, T> {
    #[inline]
    pub fn row(&self, id: usize) -> &[T] {
        let start = id * self.stride + self.owners[id] as usize * (self.dim - self.stride);
        &self.samples[start..start + self.dim]
    }
    // Reuse overlapping frames. A track contributes exactly one local minimum.
    pub fn scan(&self, q: &[T], k: usize, ids: Option<&[usize]>) -> Results {
        let mut top = Top::new(self, k);
        let n = ids.map_or_else(|| self.tracks(), <[usize]>::len);
        let minima = self.exec.map(n, |i| {
            let t = ids.map_or(i, |list| list[i]);
            let r = self.range(t);
            let base = r.start * self.stride + t * (self.dim - self.stride);
            let mut best = (f64::INFINITY, r.start);
            for (j, id) in r.clone().enumerate() {
                let offset = base + j * self.stride;
                let d = T::distance(&self.samples[offset..offset + self.dim], q, self.exec.neon);
                if d < best.0 {
                    best = (d, id);
                }
            }
            (best, r.len())
        });
        for ((distance, id), count) in minima {
            top.count += count;
            top.offer(id, distance);
        }
        top.finish()
    }
}

/// Sorted list of the k best distinct tracks. Resolve ties by global row.
pub struct Top<'a, T> {
    pub db: &'a Corpus<'a, T>,
    hits: Vec<Hit>,
    k: usize,
    count: usize,
}

impl<'a, T: Metric> Top<'a, T> {
    pub fn new(db: &'a Corpus<'a, T>, k: usize) -> Self {
        Self {
            db,
            k,
            hits: Vec::with_capacity(k.min(db.tracks()) + 1),
            count: 0,
        }
    }
    pub fn radius(&self) -> f64 {
        if self.hits.len() < self.k {
            f64::INFINITY
        } else {
            self.hits[self.k - 1].0
        }
    }
    pub fn offer(&mut self, id: usize, d: f64) {
        let hit = (d, id);
        if self.hits.len() == self.k && hit >= self.hits[self.k - 1] {
            return;
        }
        let owner = self.db.owners[id];
        if let Some(pos) = self
            .hits
            .iter()
            .position(|&(_, i)| self.db.owners[i] == owner)
        {
            if hit >= self.hits[pos] {
                return;
            }
            self.hits.remove(pos);
        }
        let pos = self.hits.partition_point(|old| *old < hit);
        self.hits.insert(pos, hit);
        self.hits.truncate(self.k);
    }
    #[inline]
    pub fn check(&mut self, id: usize, q: &[T]) -> f64 {
        let d = T::distance(self.db.row(id), q, self.db.exec.neon);
        self.count += 1;
        self.offer(id, d);
        d
    }
    pub fn finish(self) -> Results {
        (self.hits, self.count)
    }
}

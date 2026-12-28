//! LAESA and reference permutations use identical caller-supplied pivots.
use crate::metric::{Corpus, Metric, Top};

pub struct Table {
    pivots: Vec<usize>,
    values: Vec<f64>,
    permutation: bool,
}

fn ranks(values: &mut [f64]) {
    let mut ids = [0_usize; 32];
    let active = &mut ids[..values.len()];
    for (j, id) in active.iter_mut().enumerate() {
        *id = j;
    }
    active.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));
    for (rank, &i) in active.iter().enumerate() {
        values[i] = rank as f64;
    }
}

impl Table {
    pub fn build<T: Metric>(
        db: &Corpus<T>,
        pivots: Vec<usize>,
        permutation: bool,
    ) -> Result<Self, &'static str> {
        let m = db.len().min(if permutation { 32 } else { 16 });
        if pivots.len() != m
            || pivots
                .iter()
                .enumerate()
                .any(|(j, &p)| p >= db.len() || pivots[..j].contains(&p))
        {
            return Err("Invalid reference IDs");
        }
        let mut values = Vec::with_capacity(db.len() * m);
        for i in 0..db.len() {
            values.extend(
                pivots
                    .iter()
                    .map(|&p| T::distance(db.row(i), db.row(p), db.exec.neon)),
            );
            if permutation {
                ranks(&mut values[i * m..]);
            }
        }
        Ok(Self {
            pivots,
            values,
            permutation,
        })
    }
    pub fn visit<T: Metric>(&self, top: &mut Top<T>, q: &[T]) {
        let mut seen = vec![false; top.db.len()];
        let mut values: Vec<f64> = self
            .pivots
            .iter()
            .map(|&id| {
                seen[id] = true;
                top.check(id, q)
            })
            .collect();
        if self.permutation {
            ranks(&mut values);
        }
        let mut scores = if self.permutation {
            Vec::with_capacity(seen.len())
        } else {
            Vec::new()
        };
        for (i, row) in self.values.chunks_exact(values.len()).enumerate() {
            if seen[i] {
                continue;
            }
            let mut diffs = values.iter().zip(row).map(|(x, y)| (x - y).abs());
            if self.permutation {
                scores.push((diffs.sum::<f64>() as usize, i));
            } else if diffs.all(|delta| delta <= top.radius() + 1e-10) {
                top.check(i, q);
            }
        }
        if !self.permutation {
            return;
        }
        let budget = 256.max(seen.len().div_ceil(20)).min(scores.len());
        if budget < scores.len() {
            scores.select_nth_unstable(budget);
        }
        for &(_, i) in &scores[..budget] {
            top.check(i, q);
        }
        if !top.radius().is_finite() {
            scores[budget..].sort_unstable();
            for &(_, i) in &scores[budget..] {
                top.check(i, q);
                if top.radius().is_finite() {
                    break;
                }
            }
        }
    }
}

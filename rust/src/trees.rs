//! Exact branch-and-bound searches. Keep equal-distance branches for tie breaks.
use crate::metric::{Corpus, Metric, Top};
use std::collections::BTreeMap;
const EPS: f64 = 1e-10;
const LEAF: usize = 128;

pub enum Tree {
    Leaf(Vec<usize>),
    Axis {
        axis: usize,
        split: f64,
        children: Box<[Tree; 2]>,
    },
    Radial {
        first: usize,
        second: Option<usize>,
        children: Vec<Shell>,
    },
}

pub struct Shell {
    low: [f64; 2],
    high: [f64; 2],
    tree: Tree,
}

impl Tree {
    pub fn kd<T: Metric>(db: &Corpus<T>, mut ids: Vec<usize>, mut axis: usize) -> Self {
        let axes = if T::BINARY { db.dim * 64 } else { db.dim };
        if ids.len() <= LEAF || axis >= axes {
            return Self::Leaf(ids);
        }
        let (mid, split) = if T::BINARY {
            loop {
                let mut left = 0;
                for i in 0..ids.len() {
                    if T::coordinate(db.row(ids[i]), axis) == 0.0 {
                        ids.swap(i, left);
                        left += 1;
                    }
                }
                if left > 0 && left < ids.len() {
                    break (left, 0.5);
                }
                axis += 1;
                if axis == axes {
                    return Self::Leaf(ids);
                }
            }
        } else {
            let mid = ids.len() / 2;
            let value = |i: usize| T::coordinate(db.row(i), axis);
            ids.select_nth_unstable_by(mid, |&i, &j| value(i).total_cmp(&value(j)));
            (mid, value(ids[mid]))
        };
        let right = ids.split_off(mid);
        Self::Axis {
            axis,
            split,
            children: Box::new([Self::kd(db, ids, axis + 1), Self::kd(db, right, axis + 1)]),
        }
    }

    pub fn vp<T: Metric>(db: &Corpus<T>, mut ids: Vec<usize>, multi: bool) -> Self {
        if ids.len() <= LEAF {
            return Self::Leaf(ids);
        }
        let first = ids.pop().unwrap();
        let second = if multi { ids.pop() } else { None };
        let mut entries: Vec<_> = ids
            .into_iter()
            .map(|i| {
                let d = |p| T::distance(db.row(i), db.row(p), db.exec.neon);
                (i, [d(first), second.map_or(0.0, d)])
            })
            .collect();
        entries.sort_unstable_by(|x, y| x.1[0].total_cmp(&y.1[0]));
        let (shells, sectors) = if multi { (3, 3) } else { (2, 1) };
        let mut children = Vec::with_capacity(shells * sectors);
        let n = entries.len();
        for s in 0..shells {
            let shell = &mut entries[n * s / shells..n * (s + 1) / shells];
            if multi {
                shell.sort_unstable_by(|x, y| x.1[1].total_cmp(&y.1[1]));
            }
            for t in 0..sectors {
                let group = &shell[shell.len() * t / sectors..shell.len() * (t + 1) / sectors];
                let mut low = [f64::INFINITY; 2];
                let mut high = [0.0_f64; 2];
                let mut members = Vec::with_capacity(group.len());
                for &(i, d) in group {
                    members.push(i);
                    for j in 0..2 {
                        low[j] = low[j].min(d[j]);
                        high[j] = high[j].max(d[j]);
                    }
                }
                children.push(Shell {
                    low,
                    high,
                    tree: Self::vp(db, members, multi),
                });
            }
        }
        Self::Radial {
            first,
            second,
            children,
        }
    }

    pub fn visit<T: Metric>(&self, top: &mut Top<T>, q: &[T], bound: f64) {
        match self {
            Self::Leaf(ids) => {
                for &i in ids {
                    top.check(i, q);
                }
            }
            Self::Axis {
                axis,
                split,
                children,
            } => {
                let gap = T::coordinate(q, *axis) - split;
                let near = usize::from(gap >= 0.0);
                children[near].visit(top, q, bound);
                let next = bound + if T::BINARY { 1.0 } else { gap * gap };
                let lower = if T::BINARY { next } else { next.sqrt() };
                if lower <= top.radius() + EPS {
                    children[1 - near].visit(top, q, next);
                }
            }
            Self::Radial {
                first,
                second,
                children,
            } => {
                let d = [
                    top.check(*first, q),
                    second.map_or(0.0, |i| top.check(i, q)),
                ];
                let mut order = [(0.0, 0); 9];
                for (i, child) in children.iter().enumerate() {
                    let gap = |j: usize| (child.low[j] - d[j]).max(d[j] - child.high[j]);
                    order[i] = (gap(0).max(gap(1)), i);
                }
                let active = &mut order[..children.len()];
                active.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                for &(lower, i) in active.iter() {
                    if lower > top.radius() + EPS {
                        break;
                    }
                    children[i].tree.visit(top, q, 0.0);
                }
            }
        }
    }
}

pub struct BK {
    pivot: usize,
    duplicates: Vec<usize>,
    edges: BTreeMap<u32, usize>,
}

impl BK {
    fn shell<T: Metric>(d: f64) -> u32 {
        if T::BINARY {
            d as u32
        } else {
            (16.0 * d).ceil() as u32
        }
    }
    fn new(pivot: usize) -> Self {
        Self {
            pivot,
            duplicates: Vec::new(),
            edges: BTreeMap::new(),
        }
    }
    pub fn build<T: Metric>(db: &Corpus<T>) -> Vec<Self> {
        let mut nodes = Vec::with_capacity(db.len());
        nodes.push(Self::new(0));
        for id in 1..db.len() {
            let mut pos = 0;
            loop {
                let key = Self::shell::<T>(T::distance(
                    db.row(nodes[pos].pivot),
                    db.row(id),
                    db.exec.neon,
                ));
                if key == 0 {
                    nodes[pos].duplicates.push(id);
                    break;
                }
                if let Some(&child) = nodes[pos].edges.get(&key) {
                    pos = child;
                } else {
                    let next = nodes.len();
                    nodes[pos].edges.insert(key, next);
                    nodes.push(Self::new(id));
                    break;
                }
            }
        }
        nodes
    }
    pub fn visit<T: Metric>(nodes: &[Self], top: &mut Top<T>, q: &[T]) {
        let mut stack = vec![0];
        while let Some(i) = stack.pop() {
            let node = &nodes[i];
            let d = top.check(node.pivot, q);
            for &id in &node.duplicates {
                top.offer(id, d);
            }
            let r = Self::shell::<T>(top.radius() + EPS);
            let key = Self::shell::<T>(d);
            let range = key.saturating_sub(r)..=key.saturating_add(r);
            stack.extend(node.edges.range(range).map(|(_, id)| *id));
        }
    }
}

pub struct Cluster {
    center: usize,
    radius: f64,
    members: Box<[usize]>,
}

impl Cluster {
    pub fn build<T: Metric>(db: &Corpus<T>, mut ids: Vec<usize>) -> Vec<Self> {
        let mut clusters = Vec::new();
        while let Some(center) = ids.pop() {
            let mut order: Vec<_> = ids
                .drain(..)
                .map(|i| (T::distance(db.row(i), db.row(center), db.exec.neon), i))
                .collect();
            if order.len() > 1024 {
                order.select_nth_unstable_by(1024, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                ids.extend(order.drain(1024..).map(|(_, i)| i));
            }
            let radius = order.iter().map(|h| h.0).fold(0.0, f64::max);
            // Do not retain the full partition scratch buffer in each cluster.
            let members = order.iter().map(|h| h.1).collect();
            clusters.push(Self {
                center,
                radius,
                members,
            });
        }
        clusters
    }
    pub fn visit<T: Metric>(clusters: &[Self], top: &mut Top<T>, q: &[T]) {
        for c in clusters {
            let d = top.check(c.center, q);
            if d <= top.radius() + c.radius + EPS {
                for &i in &c.members {
                    top.check(i, q);
                }
            }
            if d + top.radius() + EPS < c.radius {
                break;
            }
        }
    }
}

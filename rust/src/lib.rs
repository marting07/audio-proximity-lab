//! Safe Rust counterpart of audioprox._native. Arrays are borrowed only during
//! a call. Each constructed index owns its compact corpus for its lifetime.
mod metric;
mod table;
mod trees;

use metric::{Corpus, Metric, Results, Top};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use table::Table;
use trees::{Cluster, Tree, BK};

enum Method {
    Linear,
    Tree(Tree),
    Bk(Vec<BK>),
    Clusters(Vec<Cluster>),
    Table(Table),
}

struct Index<T> {
    db: Corpus<T>,
    method: Method,
}

impl<T: Metric> Index<T> {
    fn new(db: Corpus<T>, key: &str, pivots: Vec<usize>) -> Result<Self, &'static str> {
        let ids = || (0..db.len()).collect();
        let method = match key {
            "linear" => Method::Linear,
            "kd" => Method::Tree(Tree::kd(&db, ids(), 0)),
            "vp" | "mvp" => Method::Tree(Tree::vp(&db, ids(), key == "mvp")),
            "bk" => Method::Bk(BK::build(&db)),
            "lc" => Method::Clusters(Cluster::build(&db, ids())),
            "laesa" | "perm" => Method::Table(Table::build(&db, pivots, key == "perm")?),
            _ => return Err("Unknown index"),
        };
        Ok(Self { db, method })
    }

    fn search(&self, q: &[T], k: usize) -> Results {
        let mut top = Top::new(&self.db, k);
        match &self.method {
            Method::Linear => return self.db.scan(q, k, 0..self.db.tracks()),
            Method::Tree(t) => t.visit(&mut top, q, 0.0),
            Method::Bk(nodes) => BK::visit(nodes, &mut top, q),
            Method::Clusters(groups) => Cluster::visit(groups, &mut top, q),
            Method::Table(t) => t.visit(&mut top, q),
        }
        top.finish()
    }
}

macro_rules! expose {
    ($name:ident,$value:ty,$code:ty) => {
        #[pyclass(module = "audioprox_rust", frozen)]
        struct $name(Index<$value>);

        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (matrix, owners, method, width, pivots=Vec::new()))]
            fn new(
                matrix: PyReadonlyArray2<'_, $value>,
                owners: PyReadonlyArray1<'_, i64>,
                method: &str,
                width: usize,
                pivots: Vec<usize>,
            ) -> PyResult<Self> {
                if !matrix.is_c_contiguous() {
                    return Err(PyValueError::new_err("Expected C layout"));
                }
                let db = Corpus::new(
                    matrix.as_slice()?,
                    matrix.shape()[1],
                    owners.as_slice()?,
                    width,
                )
                .map_err(PyValueError::new_err)?;
                Ok(Self(
                    Index::new(db, method, pivots).map_err(PyValueError::new_err)?,
                ))
            }

            fn search(&self, query: PyReadonlyArray1<'_, $value>, k: usize) -> PyResult<Results> {
                let q = query.as_slice()?;
                if q.len() != self.0.db.dim || k == 0 {
                    return Err(PyValueError::new_err("Invalid query"));
                }
                Ok(self.0.search(q, k))
            }

            fn shortlist(
                &self,
                codes: PyReadonlyArray2<'_, $code>,
                query: PyReadonlyArrayDyn<'_, $code>,
                budget: usize,
            ) -> PyResult<Vec<usize>> {
                if !codes.is_c_contiguous() || codes.shape()[0] != self.0.db.len() {
                    return Err(PyValueError::new_err("Invalid code matrix"));
                }
                self.0
                    .db
                    .shortlist(codes.as_slice()?, query.as_slice()?, budget)
                    .map_err(PyValueError::new_err)
            }

            fn verify(
                &self,
                query: PyReadonlyArray1<'_, $value>,
                k: usize,
                ids: Vec<usize>,
            ) -> PyResult<Results> {
                let q = query.as_slice()?;
                if q.len() != self.0.db.dim
                    || k == 0
                    || ids.is_empty()
                    || ids.iter().any(|&i| i >= self.0.db.tracks())
                {
                    return Err(PyValueError::new_err("Invalid verification request"));
                }
                Ok(self.0.db.scan(q, k, ids.into_iter()))
            }
        }
    };
}
expose!(Binary, u64, u64);
expose!(Euclidean, f64, u8);

#[pymodule]
fn audioprox_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Binary>()?;
    module.add_class::<Euclidean>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_counts_and_stable_ties() {
        let db = Corpus::new(&[3_u64, 0, 0, 1, 1], 1, &[0, 0, 1, 2, 2], 1).unwrap();
        let (hits, count) = db.scan(&[0], 2, [2, 1, 0].into_iter());
        assert_eq!(count, 5);
        assert_eq!(hits, vec![(0.0, 1), (0.0, 2)]);
        assert_eq!(u64::distance(&[0; 9], &[u64::MAX; 9]), 576.0);
    }

    #[test]
    fn euclidean_rows_do_not_cross_tracks() {
        let db = Corpus::new(&[1., 2., 3., 4., 5.], 1, &[0, 0, 1], 2).unwrap();
        assert_eq!(db.row(1), &[2., 3.]);
        assert_eq!(db.row(2), &[4., 5.]);
        let (hits, _) = db.scan(&[3., 4.], 2, 0..2);
        assert_eq!(hits, vec![(2.0_f64.sqrt(), 1), (2.0_f64.sqrt(), 2)]);
        assert_eq!(f64::screen(&[255; 96], &[0; 96]), 96 * 255 * 255);
    }

    #[test]
    fn invalid_layouts_and_pivots_are_errors() {
        assert!(Corpus::new(&[0_u64; 2], 1, &[0, 2], 1).is_err());
        assert!(Corpus::new(&[0_u64; 2], 1, &[0, 1], 2).is_err());
        assert!(Corpus::new(&[0.; 3], 1, &[0, 1], 2).is_err());
        let db = Corpus::new(&[0_u64; 2], 1, &[0, 1], 1).unwrap();
        assert!(db.shortlist(&[0], &[0], 1).is_err());
        assert!(Table::build(&db, vec![1, 1], false).is_err());
    }

    #[test]
    fn exact_indexes_agree_on_hamming_with_duplicates() {
        let samples: Vec<u64> = (0_u64..3000).map(|n| n.wrapping_mul(71) % 1297).collect();
        let ids: Vec<i64> = (0..3000).map(|i| i / 100).collect();
        let make = || Corpus::new(&samples, 1, &ids, 1).unwrap();
        let db = make();
        for method in ["kd", "bk", "vp", "mvp", "lc", "laesa"] {
            let ix = Index::new(make(), method, (0..16).collect()).unwrap();
            for q in [[0], [31], [u64::MAX], [1023]] {
                assert_eq!(
                    ix.search(&q, 5).0,
                    db.scan(&q, 5, 0..db.tracks()).0,
                    "{method}"
                );
            }
        }
    }
}

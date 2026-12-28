//! The index retains NumPy storage, never a pointer or slice into Python memory.
//! A fresh read guard bounds every access to the duration of the native call.
mod ann;
mod execution;
mod mapped;
mod metric;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod table;
mod trees;

use metric::{Corpus, Layout, Metric, Results, Top};
use numpy::{
    Element, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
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

impl Method {
    fn build<T: Metric>(
        db: &Corpus<T>,
        key: &str,
        pivots: Vec<usize>,
    ) -> Result<Self, &'static str> {
        let ids = || (0..db.len()).collect();
        let method = match key {
            "linear" => Method::Linear,
            "kd" => Method::Tree(Tree::kd(db, ids(), 0)),
            "vp" | "mvp" => Method::Tree(Tree::vp(db, ids(), key == "mvp")),
            "bk" => Method::Bk(BK::build(db)),
            "lc" => Method::Clusters(Cluster::build(db, ids())),
            "laesa" | "perm" => Method::Table(Table::build(db, pivots, key == "perm")?),
            _ => return Err("Unknown index"),
        };
        Ok(method)
    }

    fn search<T: Metric>(&self, db: &Corpus<T>, q: &[T], k: usize) -> Results {
        let mut top = Top::new(db, k);
        match self {
            Method::Linear => return db.scan(q, k, None),
            Method::Tree(t) => t.visit(&mut top, q, 0.0),
            Method::Bk(nodes) => BK::visit(nodes, &mut top, q),
            Method::Clusters(groups) => Cluster::visit(groups, &mut top, q),
            Method::Table(t) => t.visit(&mut top, q),
        }
        top.finish()
    }
}

// Keep snapshot semantics for low-level callers supplying writable arrays.
enum Storage<T> {
    Shared(Py<PyAny>),
    Snapshot(Vec<T>),
}

struct Index<T> {
    layout: Layout,
    storage: Storage<T>,
    method: Method,
}

impl<T: Metric + Element> Index<T> {
    fn with_corpus<R>(&self, py: Python<'_>, run: impl FnOnce(&Corpus<T>) -> R) -> PyResult<R> {
        let guard;
        let samples = match &self.storage {
            Storage::Snapshot(values) => values.as_slice(),
            Storage::Shared(owner) => {
                // Recheck dtype, rank and layout even for direct extension callers.
                let array = owner.bind(py).cast::<PyArray2<T>>()?;
                if array.getattr("flags")?.getattr("writeable")?.is_truthy()?
                    || !array.is_c_contiguous()
                    || !array.data().is_aligned()
                {
                    return Err(PyValueError::new_err(
                        "Expected a read-only, aligned C catalog",
                    ));
                }
                guard = array
                    .try_readonly()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                guard.as_slice()?
            }
        };
        let db = self.layout.view(samples).map_err(PyValueError::new_err)?;
        Ok(run(&db))
    }
}

macro_rules! expose {
    ($name:ident,$value:ty,$code:ty) => {
        #[pyclass(module = "audioprox_rust", frozen)]
        struct $name(Index<$value>);

        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (matrix, owners, method, width, pivots=Vec::new(), *, shared=false, kernel="auto", threads=1))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                matrix: PyReadonlyArray2<'_, $value>,
                owners: PyReadonlyArray1<'_, i64>,
                method: &str,
                width: usize,
                pivots: Vec<usize>,
                shared: bool,
                kernel: &str,
                threads: usize,
            ) -> PyResult<Self> {
                if !matrix.is_c_contiguous()
                    || !matrix.data().is_aligned()
                    || !owners.data().is_aligned()
                {
                    return Err(PyValueError::new_err("Expected aligned C layout"));
                }
                if shared && matrix.getattr("flags")?.getattr("writeable")?.is_truthy()? {
                    return Err(PyValueError::new_err("Shared catalog must be read-only"));
                }
                let samples = matrix.as_slice()?;
                let mut layout = Layout::new(samples, matrix.shape()[1], owners.as_slice()?, width)
                    .map_err(PyValueError::new_err)?;
                layout.exec = execution::Execution::new(kernel,threads).map_err(PyValueError::new_err)?;
                let db = layout.view(samples).map_err(PyValueError::new_err)?;
                let method = Method::build(&db, method, pivots).map_err(PyValueError::new_err)?;
                let storage = if !shared {
                    Storage::Snapshot(samples.to_vec())
                } else {
                    Storage::Shared((*matrix).clone().into_any().unbind())
                };
                Ok(Self(Index {
                    layout,
                    storage,
                    method,
                }))
            }

            #[getter]
            fn threads(&self) -> usize {
                self.0.layout.exec.threads()
            }

            #[getter]
            fn kernel(&self) -> &'static str {
                if self.0.layout.exec.neon { "neon" } else { "portable" }
            }

            fn search_batch(
                &self,
                py: Python<'_>,
                queries: PyReadonlyArray2<'_, $value>,
                k: usize,
            ) -> PyResult<Vec<Results>> {
                let dim = self.0.layout.dim;
                if !queries.is_c_contiguous()
                    || !queries.data().is_aligned()
                    || queries.shape()[1] != dim
                    || k == 0
                {
                    return Err(PyValueError::new_err("Invalid batch"));
                }
                let values = queries.as_slice()?;
                self.0.with_corpus(py, |db| {
                    db.exec.map(values.len() / dim, |i| {
                        self.0.method.search(db, &values[i * dim..(i + 1) * dim], k)
                    })
                })
            }

            #[getter]
            fn shared_bytes(&self) -> usize {
                match self.0.storage {
                    Storage::Shared(_) => self.0.layout.bytes::<$value>(),
                    Storage::Snapshot(_) => 0,
                }
            }

            fn search(
                &self,
                py: Python<'_>,
                query: PyReadonlyArray1<'_, $value>,
                k: usize,
            ) -> PyResult<Results> {
                let q = query.as_slice()?;
                if q.len() != self.0.layout.dim || k == 0 {
                    return Err(PyValueError::new_err("Invalid query"));
                }
                self.0.with_corpus(py, |db| self.0.method.search(db, q, k))
            }

            fn make_router(
                &self,
                codes: PyReadonlyArray2<'_,u8>,
                labels: PyReadonlyArray1<'_,i64>,
                method: &str,
            ) -> PyResult<ann::Router> {
                if codes.shape()[1] != 24 || !codes.is_c_contiguous()
                    || !labels.is_c_contiguous() || !labels.data().is_aligned() {
                    return Err(PyValueError::new_err("Invalid routing descriptors"));
                }
                ann::Router::build(codes.as_slice()?.as_chunks::<24>().0, labels.as_slice()?,
                    method,self.0.layout.tracks(),&self.0.layout.exec).map_err(PyValueError::new_err)
            }

            fn routed_batch(
                &self,
                py: Python<'_>,
                queries: PyReadonlyArray2<'_,$value>,
                codes: PyReadonlyArray2<'_,u8>,
                router: &ann::Router,
                k: usize,
                budget: usize,
            ) -> PyResult<Vec<Results>> {
                let dim=self.0.layout.dim;
                if !queries.is_c_contiguous() || !queries.data().is_aligned()
                    || queries.shape()[1] != dim || k==0 || budget<k
                    || !codes.is_c_contiguous() || codes.shape()!=[queries.shape()[0],24]
                    || router.tracks!=self.0.layout.tracks() {
                    return Err(PyValueError::new_err("Invalid routed batch"));
                }
                let rows=queries.as_slice()?;
                let points=codes.as_slice()?.as_chunks::<24>().0;
                self.0.with_corpus(py, |db| db.exec.map(points.len(),|i|{
                    let ids=router.select(&points[i],budget);
                    db.scan(&rows[i*dim..(i+1)*dim],k,Some(&ids))
                }))
            }

            fn shortlist(
                &self,
                codes: PyReadonlyArray2<'_, $code>,
                query: PyReadonlyArrayDyn<'_, $code>,
                budget: usize,
            ) -> PyResult<Vec<usize>> {
                if !codes.is_c_contiguous() || codes.shape()[0] != self.0.layout.len() {
                    return Err(PyValueError::new_err("Invalid code matrix"));
                }
                self.0
                    .layout
                    .shortlist::<$value>(codes.as_slice()?, query.as_slice()?, budget)
                    .map_err(PyValueError::new_err)
            }

            fn verify(
                &self,
                py: Python<'_>,
                query: PyReadonlyArray1<'_, $value>,
                k: usize,
                ids: Vec<usize>,
            ) -> PyResult<Results> {
                let q = query.as_slice()?;
                if q.len() != self.0.layout.dim
                    || k == 0
                    || ids.is_empty()
                    || ids.iter().any(|&i| i >= self.0.layout.tracks())
                {
                    return Err(PyValueError::new_err("Invalid verification request"));
                }
                self.0.with_corpus(py, |db| db.scan(q, k, Some(&ids)))
            }
        }
    };
}
expose!(Binary, u64, u64);
expose!(Euclidean, f64, u8);

#[pymodule]
fn audioprox_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ann::mapped_build, module)?)?;
    module.add_function(wrap_pyfunction!(mapped::mapped_select, module)?)?;
    module.add_function(wrap_pyfunction!(mapped::temporal_ses, module)?)?;
    module.add_function(wrap_pyfunction!(mapped::temporal_sfs, module)?)?;
    module.add_function(wrap_pyfunction!(mapped::mapped_ses, module)?)?;
    module.add_function(wrap_pyfunction!(mapped::mapped_sfs, module)?)?;
    module.add_class::<ann::Router>()?;
    module.add_class::<Binary>()?;
    module.add_class::<Euclidean>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_counts_and_stable_ties() {
        let samples = [3_u64, 0, 0, 1, 1];
        let layout = Layout::new(&samples, 1, &[0, 0, 1, 2, 2], 1).unwrap();
        let db = layout.view(&samples).unwrap();
        let (hits, count) = db.scan(&[0], 2, Some(&[2, 1, 0]));
        assert_eq!(count, 5);
        assert_eq!(hits, vec![(0.0, 1), (0.0, 2)]);
        assert_eq!(u64::distance(&[0; 9], &[u64::MAX; 9], false), 576.0);
    }

    #[test]
    fn euclidean_rows_do_not_cross_tracks() {
        let samples = [1., 2., 3., 4., 5.];
        let layout = Layout::new(&samples, 1, &[0, 0, 1], 2).unwrap();
        let db = layout.view(&samples).unwrap();
        assert_eq!(db.row(1), &[2., 3.]);
        assert_eq!(db.row(2), &[4., 5.]);
        let (hits, _) = db.scan(&[3., 4.], 2, None);
        assert_eq!(hits, vec![(2.0_f64.sqrt(), 1), (2.0_f64.sqrt(), 2)]);
        assert_eq!(f64::screen(&[255; 96], &[0; 96], false), 96 * 255 * 255);
    }

    #[test]
    fn invalid_layouts_and_pivots_are_errors() {
        assert!(Layout::new(&[0_u64; 2], 1, &[0, 2], 1).is_err());
        assert!(Layout::new(&[0_u64; 2], 1, &[0, 1], 2).is_err());
        assert!(Layout::new(&[0.; 3], 1, &[0, 1], 2).is_err());
        let layout = Layout::new(&[0_u64; 2], 1, &[0, 1], 1).unwrap();
        assert!(layout.view(&[0_u64]).is_err());
        let db = layout.view(&[0_u64; 2]).unwrap();
        assert!(db.shortlist::<u64>(&[0], &[0], 1).is_err());
        assert!(Table::build(&db, vec![1, 1], false).is_err());
    }

    #[test]
    fn exact_indexes_agree_on_hamming_with_duplicates() {
        let samples: Vec<u64> = (0_u64..3000).map(|n| n.wrapping_mul(71) % 1297).collect();
        let ids: Vec<i64> = (0..3000).map(|i| i / 100).collect();
        let layout = Layout::new(&samples, 1, &ids, 1).unwrap();
        let db = layout.view(&samples).unwrap();
        for method in ["kd", "bk", "vp", "mvp", "lc", "laesa"] {
            let ix = Method::build(&db, method, (0..16).collect()).unwrap();
            for q in [[0], [31], [u64::MAX], [1023]] {
                assert_eq!(ix.search(&db, &q, 5).0, db.scan(&q, 5, None).0, "{method}");
            }
        }
    }
}

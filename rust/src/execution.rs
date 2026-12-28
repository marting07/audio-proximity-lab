use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

pub const HAS_NEON: bool = cfg!(all(target_arch = "aarch64", target_feature = "neon"));

#[derive(Default)]
pub struct Execution {
    pub neon: bool,
    pool: Option<ThreadPool>,
}

impl Execution {
    pub fn new(kernel: &str, threads: usize) -> Result<Self, &'static str> {
        let neon = match kernel {
            "auto" => HAS_NEON,
            "neon" if HAS_NEON => true,
            "portable" => false,
            _ => return Err("Unsupported SIMD kernel"),
        };
        let pool = match threads {
            1 => None,
            2..=64 => Some(
                ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|_| "Cannot create Rust worker threads")?,
            ),
            _ => return Err("Expected 1 to 64 threads"),
        };
        Ok(Self { neon, pool })
    }

    pub fn threads(&self) -> usize {
        self.pool
            .as_ref()
            .map_or(1, ThreadPool::current_num_threads)
    }

    // Indexed collection preserves track or query order across workers. A
    // batch already running on this pool scans each query serially.
    pub fn map<R: Send>(&self, n: usize, f: impl Fn(usize) -> R + Send + Sync) -> Vec<R> {
        if let Some(pool) = &self.pool {
            if n > 1 && pool.current_thread_index().is_none() {
                let min = (n / (4 * self.threads())).max(1);
                return pool.install(|| (0..n).into_par_iter().with_min_len(min).map(f).collect());
            }
        }
        (0..n).map(f).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_nested_work_and_limits() {
        assert!(Execution::new("invalid", 2).is_err());
        assert!(Execution::new("auto", 0).is_err());
        assert!(Execution::new("auto", 65).is_err());
        let ex = Execution::new("auto", 3).unwrap();
        let rows = ex.map(77, |i| ex.map(7, |j| 7 * i + j));
        assert_eq!(
            rows.into_iter().flatten().collect::<Vec<_>>(),
            (0..539).collect::<Vec<_>>()
        );
    }
}

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use piston_io::{TensorRegion, WeightSource};

use crate::error::CacheError;

/// Unique key identifying either a full tensor or a single MoE expert slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightKey {
    pub tensor_index: usize,
    pub expert_index: Option<usize>,
}

impl WeightKey {
    pub const fn tensor(tensor_index: usize) -> Self {
        Self {
            tensor_index,
            expert_index: None,
        }
    }

    pub const fn expert(tensor_index: usize, expert_index: usize) -> Self {
        Self {
            tensor_index,
            expert_index: Some(expert_index),
        }
    }
}

/// Telemetry snapshot for [`WeightCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub budget_bytes: u64,
    pub pinned_bytes: u64,
    pub dynamic_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl CacheStats {
    pub fn used_bytes(&self) -> u64 {
        self.pinned_bytes.saturating_add(self.dynamic_bytes)
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

struct DynamicEntry {
    bytes: Arc<[u8]>,
    hits: u32,
    last_used_tick: u64,
}

struct CacheInner {
    budget_bytes: u64,
    pinned_bytes: u64,
    dynamic_bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    pinned: HashMap<WeightKey, Arc<[u8]>>,
    dynamic: HashMap<WeightKey, DynamicEntry>,
}

impl CacheInner {
    fn evict_until_fits(&mut self, incoming: u64) -> bool {
        let dynamic_budget = self.budget_bytes.saturating_sub(self.pinned_bytes);
        if incoming > dynamic_budget {
            return false;
        }
        while self.dynamic_bytes.saturating_add(incoming) > dynamic_budget {
            let lfu_lru_key = self
                .dynamic
                .iter()
                .min_by_key(|(_, entry)| (entry.hits, entry.last_used_tick))
                .map(|(k, _)| *k);
            match lfu_lru_key {
                Some(key) => {
                    if let Some(removed) = self.dynamic.remove(&key) {
                        self.dynamic_bytes = self
                            .dynamic_bytes
                            .saturating_sub(removed.bytes.len() as u64);
                        self.evictions = self.evictions.saturating_add(1);
                    }
                }
                None => return false,
            }
        }
        true
    }
}

/// Thread-safe, budget-enforced RAM cache for model weights.
///
/// Critical weights can be pinned permanently in RAM; cold layers and MoE experts
/// share the remaining budget under an LRU eviction policy.
pub struct WeightCache {
    inner: Mutex<CacheInner>,
}

impl WeightCache {
    /// Creates a new cache capped at `budget_bytes`.
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(CacheInner {
                budget_bytes,
                pinned_bytes: 0,
                dynamic_bytes: 0,
                tick: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
                pinned: HashMap::new(),
                dynamic: HashMap::new(),
            }),
        }
    }

    /// Loads `region` from `source` and pins it permanently in RAM (never evicted).
    pub fn pin(
        &self,
        key: WeightKey,
        region: TensorRegion,
        source: &dyn WeightSource,
    ) -> Result<Arc<[u8]>, CacheError> {
        {
            let guard = self.inner.lock().expect("cache mutex poisoned");
            if let Some(existing) = guard.pinned.get(&key) {
                return Ok(Arc::clone(existing));
            }
            let needed = region.len as u64;
            if guard.pinned_bytes.saturating_add(needed) > guard.budget_bytes {
                return Err(CacheError::BudgetExceeded {
                    requested: needed,
                    budget: guard.budget_bytes.saturating_sub(guard.pinned_bytes),
                });
            }
        }

        let loaded: Arc<[u8]> = Arc::from(source.read_region(region)?);

        let mut guard = self.inner.lock().expect("cache mutex poisoned");
        if let Some(existing) = guard.pinned.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let needed = loaded.len() as u64;
        if guard.pinned_bytes.saturating_add(needed) > guard.budget_bytes {
            return Err(CacheError::BudgetExceeded {
                requested: needed,
                budget: guard.budget_bytes.saturating_sub(guard.pinned_bytes),
            });
        }
        guard.pinned_bytes = guard.pinned_bytes.saturating_add(needed);
        // Evict dynamic entries if pinned weights shrank the dynamic headroom.
        let _ = guard.evict_until_fits(0);
        guard.pinned.insert(key, Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Returns cached bytes for `key`, or loads `region` from `source` and caches it if within budget.
    pub fn get_or_load(
        &self,
        key: WeightKey,
        region: TensorRegion,
        source: &dyn WeightSource,
    ) -> Result<Arc<[u8]>, CacheError> {
        {
            let mut guard = self.inner.lock().expect("cache mutex poisoned");
            if let Some(pinned) = guard.pinned.get(&key) {
                let cloned = Arc::clone(pinned);
                guard.hits = guard.hits.saturating_add(1);
                return Ok(cloned);
            }
            guard.tick = guard.tick.saturating_add(1);
            let tick = guard.tick;
            // Periodic frequency decay every 4096 accesses so hot-expert set adapts over time.
            if tick.is_multiple_of(4096) {
                for e in guard.dynamic.values_mut() {
                    e.hits /= 2;
                }
            }
            if let Some(entry) = guard.dynamic.get_mut(&key) {
                entry.last_used_tick = tick;
                entry.hits = entry.hits.saturating_add(1);
                let cloned = Arc::clone(&entry.bytes);
                guard.hits = guard.hits.saturating_add(1);
                return Ok(cloned);
            }
            guard.misses = guard.misses.saturating_add(1);
        }

        // Perform I/O outside the cache lock.
        let loaded: Arc<[u8]> = Arc::from(source.read_region(region)?);

        let mut guard = self.inner.lock().expect("cache mutex poisoned");
        if let Some(existing) = guard.dynamic.get(&key) {
            return Ok(Arc::clone(&existing.bytes));
        }

        let incoming = loaded.len() as u64;
        if guard.evict_until_fits(incoming) {
            guard.tick = guard.tick.saturating_add(1);
            let tick = guard.tick;
            guard.dynamic_bytes = guard.dynamic_bytes.saturating_add(incoming);
            guard.dynamic.insert(
                key,
                DynamicEntry {
                    bytes: Arc::clone(&loaded),
                    hits: 0,
                    last_used_tick: tick,
                },
            );
        }

        Ok(loaded)
    }

    /// Returns a snapshot of current cache memory usage and hit/miss counters.
    pub fn stats(&self) -> CacheStats {
        let guard = self.inner.lock().expect("cache mutex poisoned");
        CacheStats {
            budget_bytes: guard.budget_bytes,
            pinned_bytes: guard.pinned_bytes,
            dynamic_bytes: guard.dynamic_bytes,
            hits: guard.hits,
            misses: guard.misses,
            evictions: guard.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use piston_io::IoError;

    use super::*;

    struct MemSource {
        data: Vec<u8>,
        reads: AtomicU64,
    }

    impl MemSource {
        fn new(size: usize) -> Self {
            Self {
                data: (0..size).map(|i| (i % 251) as u8).collect(),
                reads: AtomicU64::new(0),
            }
        }
    }

    impl WeightSource for MemSource {
        fn read_region_into(&self, region: TensorRegion, dst: &mut [u8]) -> Result<(), IoError> {
            let start = region.file_offset as usize;
            let end = start + region.len;
            dst.copy_from_slice(&self.data[start..end]);
            self.reads.fetch_add(region.len as u64, Ordering::Relaxed);
            Ok(())
        }

        fn bytes_read(&self) -> u64 {
            self.reads.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn lru_evicts_oldest_dynamic_entries_without_exceeding_budget() {
        let source = MemSource::new(4096);
        let cache = WeightCache::new(256);

        let r0 = TensorRegion {
            file_offset: 0,
            len: 100,
        };
        let r1 = TensorRegion {
            file_offset: 100,
            len: 100,
        };
        let r2 = TensorRegion {
            file_offset: 200,
            len: 100,
        };

        cache
            .get_or_load(WeightKey::expert(0, 0), r0, &source)
            .unwrap();
        cache
            .get_or_load(WeightKey::expert(0, 1), r1, &source)
            .unwrap();
        // Touch expert 0 so expert 1 becomes LRU.
        cache
            .get_or_load(WeightKey::expert(0, 0), r0, &source)
            .unwrap();
        // Loading expert 2 must evict expert 1, keeping dynamic_bytes == 200 <= 256.
        cache
            .get_or_load(WeightKey::expert(0, 2), r2, &source)
            .unwrap();

        let stats = cache.stats();
        assert!(stats.used_bytes() <= 256);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 3);
    }

    #[test]
    fn pinned_weights_are_never_evicted_and_enforce_budget() {
        let source = MemSource::new(1024);
        let cache = WeightCache::new(200);

        let r_pin = TensorRegion {
            file_offset: 0,
            len: 120,
        };
        let r_dyn1 = TensorRegion {
            file_offset: 120,
            len: 60,
        };
        let r_dyn2 = TensorRegion {
            file_offset: 180,
            len: 60,
        };

        cache.pin(WeightKey::tensor(0), r_pin, &source).unwrap();
        cache
            .get_or_load(WeightKey::expert(1, 0), r_dyn1, &source)
            .unwrap();
        cache
            .get_or_load(WeightKey::expert(1, 1), r_dyn2, &source)
            .unwrap();

        let stats = cache.stats();
        assert_eq!(stats.pinned_bytes, 120);
        assert!(stats.used_bytes() <= 200);
        assert_eq!(stats.evictions, 1);

        // Pinning beyond remaining budget must fail cleanly.
        let r_too_big = TensorRegion {
            file_offset: 300,
            len: 100,
        };
        assert!(matches!(
            cache.pin(WeightKey::tensor(2), r_too_big, &source),
            Err(CacheError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn multithreaded_access_stays_consistent() {
        let source = Arc::new(MemSource::new(4096));
        let cache = Arc::new(WeightCache::new(512));

        std::thread::scope(|s| {
            for t in 0..4 {
                let src = Arc::clone(&source);
                let c = Arc::clone(&cache);
                s.spawn(move || {
                    for i in 0..16 {
                        let idx = (i + t) % 4;
                        let reg = TensorRegion {
                            file_offset: (idx * 100) as u64,
                            len: 100,
                        };
                        let data = c
                            .get_or_load(WeightKey::expert(0, idx), reg, src.as_ref())
                            .unwrap();
                        assert_eq!(data.len(), 100);
                    }
                });
            }
        });

        let stats = cache.stats();
        assert!(stats.used_bytes() <= 512);
        assert!(stats.hit_rate() > 0.5);
    }

    #[test]
    fn hot_experts_are_retained_over_cold_ones() {
        let source = MemSource::new(1024);
        // Budget fits 2 experts of 100 bytes each.
        let cache = WeightCache::new(200);
        let reg = |i: usize| TensorRegion {
            file_offset: (i * 100) as u64,
            len: 100,
        };

        // Load expert 0 and hit it 3 times (hot expert).
        cache
            .get_or_load(WeightKey::expert(0, 0), reg(0), &source)
            .unwrap();
        for _ in 0..3 {
            cache
                .get_or_load(WeightKey::expert(0, 0), reg(0), &source)
                .unwrap();
        }
        // Load cold expert 1 (0 extra hits, newer tick than expert 0's initial insert).
        cache
            .get_or_load(WeightKey::expert(0, 1), reg(1), &source)
            .unwrap();
        // Load expert 2 -> must evict cold expert 1, keeping hot expert 0.
        cache
            .get_or_load(WeightKey::expert(0, 2), reg(2), &source)
            .unwrap();

        let reads_before = source.reads.load(Ordering::Relaxed);
        cache
            .get_or_load(WeightKey::expert(0, 0), reg(0), &source)
            .unwrap();
        assert_eq!(source.reads.load(Ordering::Relaxed), reads_before);
    }
}

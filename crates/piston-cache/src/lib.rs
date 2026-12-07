//! Budget-enforced RAM cache for pinned weights and LRU-evicted MoE experts / cold layers.

pub mod cache;
pub mod error;

pub use cache::{CacheStats, WeightCache, WeightKey};
pub use error::CacheError;

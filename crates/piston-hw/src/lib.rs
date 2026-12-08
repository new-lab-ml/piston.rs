//! Hardware detection, safe memory budgeting, and RAM/Disk placement planning.

mod detect;
mod estimate;
mod format;
mod planner;

pub use detect::{HardwareProfile, SimdCaps};
pub use estimate::{
    Bottleneck, MeasuredBandwidth, ThroughputEstimate, estimate_throughput,
    measure_disk_bandwidth_bytes_per_sec, measure_ram_bandwidth_bytes_per_sec,
};
pub use format::format_bytes;
pub use planner::{
    KvQuantMode, PlacementMode, PlacementPlan, estimate_kv_cache_bytes,
    estimate_kv_cache_bytes_with_mode, plan_placement,
};

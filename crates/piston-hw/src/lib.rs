//! Hardware detection, safe memory budgeting, and RAM/Disk placement planning.

mod detect;
mod format;
mod planner;

pub use detect::{HardwareProfile, SimdCaps};
pub use format::format_bytes;
pub use planner::{PlacementMode, PlacementPlan, estimate_kv_cache_bytes, plan_placement};

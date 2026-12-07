use sysinfo::System;

pub(crate) const MIB: u64 = 1024 * 1024;
pub(crate) const GIB: u64 = 1024 * 1024 * 1024;

/// Detected CPU SIMD capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimdCaps {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
    pub neon: bool,
}

impl SimdCaps {
    /// Probes the current CPU at runtime.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                ..Self::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::default()
        }
    }

    /// Returns a human-readable list of active SIMD instruction sets.
    pub fn active_labels(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.avx512vnni {
            out.push("AVX-512 VNNI");
        }
        if self.avx512f {
            out.push("AVX-512F");
        }
        if self.avx512bw {
            out.push("AVX-512BW");
        }
        if self.avx512vl {
            out.push("AVX-512VL");
        }
        if self.avx2 {
            out.push("AVX2");
        }
        if self.fma {
            out.push("FMA");
        }
        if self.f16c {
            out.push("F16C");
        }
        if self.neon {
            out.push("NEON");
        }
        out
    }
}

/// Snapshot of host hardware and memory resources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub arch: &'static str,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub simd: SimdCaps,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub total_swap_bytes: u64,
}

impl HardwareProfile {
    /// Probes the host machine using `sysinfo` and runtime CPUID.
    pub fn detect() -> Self {
        let mut sys = System::new_all();
        sys.refresh_memory();
        sys.refresh_cpu_all();

        let logical_threads = sys.cpus().len().max(1);
        let physical_cores = sys.physical_core_count().unwrap_or(logical_threads).max(1);
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_string());

        Self {
            arch: std::env::consts::ARCH,
            cpu_brand,
            physical_cores,
            logical_threads,
            simd: SimdCaps::detect(),
            total_ram_bytes: sys.total_memory(),
            available_ram_bytes: sys.available_memory(),
            total_swap_bytes: sys.total_swap(),
        }
    }

    /// Computes a safe RAM budget for inference so the OS remains responsive.
    ///
    /// Reserves at least 1.5 GiB (or 15% of total RAM) overall, and keeps at least
    /// 512 MiB of currently available RAM untouched for foreground apps.
    pub fn safe_ram_budget_bytes(&self) -> u64 {
        let os_reserve = ((self.total_ram_bytes / 100).saturating_mul(15)).max(1536 * MIB);
        let from_total = self.total_ram_bytes.saturating_sub(os_reserve);
        let avail_headroom = (self.available_ram_bytes / 10).max(512 * MIB);
        let from_avail = self.available_ram_bytes.saturating_sub(avail_headroom);
        from_total.min(from_avail)
    }

    /// Recommended worker thread count for memory-bandwidth-bound CPU inference.
    ///
    /// Decode is limited by how many outstanding RAM requests the cores can keep
    /// in flight, so on SMT CPUs a few sibling threads beyond the physical core
    /// count improve bandwidth utilization. We use the midpoint between physical
    /// and logical threads as a safe default (e.g. 6 physical / 12 logical -> 9).
    pub fn recommended_threads(&self) -> usize {
        let physical = self.physical_cores.max(1);
        if self.logical_threads > physical {
            physical + (self.logical_threads - physical).div_ceil(2)
        } else {
            physical
        }
    }
}

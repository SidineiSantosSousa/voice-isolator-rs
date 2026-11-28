//! Switches for the optimisations of the backends, so that one binary
//! can run a control and a candidate back to back
//! (`rust/optimisation/PLAN.md` has what each was measured to be worth).
//!
//! `VOICE_ISOLATOR_LEVERS` is a comma-separated list of names, each with a
//! `+` (on) or `-` (off) in front, applied over the defaults below; `-all`
//! turns every lever off first. A lever that was accepted is on by default.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub struct Levers {
    /// Device copies through a kernel of ours instead of `hipMemcpy`.
    pub copy_kernel: bool,
    /// Small matrix products (a block's linear layers) through a kernel of
    /// ours instead of hipBLAS, whose small products have a fixed cost.
    pub small_linear: bool,
    /// Linear layers that do not widen keep their weight as [inp, out], the
    /// form hipBLAS runs faster for small products.
    pub weight_layout: bool,
    /// The Mamba scan with a thread per state when there are few (row,
    /// channel) pairs, instead of one thread walking all the states.
    pub scan_states: bool,
    /// `scan_states` also for the time scan of a stream (more pairs).
    pub scan_states_time: bool,
    /// The packed band layers through a kernel of ours that reads each
    /// band's weights once, instead of a batched hipBLAS product.
    pub banded_kernel: bool,
    /// The packed band layers one band at a time when a band has many rows
    /// (a whole chunk offline): the batched product is slow there.
    pub encoder_singles: bool,
    /// The values product of a large attention one (row, head) at a time.
    pub values_singles: bool,
    /// The compiled kernels are kept on disk and reused by the next run
    /// (same source, compiler and GPU) instead of compiled at every start.
    pub kernel_cache: bool,
    /// The processor is prepared while the model file is found and
    /// verified, instead of one after the other.
    pub overlap_startup: bool,
    /// The small products of a stream's block through a kernel of ours that
    /// splits the sum over the inputs between threads (`linear_split`).
    pub split_linear: bool,
    /// CPU: a product of few rows against a wide weight is split over the
    /// weight's columns, so no task packs the whole weight again.
    pub cpu_split_columns: bool,
    /// CPU: one worker thread per physical core instead of per hardware thread.
    pub cpu_physical_threads: bool,
    /// CPU: the Mamba scan computes the decays of a channel's states
    /// together, with an exponential the compiler can vectorise.
    pub cpu_fast_exp: bool,
    /// CPU: the Mamba scan is cut by runs of channels as well as by rows.
    pub cpu_scan_channels: bool,
    /// CPU: simple element-wise loops hand out pieces of tens of thousands
    /// of values instead of one row each.
    pub cpu_coarse_tasks: bool,
    /// CPU: matrix products through the `gemm` crate instead of
    /// `matrixmultiply` cut into tasks here.
    pub cpu_gemm_crate: bool,
}

const NAMES: [&str; 17] = [
    "copy_kernel",
    "small_linear",
    "weight_layout",
    "scan_states",
    "scan_states_time",
    "banded_kernel",
    "encoder_singles",
    "values_singles",
    "kernel_cache",
    "overlap_startup",
    "split_linear",
    "cpu_split_columns",
    "cpu_physical_threads",
    "cpu_fast_exp",
    "cpu_scan_channels",
    "cpu_coarse_tasks",
    "cpu_gemm_crate",
];

impl Levers {
    const DEFAULT: Levers = Levers {
        copy_kernel: false,
        small_linear: false,
        weight_layout: false,
        scan_states: true,
        scan_states_time: false,
        banded_kernel: false,
        encoder_singles: false,
        values_singles: false,
        kernel_cache: true,
        overlap_startup: true,
        split_linear: false,
        cpu_split_columns: true,
        cpu_physical_threads: false,
        cpu_fast_exp: true,
        cpu_scan_channels: true,
        cpu_coarse_tasks: true,
        cpu_gemm_crate: true,
    };

    fn set(&mut self, name: &str, on: bool) -> bool {
        match name {
            "copy_kernel" => self.copy_kernel = on,
            "small_linear" => self.small_linear = on,
            "weight_layout" => self.weight_layout = on,
            "scan_states" => self.scan_states = on,
            "scan_states_time" => self.scan_states_time = on,
            "banded_kernel" => self.banded_kernel = on,
            "encoder_singles" => self.encoder_singles = on,
            "values_singles" => self.values_singles = on,
            "kernel_cache" => self.kernel_cache = on,
            "overlap_startup" => self.overlap_startup = on,
            "split_linear" => self.split_linear = on,
            "cpu_split_columns" => self.cpu_split_columns = on,
            "cpu_physical_threads" => self.cpu_physical_threads = on,
            "cpu_fast_exp" => self.cpu_fast_exp = on,
            "cpu_scan_channels" => self.cpu_scan_channels = on,
            "cpu_coarse_tasks" => self.cpu_coarse_tasks = on,
            "cpu_gemm_crate" => self.cpu_gemm_crate = on,
            "all" => NAMES.iter().for_each(|n| {
                self.set(n, on);
            }),
            _ => return false,
        }
        true
    }

    fn parse(spec: &str) -> Levers {
        let mut levers = Levers::DEFAULT;
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (on, name) = match item.split_at(1) {
                ("+", n) => (true, n),
                ("-", n) => (false, n),
                _ => (true, item),
            };
            if !levers.set(name, on) {
                eprintln!(
                    "VOICE_ISOLATOR_LEVERS: unknown lever {name:?} (known: {})",
                    NAMES.join(", ")
                );
            }
        }
        levers
    }

    /// The levers in force, as the list that would reproduce them.
    pub fn describe(&self) -> String {
        let flags = [
            self.copy_kernel,
            self.small_linear,
            self.weight_layout,
            self.scan_states,
            self.scan_states_time,
            self.banded_kernel,
            self.encoder_singles,
            self.values_singles,
            self.kernel_cache,
            self.overlap_startup,
            self.split_linear,
            self.cpu_split_columns,
            self.cpu_physical_threads,
            self.cpu_fast_exp,
            self.cpu_scan_channels,
            self.cpu_coarse_tasks,
            self.cpu_gemm_crate,
        ];
        NAMES
            .iter()
            .zip(flags)
            .map(|(n, on)| format!("{}{n}", if on { '+' } else { '-' }))
            .collect::<Vec<_>>()
            .join(",")
    }
}

pub fn get() -> &'static Levers {
    static LEVERS: OnceLock<Levers> = OnceLock::new();
    LEVERS
        .get_or_init(|| Levers::parse(&std::env::var("VOICE_ISOLATOR_LEVERS").unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levers_are_switched_by_name() {
        let l = Levers::parse("+small_linear, -copy_kernel");
        assert!(l.small_linear && !l.copy_kernel);
        let all = Levers::parse("+all,-weight_layout");
        assert!(all.copy_kernel && all.small_linear && !all.weight_layout);
        assert_eq!(all.describe(), "+copy_kernel,+small_linear,-weight_layout,+scan_states,+scan_states_time,+banded_kernel,+encoder_singles,+values_singles,+kernel_cache,+overlap_startup,+split_linear,+cpu_split_columns,+cpu_physical_threads,+cpu_fast_exp,+cpu_scan_channels,+cpu_coarse_tasks,+cpu_gemm_crate");
        assert!(!Levers::parse("-all").small_linear);
    }
}

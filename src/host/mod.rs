//! Host sensing: CPU and memory of the machine running the server.
//!
//! GPU numbers come from [`crate::gpu`]; this module covers what no GPU vendor
//! tool reports, so the UI can show the whole machine.

pub mod cpu;
pub mod mem;

/// One reading of CPU and memory, as pushed to the UI.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct HostMetrics {
    /// CPU model name, e.g. `AMD Ryzen 9 5950X`.
    pub cpu_model: String,
    /// Aggregate CPU utilization, 0-100.
    pub cpu_percent: f32,
    /// Per-core utilization, 0-100.
    pub cpu_cores: Vec<f32>,
    /// CPU package temperature in degrees Celsius, when hwmon exposes it.
    pub cpu_temp_c: Option<f32>,
    /// Total system memory in kibibytes.
    pub mem_total_kib: u64,
    /// Used system memory in kibibytes.
    pub mem_used_kib: u64,
}

/// Samples the host once per call, keeping the CPU baseline between readings.
pub struct HostPoller {
    cpu: cpu::Cpu,
}

impl HostPoller {
    /// Read the CPU model and take a baseline utilization sample.
    pub fn new() -> Self {
        Self {
            cpu: cpu::Cpu::new(),
        }
    }

    /// Read CPU utilization, temperature and memory since the previous call.
    pub fn sample(&mut self) -> HostMetrics {
        let (cpu_percent, cpu_cores) = self.cpu.sample();
        let memory = mem::read();
        HostMetrics {
            cpu_model: self.cpu.model().to_string(),
            cpu_percent,
            cpu_cores,
            cpu_temp_c: cpu::read_cpu_temp(),
            mem_total_kib: memory.total_kib,
            mem_used_kib: memory.used_kib,
        }
    }
}

impl Default for HostPoller {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_reports_model_cores_and_memory() {
        let mut poller = HostPoller::new();
        let first = poller.sample();
        assert!(!first.cpu_model.is_empty());
        // Every machine running these tests has at least one core.
        assert!(!first.cpu_cores.is_empty());
        assert!(first.mem_total_kib > 0);

        let second = poller.sample();
        assert!(second.cpu_percent >= 0.0 && second.cpu_percent <= 100.0);
        assert_eq!(second.cpu_cores.len(), first.cpu_cores.len());
    }
}

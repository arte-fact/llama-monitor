//! System memory usage parsed from `/proc/meminfo`.

/// Total and used system memory in kibibytes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Memory {
    /// Total physical memory in kibibytes.
    pub total_kib: u64,
    /// Memory in use (`MemTotal - MemAvailable`) in kibibytes.
    pub used_kib: u64,
}

/// Parse `/proc/meminfo` into total and used memory.
///
/// Used memory is `MemTotal - MemAvailable`, matching what tools like `free`
/// report as "used" (i.e. excluding reclaimable cache).
pub fn parse_meminfo(meminfo: &str) -> Memory {
    let mut total = 0u64;
    let mut available = 0u64;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = first_number(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = first_number(rest);
        }
    }
    Memory {
        total_kib: total,
        used_kib: total.saturating_sub(available),
    }
}

fn first_number(s: &str) -> u64 {
    s.split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

/// Read system memory from `/proc/meminfo`; zeros when it cannot be read.
pub fn read() -> Memory {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = concat!(
        "MemTotal:       32768000 kB\n",
        "MemFree:         1048576 kB\n",
        "MemAvailable:   16384000 kB\n",
        "Buffers:          123456 kB\n",
        "Cached:          4567890 kB\n",
    );

    #[test]
    fn parses_total_and_used() {
        let mem = parse_meminfo(SAMPLE);
        assert_eq!(mem.total_kib, 32_768_000);
        // 32_768_000 - 16_384_000
        assert_eq!(mem.used_kib, 16_384_000);
    }

    #[test]
    fn missing_available_reports_all_used() {
        let mem = parse_meminfo("MemTotal:       1000 kB\n");
        assert_eq!(mem.total_kib, 1000);
        assert_eq!(mem.used_kib, 1000);
    }

    #[test]
    fn empty_input_is_zero() {
        let mem = parse_meminfo("");
        assert_eq!(mem.total_kib, 0);
        assert_eq!(mem.used_kib, 0);
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

pub mod async_transfer;
pub mod cache;
#[cfg(all(test, feature = "frontend"))]
#[path = "../tests/support/templates.rs"]
mod template_fixtures;
mod cuda;
mod queued_copy;
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub mod engram;
pub mod error;
pub mod execution;
#[cfg(feature = "grammar")]
pub mod grammar;
pub mod model;
pub mod nvml;
pub mod offload;
mod os;
#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
#[cfg_attr(all(kani, not(feature = "server")), allow(dead_code))]
pub mod output;
#[cfg(feature = "runtime-core")]
pub mod core;
mod replay;
#[cfg(feature = "runtime-core")]
pub mod runtime_core;
pub mod scheduler;
#[cfg(feature = "server")]
pub mod server;
pub mod startup;

#[cfg(feature = "frontend")]
pub mod frontend;

pub use cuda::current_context;
pub use flare_eos::{
    FileReadAt, allocate_aligned, direct_reopen, free_aligned, raise_open_file_limit,
    release_page_cache, release_page_cache_range, total_host_memory,
};
pub use replay::{BufferSpan, Completion, GraphBundle, ReplayWorker, Shutdown};

pub use error::{AdmissionError, CudaError, Error, ExecutionError, Failure, FrontendError};
pub type Result<T> = std::result::Result<T, Error>;

/// Environment switch that serializes multi-rank CUDA graph instantiation and bounds
/// profiler flush at drained exit when running under CUPTI node-level tracing.
const PROFILER_SAFE_ENV: &str = "HYPERFLARE_PROFILER_SAFE";

fn parse_profiler_safe_flush_bound(raw: Option<&str>) -> Option<std::time::Duration> {
    let seconds = raw?.trim().parse::<u64>().ok()?;
    match seconds {
        0 => None,
        1 => Some(std::time::Duration::from_secs(300)),
        seconds => Some(std::time::Duration::from_secs(seconds)),
    }
}

/// Returns the profiler-safe flush bound when `HYPERFLARE_PROFILER_SAFE` is enabled, or `None`
/// when off.
///
/// One switch carries both the on/off state and the exit flush bound: `1` selects 300 seconds,
/// any integer `>= 2` selects that many seconds, and unset, empty, `0`, or a non-integer keeps
/// the switch off. The environment variable is read once per process.
pub fn profiler_safe_flush_bound() -> Option<std::time::Duration> {
    static BOUND: std::sync::LazyLock<Option<std::time::Duration>> =
        std::sync::LazyLock::new(|| {
            let value = std::env::var(PROFILER_SAFE_ENV).ok();
            parse_profiler_safe_flush_bound(value.as_deref())
        });
    *BOUND
}

#[cfg(test)]
mod profiler_safe_tests {
    use super::parse_profiler_safe_flush_bound;
    use std::time::Duration;

    #[test]
    fn parses_profiler_safe_flush_bound() {
        assert_eq!(parse_profiler_safe_flush_bound(None), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("")), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("   ")), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("0")), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("-1")), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("true")), None);
        assert_eq!(parse_profiler_safe_flush_bound(Some("1")), Some(Duration::from_secs(300)));
        assert_eq!(parse_profiler_safe_flush_bound(Some(" 1 ")), Some(Duration::from_secs(300)));
        assert_eq!(parse_profiler_safe_flush_bound(Some("2")), Some(Duration::from_secs(2)));
        assert_eq!(parse_profiler_safe_flush_bound(Some(" 45 ")), Some(Duration::from_secs(45)));
    }
}

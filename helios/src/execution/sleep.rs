/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic GPU virtual memory sleep and wake control contracts.

use crate::{AdmissionError, Error, Result};

/// Physical backing retention policy while the server is sleeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum SleepLevel {
    /// Copy fixed device weight slabs to host RAM and release GPU physical handles.
    Level1 = 1,
    /// Release GPU physical handles without host-RAM weight copies and reload from local core files on wake.
    Level2 = 2,
}

impl SleepLevel {
    pub fn from_u8(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Level1),
            2 => Ok(Self::Level2),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported sleep level {value}; expected 1 or 2"),
            )),
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Physical GPU memory transition metrics reported after entering sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepOutcome {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
}

/// Physical GPU memory transition metrics reported after waking from sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct WakeOutcome {
    pub restored_bytes: u64,
}

/// Current hibernation state of a serving runtime's VMM physical allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepStatus {
    pub is_sleeping: bool,
    pub level: Option<u8>,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
}

/// Result of resetting unpinned GPU prefix-cache checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheResetReport {
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
    pub evicted_snapshots: usize,
    pub remaining_checkpoints: usize,
}

/// Controls zero-recapture VMM physical memory release and re-backing across fixed virtual addresses.
pub trait SleepController: Send + Sync {
    /// Validate that every rank can enter `level` without mutating any allocation or worker state.
    fn validate(&self, level: SleepLevel) -> Result<()>;

    /// Return the current sleep state.
    fn status(&self) -> SleepStatus;

    /// Pause background workers, synchronize contexts, and release unpinned VMM physical backing.
    /// Callers must drain all active requests, executor streams, and GPU prefix cache references first.
    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome>;

    /// Recreate VMM physical backing, restore multi-VA aliases, P2P access, and weights, and restart workers.
    fn wake(&self) -> Result<WakeOutcome>;
}

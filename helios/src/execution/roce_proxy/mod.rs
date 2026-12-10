/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native Rust RDMA proxy for multi-host RoCE collectives (`PROXY_ABI = 14`).

pub mod abi;
#[cfg(feature = "roce")]
pub mod engine;
#[cfg(feature = "roce")]
pub mod verbs;

#[cfg(all(test, feature = "roce"))]
mod tests;

pub use abi::{
    ROCE_ABI_VERSION, ROCE_BLOB_BYTES, ROCE_DEFAULT_LANES, RoceBlob, RoceLayout, roce_layout,
};
#[cfg(feature = "roce")]
pub use engine::RoceProxy;
#[cfg(feature = "roce")]
pub use verbs::{LiveVerbs, VerbsBackend, ensure_libibverbs};

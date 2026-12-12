/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

fn main() {
    if let Err(err) = flare_helios::server::trace_sim::run_cli() {
        eprintln!("dp_ep_trace_sim error: {err}");
        std::process::exit(1);
    }
}

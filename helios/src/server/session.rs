/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{Bootstrap, Server, ServerConfig, StartFailure};
use crate::{
    Result, Shutdown,
    execution::{ExecutionManifest, RankPeers},
    runtime_core::NativeModel,
};
use std::sync::Mutex;

/// A loaded, exclusively owned core and its validated serving configuration.
/// Multi-host ranks continue to use the explicit rank coordination APIs.
pub struct LoadedSession {
    manifest: ExecutionManifest,
    peers: Option<RankPeers>,
    bootstrap: Bootstrap,
    // CUDA contexts outlive all retained manifest/peer bindings, including
    // registered host storage when a loaded session is dropped before start.
    owner: NativeModel,
}

fn expected_signed_parallelism(
    signed_server_config: &serde_json::Value,
) -> Result<crate::model::ParallelismContract> {
    let object = signed_server_config.as_object().ok_or_else(|| {
        crate::Error::from(crate::ExecutionError::Manifest(crate::Failure::new(
            "loaded core server configuration must be a JSON object",
        )))
    })?;
    super::config::parse_parallelism(object.get("parallelism"))
}

fn verify_signed_parallelism(
    expected: crate::model::ParallelismContract,
    requested: crate::model::ParallelismContract,
) -> Result<()> {
    if requested != expected {
        return Err(crate::Error::from(crate::ExecutionError::Manifest(
            crate::Failure::new(format!(
                "session config parallelism {requested:?} does not match signed core contract {expected:?}"
            )),
        )));
    }
    Ok(())
}

impl LoadedSession {
    pub fn new(mut owner: NativeModel, config: serde_json::Value) -> Result<Self> {
        if owner.cluster().is_some() {
            return Err("an owned local session requires every model rank in this process".into());
        }
        let expected_parallelism = expected_signed_parallelism(owner.server_config())?;
        let requested_object = config.as_object().ok_or_else(|| {
            crate::Error::from(crate::ExecutionError::Manifest(crate::Failure::new(
                "session configuration must be a JSON object",
            )))
        })?;
        verify_signed_parallelism(
            expected_parallelism,
            super::config::parse_parallelism(requested_object.get("parallelism"))?,
        )?;
        let mut manifests = owner.manifests()?.into_iter();
        let manifest = manifests.next().ok_or("loaded core has no rank")?;
        let remaining: Vec<_> = manifests.collect();
        let peers = (!remaining.is_empty()).then_some(RankPeers::Threads(remaining));
        let preloaded = owner.take_preloaded_frontend();
        let mut bootstrap =
            Bootstrap::load_with_preloaded(&config.to_string(), &manifest, preloaded)?;
        verify_signed_parallelism(expected_parallelism, bootstrap.model.parallelism)?;
        bootstrap.server.log_to_stderr = false;
        Ok(Self {
            manifest,
            peers,
            bootstrap,
            owner,
        })
    }

    pub fn model_config(&self) -> &crate::model::ModelConfig {
        &self.bootstrap.model
    }

    pub fn server_config_mut(&mut self) -> &mut ServerConfig {
        &mut self.bootstrap.server
    }

    pub fn start(self) -> std::result::Result<ServingSession, StartFailure> {
        let Self {
            owner,
            manifest,
            peers,
            bootstrap,
        } = self;
        // Assume an unconfirmed drain before entering code that may launch GPU work.
        // Unwinding also retains the owner rather than freeing referenced storage.
        let mut owner = DrainGuard::new(owner);
        // SAFETY: The session owns the loaded model and grants its worker exclusive
        // execution. The guard retains the resources when drain is unconfirmed.
        let server = unsafe {
            Server::start(
                manifest,
                bootstrap.model,
                bootstrap.frontend,
                bootstrap.images,
                bootstrap.server,
                peers,
            )
        };
        match server {
            Ok(server) => {
                if let Some(model) = owner.value.as_ref() {
                    server.attach_async_transfers(model.async_transfer_handles());
                    server.attach_sleep_controller(model.sleep_controller());
                }
                Ok(ServingSession {
                    server,
                    owner: Mutex::new(owner),
                })
            }
            Err(failure) => {
                owner.drained = failure.drained;
                Err(failure)
            }
        }
    }
}

/// Retains the core through server startup, request execution and GPU drain.
pub struct ServingSession {
    server: Server,
    owner: Mutex<DrainGuard<NativeModel>>,
}

impl ServingSession {
    pub fn server(&self) -> &Server {
        &self.server
    }

    /// Joins HTTP and model workers. Drop the session to release a drained model;
    /// an unconfirmed drain retains its resources until process exit.
    pub fn close(&self) -> Shutdown {
        let shutdown = self.server.close();
        let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        owner.drained = shutdown.drained;
        shutdown
    }
}

impl Drop for ServingSession {
    fn drop(&mut self) {
        self.close();
    }
}

/// Releasing native storage requires positive drain confirmation, including on unwind.
struct DrainGuard<T> {
    value: Option<T>,
    drained: bool,
}

impl<T> DrainGuard<T> {
    fn new(value: T) -> Self {
        Self {
            value: Some(value),
            drained: false,
        }
    }
}

impl<T> Drop for DrainGuard<T> {
    fn drop(&mut self) {
        if !self.drained {
            if let Some(value) = self.value.take() {
                std::mem::forget(value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Resource(Arc<AtomicUsize>);
    impl Drop for Resource {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn resource_owner_requires_positive_drain_confirmation() {
        for drained in [false, true] {
            let drops = Arc::new(AtomicUsize::new(0));
            let mut owner = DrainGuard::new(Resource(drops.clone()));
            owner.drained = drained;
            drop(owner);
            assert_eq!(drops.load(Ordering::SeqCst), usize::from(drained));
        }
    }

    #[test]
    fn unwinding_before_drain_retains_resources() {
        let drops = Arc::new(AtomicUsize::new(0));
        let observed = drops.clone();
        let _ = std::panic::catch_unwind(move || {
            let _owner = DrainGuard::new(Resource(observed));
            panic!("startup panicked before drain confirmation");
        });
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn loaded_session_rejects_parallelism_mismatch_against_signed_contract() {
        let signed_tp = serde_json::json!({});
        let signed_dp_ep = serde_json::json!({
            "parallelism": {
                "mode": "dp_ep",
                "world_size": 4,
                "ep_hetero_recv_tokens": 8192
            }
        });

        let mismatches = [
            (
                "tp core with forged dp_ep config",
                signed_tp.clone(),
                serde_json::json!({
                    "parallelism": {
                        "mode": "dp_ep",
                        "world_size": 4,
                        "ep_hetero_recv_tokens": 8192,
                        "ep_max_local_tokens": 4096
                    }
                }),
            ),
            (
                "dp_ep core with stripped parallelism field",
                signed_dp_ep.clone(),
                serde_json::json!({}),
            ),
            (
                "dp_ep core with null parallelism field",
                signed_dp_ep.clone(),
                serde_json::json!({ "parallelism": null }),
            ),
            (
                "dp_ep core with downgraded tp mode",
                signed_dp_ep.clone(),
                serde_json::json!({ "parallelism": { "mode": "tp" } }),
            ),
            (
                "dp_ep core with forged nonzero ep_max_local_tokens",
                signed_dp_ep.clone(),
                serde_json::json!({
                    "parallelism": {
                        "mode": "dp_ep",
                        "world_size": 4,
                        "ep_hetero_recv_tokens": 8192,
                        "ep_max_local_tokens": 4096
                    }
                }),
            ),
            (
                "dp_ep core with altered ep_hetero_recv_tokens",
                signed_dp_ep.clone(),
                serde_json::json!({
                    "parallelism": {
                        "mode": "dp_ep",
                        "world_size": 4,
                        "ep_hetero_recv_tokens": 16384
                    }
                }),
            ),
            (
                "dp_ep core with altered world_size",
                signed_dp_ep.clone(),
                serde_json::json!({
                    "parallelism": {
                        "mode": "dp_ep",
                        "world_size": 8,
                        "ep_hetero_recv_tokens": 8192
                    }
                }),
            ),
        ];

        for (label, signed, caller) in mismatches {
            let owner = NativeModel::for_session_config_test(signed);
            let err = LoadedSession::new(owner, caller)
                .err()
                .unwrap_or_else(|| panic!("{label}: expected mismatch rejection"));
            assert!(
                err.to_string().contains("does not match signed core contract"),
                "{label}: unexpected error: {err}"
            );
        }

        let matching = [
            ("tp omitted matches tp omitted", signed_tp.clone(), serde_json::json!({})),
            (
                "tp explicit matches tp omitted",
                signed_tp,
                serde_json::json!({ "parallelism": { "mode": "tp" } }),
            ),
            ("dp_ep exact matches", signed_dp_ep.clone(), signed_dp_ep.clone()),
            (
                "dp_ep explicit zero ep_max_local_tokens matches omitted zero",
                signed_dp_ep,
                serde_json::json!({
                    "parallelism": {
                        "mode": "dp_ep",
                        "world_size": 4,
                        "ep_hetero_recv_tokens": 8192,
                        "ep_max_local_tokens": 0
                    }
                }),
            ),
        ];

        for (label, signed, caller) in matching {
            let owner = NativeModel::for_session_config_test(signed);
            let err = LoadedSession::new(owner, caller)
                .err()
                .unwrap_or_else(|| panic!("{label}: empty ranks fixture must fail later"));
            assert!(
                err.to_string().contains("loaded core has no rank"),
                "{label}: matching parallelism must pass cross-check, got: {err}"
            );
        }

        let non_object_owner = NativeModel::for_session_config_test(serde_json::Value::Null);
        let err = LoadedSession::new(non_object_owner, serde_json::json!({}))
            .err()
            .expect("non-object signed server_config must fail closed");
        assert!(
            err.to_string().contains("JSON object"),
            "unexpected error for non-object signed server_config: {err}"
        );
    }
}

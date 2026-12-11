use std::path::{Path, PathBuf};
const COMMIT: &str = "0123456789012345678901234567890123456789";
pub(crate) fn signed_payload_fixture(
    parent: &std::path::Path,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    flare_helios::runtime_core::Publisher,
    String,
) {
    signed_payload_fixture_with(parent, "gb10-tp1", "sm120")
}

pub(crate) fn signed_dp_ep_payload_fixture(
    parent: &std::path::Path,
    world: u32,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    flare_helios::runtime_core::Publisher,
    String,
) {
    use flare_helios::core::{PayloadId, container, export, schema::wire};
    use flare_helios::runtime_core::{PREPARATION_MANIFEST_VERSION, Publisher, wire as rwire};
    use ring::signature::{Ed25519KeyPair, KeyPair};

    let core = parent.join("core-dp-ep");
    std::fs::create_dir_all(&core).unwrap();
    let weights = b"offline dp-ep weights".repeat(4);
    let id = PayloadId::of(&weights);
    let raw = parent.join("weights-dp-ep.bin");
    std::fs::write(&raw, &weights).unwrap();
    let graph = parent.join("graph-dp-ep.bin");
    std::fs::write(&graph, b"graph-bytes").unwrap();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
    let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    let publisher = Publisher {
        name: "Offline DP-EP".into(),
        namespace: "local-development".into(),
        public_key,
        development: true,
    };
    let deployment_id = format!("gb202-dp{world}ep{world}");
    let contract = rwire::ServingContract {
        model_id: "dp-ep-offline".into(),
        identity: "dp-ep-offline-gb202".into(),
        max_sequence_tokens: 8,
        prefill_chunk_size: 1,
        pages: 1,
        state_rows: 1,
        page_tokens: 1,
        model_contract: Some(rwire::ModelContract {
            vocabulary: 8,
            graphs: vec![rwire::GraphContract {
                graph: "decode".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let ranks = (0..world)
        .map(|rank_index| export::PublishRank {
            body: wire::RankBody {
                rank: rank_index,
                deployment_id: deployment_id.clone(),
                context: Some(Default::default()),
                execution: Some(rwire::Execution {
                    max_active: 64,
                    ..Default::default()
                }),
                allocations: vec![wire::Allocation {
                    name: "device-0".into(),
                    nbytes: weights.len() as u64,
                    alignment: 4096,
                    ..Default::default()
                }],
                initializers: vec![wire::Initializer {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: weights.len() as u64,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: 0,
                    node_count: 1,
                    ..Default::default()
                }],
                ..Default::default()
            },
            payloads: vec![export::PublishPayload {
                role: wire::PayloadRole::Weights,
                relative: format!("weights/dp{world}ep{world}/rank-{rank_index}/layer-000.safetensors"),
                tensor: Some(container::COMPANION_TENSOR.into()),
                source: container::Slice::new(
                    std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                    0,
                    weights.len() as u64,
                )
                .unwrap()
                .into(),
                id,
            }],
            resources: vec![export::PublishResource {
                kind: wire::ExecutableKind::Graph,
                path: graph.clone(),
                nbytes: 11,
            }],
        })
        .collect();
    let request = export::PublishRequest {
        core: wire::CoreBody {
            model_identity: "owner/dp-ep-offline".into(),
            hardware_identity: "gb202".into(),
            frontend: Some(rwire::FrontendSettings::default()),
            sampling_defaults: Some(rwire::DefaultSamplingParameters::default()),
            publisher: Some(wire::PublisherMetadata {
                namespace: "local-development".into(),
                official_source: "local-development".into(),
                development: true,
                ..Default::default()
            }),
            ..Default::default()
        },
        payloads: vec![],
        deployments: vec![export::PublishDeployment {
            payloads: vec![],
            body: wire::DeploymentBody {
                deployment_id,
                architecture: vec![12, 0],
                tensor_parallel: world,
                contract: Some(contract),
                preparation: Some(rwire::PreparationManifest {
                    version: PREPARATION_MANIFEST_VERSION,
                    recipe: "moe".into(),
                    parameters: vec![rwire::PreparationParameter {
                        key: "dp_ep".into(),
                        scope: rwire::PreparationParameterScope::Deployment as i32,
                        value: Some(rwire::PreparationValue {
                            value: Some(rwire::preparation_value::Value::BoolValue(true)),
                        }),
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            ranks,
        }],
        core_id: [29u8; 32],
        public_key,
        accepted: "local-development".into(),
        no_weights: false,
    };
    export::publish(&request, &key, export::Destination::Directory(&core)).unwrap();
    let profile = parent.join("publisher-dp-ep.json");
    std::fs::write(
        &profile,
        serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
    )
    .unwrap();
    (core.join("model.safetensors"), profile, publisher, "owner/dp-ep-offline".into())
}

fn signed_payload_fixture_with(
    parent: &std::path::Path,
    deployment_id: &str,
    hardware_identity: &str,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    flare_helios::runtime_core::Publisher,
    String,
) {
    signed_payload_fixture_identity(parent, deployment_id, hardware_identity, "owner/offline")
}

fn signed_payload_fixture_identity(
    parent: &Path,
    deployment_id: &str,
    hardware_identity: &str,
    model: &str,
) -> (
    PathBuf,
    PathBuf,
    flare_helios::runtime_core::Publisher,
    String,
) {
    use flare_helios::core::{PayloadId, container, export, schema::wire};
    use flare_helios::runtime_core::Publisher;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    let core = parent.join("core");
    std::fs::create_dir_all(&core).unwrap();
    let weights = b"offline orbit weights".repeat(4);
    let id = PayloadId::of(&weights);
    let raw = parent.join("weights.bin");
    std::fs::write(&raw, &weights).unwrap();
    let graph = parent.join("graph.bin");
    std::fs::write(&graph, b"graph-bytes").unwrap();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
    let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    let publisher = Publisher {
        name: "Offline Orbit".into(),
        namespace: "local-development".into(),
        public_key,
        development: true,
    };
    let contract = flare_helios::runtime_core::wire::ServingContract {
        model_id: "orbit-offline".into(),
        identity: "orbit-offline-sm120".into(),
        max_sequence_tokens: 8,
        prefill_chunk_size: 1,
        pages: 1,
        state_rows: 1,
        page_tokens: 1,
        model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
            vocabulary: 8,
            graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                graph: "decode".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let rank = wire::RankBody {
        rank: 0,
        deployment_id: deployment_id.into(),
        context: Some(Default::default()),
        allocations: vec![wire::Allocation {
            name: "device-0".into(),
            nbytes: weights.len() as u64,
            alignment: 4096,
            ..Default::default()
        }],
        initializers: vec![wire::Initializer {
            allocation: "device-0".into(),
            destination_offset: 0,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: id.as_bytes().to_vec(),
                    offset: 0,
                    nbytes: weights.len() as u64,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        }],
        graphs: vec![wire::Graph {
            name: "decode".into(),
            resource: 0,
            node_count: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let request = export::PublishRequest {
        core: wire::CoreBody {
            model_identity: model.into(),
            hardware_identity: hardware_identity.into(),
            frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
            sampling_defaults: Some(
                flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
            ),
            publisher: Some(wire::PublisherMetadata {
                namespace: "local-development".into(),
                official_source: "local-development".into(),
                development: true,
                ..Default::default()
            }),
            ..Default::default()
        },
        payloads: vec![],
        deployments: vec![export::PublishDeployment {
            payloads: vec![],
            body: wire::DeploymentBody {
                deployment_id: deployment_id.into(),
                architecture: vec![12, 0],
                tensor_parallel: 1,
                contract: Some(contract),
                ..Default::default()
            },
            ranks: vec![export::PublishRank {
                body: rank,
                payloads: vec![export::PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: "weights/layer-000.safetensors".into(),
                    tensor: Some(container::COMPANION_TENSOR.into()),
                    source: container::Slice::new(
                        std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                        0,
                        weights.len() as u64,
                    )
                    .unwrap()
                    .into(),
                    id,
                }],
                resources: vec![export::PublishResource {
                    kind: wire::ExecutableKind::Graph,
                    path: graph,
                    nbytes: 11,
                }],
            }],
        }],
        core_id: [23u8; 32],
        public_key,
        accepted: "local-development".into(),
        no_weights: false,
    };
    export::publish(&request, &key, export::Destination::Directory(&core)).unwrap();
    let profile = parent.join("publisher.json");
    std::fs::write(
        &profile,
        serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
    )
    .unwrap();
    (core, profile, publisher, COMMIT.to_owned())
}

pub(crate) fn fixture(companions: &[&str]) -> Vec<u8> {
    fn bytes(field: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![field * 8 + 2];
        let mut n = body.len();
        while n >= 128 {
            out.push((n as u8 & 127) | 128);
            n >>= 7;
        }
        out.push(n as u8);
        out.extend_from_slice(body);
        out
    }
    // ProtectedIndex -> PublisherMetadata -> ModelIndex, with unsigned discovery metadata.
    let index = [8, if companions.is_empty() { 4 } else { 5 }];
    let metadata = bytes(1, &index);
    let mut envelope = vec![8, 4];
    for (kind, body) in [(1, metadata), (2, vec![]), (3, vec![])] {
        envelope.extend(bytes(4, &[vec![8, kind], bytes(2, &body)].concat()));
    }
    let mut data = Vec::new();
    for name in companions {
        data.extend(bytes(4, &bytes(3, name.as_bytes())));
    }
    let rank = [bytes(2, &[]), bytes(5, &data)].concat();
    envelope.extend(bytes(5, &[vec![8, 4], bytes(2, &rank)].concat()));
    let header = serde_json::json!({
        "__metadata__": {"format": "flare"},
        "flare.payload": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
        "flare.metadata": {"dtype": "U8", "shape": [envelope.len()], "data_offsets": [0, envelope.len()]},
    });
    let mut result = 4088u64.to_le_bytes().to_vec();
    result.extend(serde_json::to_vec(&header).unwrap());
    result.resize(4096, b' ');
    result.extend(envelope);
    result
}

#[cfg(unix)]
#[test]
fn cli_download_with_rank_preserves_default_ref() {
    use flare_helios::core::{cache, derivation, reader};

    let temp = tempfile::tempdir().unwrap();
    let (core_dir, _profile_path, publisher, commit) = signed_payload_fixture(temp.path());
    let model_root = temp.path().join("models");
    let store = cache::Root::open(&model_root).unwrap();

    // Install a complete entry as the selected default refs/<model>.
    let full_source = flare::cache_support::select_core_source(
        reader::Metadata::open(&core_dir).unwrap(),
        std::slice::from_ref(&publisher),
        &[1],
    )
    .unwrap();
    let full_staging = store.stage_named("owner_2Foffline", "gb10-tp1-full").unwrap();
    let full_plan = store
        .plan_acquisition(full_source, &derivation::Limits::default())
        .unwrap();
    let full_entry = store.install_planned_named(full_plan, full_staging).unwrap();
    store.publish_entry(&full_entry).unwrap();

    // Install a single-rank entry and record its offline source ref for --rank 0.
    let rank0_source = flare::cache_support::select_core_source_with_rank(
        reader::Metadata::open(&core_dir).unwrap(),
        std::slice::from_ref(&publisher),
        &[1],
        Some(0),
    )
    .unwrap();
    let rank0_staging = store
        .stage_named("owner_2Foffline", "gb10-tp1-rank0-fixture")
        .unwrap();
    let rank0_plan = store
        .plan_acquisition(rank0_source, &derivation::Limits::default())
        .unwrap();
    let rank0_entry = store
        .install_planned_named(rank0_plan, rank0_staging)
        .unwrap();

    let options = crate::cli::HubOptions {
        revision: Some("gb10".into()),
        offline: true,
        tensor_parallel: vec![1],
        rank: Some(0),
        core_cache: Some(model_root.clone()),
        ..Default::default()
    };
    let expected_envelope = *flare_helios::core::PayloadId::of(
        &reader::Metadata::open(rank0_entry.directory())
            .unwrap()
            .envelope,
    )
    .as_bytes();
    super::remember_download(
        &model_root,
        "owner/offline",
        "gb10",
        &commit,
        "model.safetensors",
        &options,
        0,
        &rank0_entry,
        expected_envelope,
    )
    .unwrap();

    let startup = flare_helios::startup::StartupProgress::silent();
    let returned = super::download(
        "owner/offline@gb10",
        &options,
        0,
        &[],
        None,
        std::slice::from_ref(&publisher),
        &startup,
    )
    .unwrap();
    assert_eq!(returned.id(), rank0_entry.id());
    assert_eq!(
        store
            .resolve(full_entry.model())
            .unwrap()
            .map(|e| e.id().to_owned()),
        Some(full_entry.id().to_owned()),
        "flare-cli hub::download with --rank must not overwrite refs/<model>"
    );
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Metadata-only inspection of a core's primary file.

use super::{
    InspectionOptions, archive::Archive, format::invalid, protection::hex, protobuf::wire,
};
use crate::Result;
use prost::Message;
use serde_json::{Value, json};
use std::path::Path;

/// Read bounded core metadata without authenticating signatures, opening companion files,
/// reading payloads, or initializing CUDA. The returned object describes recorded preparation
/// limits and address layouts, not the physical memory selected when serving.
fn core_primary(path: &Path) -> Result<std::path::PathBuf> {
    if !path.is_dir() {
        return Ok(path.to_owned());
    }
    let preferred = path.join("model.safetensors");
    if preferred.is_file() {
        return Ok(preferred);
    }
    Err(invalid(
        "core directory has no model.safetensors primary",
    ))
}

pub fn unverified_metadata(
    path: &Path,
    options: InspectionOptions,
    rank: Option<usize>,
) -> Result<Value> {
    unverified_metadata_selected(path, options, rank, None)
}

/// Unverified inspection with an optional payload deployment selection by tensor-parallel size.
pub fn unverified_metadata_selected(
    path: &Path,
    options: InspectionOptions,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
) -> Result<Value> {
    unverified_metadata_for_deployment(path, options, rank, tensor_parallel, None)
}

/// Unverified inspection with optional payload deployment selection by tensor-parallel size or
/// exact `deployment_id`.
pub fn unverified_metadata_for_deployment(
    path: &Path,
    options: InspectionOptions,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<Value> {
    let primary = core_primary(path)?;
    if super::NativeResources::core_format(&primary)? == super::CoreFormat::Payload {
        return unverified_payload(&primary, options, rank, tensor_parallel, deployment_id);
    }
    if tensor_parallel.is_some() || deployment_id.is_some() {
        return Err(invalid(
            "deployment selection applies only to payload cores",
        ));
    }
    let path = &primary;
    let (file, _, payload_bytes, bytes, _) = Archive::envelope(path)?;
    let envelope = wire::ProtectedIndex::decode(bytes.as_slice())
        .map_err(|e| invalid(format!("invalid signed envelope: {e}")))?;
    super::protection::ExecutableEncoding::from_version(envelope.version)?;
    if envelope.groups.len() != 3
        || envelope
            .groups
            .iter()
            .enumerate()
            .any(|(i, g)| g.kind != i as u32 + 1)
        || envelope.ranks.is_empty()
    {
        return Err(invalid("invalid protected core envelope"));
    }
    let metadata = wire::PublisherMetadata::decode(envelope.groups[0].body.as_slice())
        .map_err(|e| invalid(format!("invalid publisher metadata: {e}")))?;
    let mut index = metadata
        .index
        .ok_or_else(|| invalid("missing model index"))?;
    if !matches!(index.version, 4 | 5) {
        return Err(invalid("unsupported model index"));
    }
    if !index.ranks.is_empty() || metadata.ranks as usize != envelope.ranks.len() {
        return Err(invalid("inconsistent core rank count"));
    }
    let mut ranks = Vec::new();
    for (position, group) in envelope.ranks.iter().enumerate() {
        if group.kind != 4 {
            return Err(invalid("invalid rank signature group"));
        }
        let rank = wire::RankProtection::decode(group.body.as_slice())
            .map_err(|e| invalid(format!("invalid rank metadata: {e}")))?;
        if rank.rank as usize != position {
            return Err(invalid("unordered core ranks"));
        }
        let bundle = rank.bundle.ok_or_else(|| invalid("missing rank bundle"))?;
        ranks.push(bundle);
    }
    if let Some(rank) = rank {
        if index.cluster.is_none() || rank >= ranks.len() {
            return Err(invalid(
                "rank is not a separately served rank of this core",
            ));
        }
        ranks = vec![ranks.remove(rank)];
    }
    index.ranks = ranks;
    let mut value = super::describe::describe_index(&index, options, rank)?;
    value["core"] = json!({
        "signatures_verified": false,
        "format_version": index.version,
        "bytes": file.metadata().map_err(|e| e.to_string())?.len(),
        "primary_payload_bytes": payload_bytes,
        "companions": null,
        "cluster": index.cluster,
        "publisher": {"name": null, "namespace": metadata.namespace,
            "development": metadata.development, "fingerprint": hex(&envelope.signer)},
        "official_source": metadata.official_source,
        "license": metadata.license,
    });
    Ok(value)
}

/// Bounded, unauthenticated metadata for a payload-format primary. Rank bodies are always decoded
/// so the default summary reports the real rank set and a requested rank is validated; detail
/// flags only gate additional arrays. No companions, payloads, signatures, or CUDA are touched.
fn unverified_payload(
    path: &std::path::Path,
    options: InspectionOptions,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<Value> {
    use prost::Message as _;
    let metadata = crate::core::reader::Metadata::open(path)?;
    let envelope = crate::core::protection::envelope(&metadata.envelope)?;
    let body_store = metadata.body_store();
    let core =
        crate::core::schema::wire::CoreBody::decode(envelope.core_body.as_slice())
            .map_err(|e| invalid(format!("invalid core body: {e}")))?;
    let mut deployments = Vec::with_capacity(envelope.deployments.len());
    for signed in &envelope.deployments {
        let raw = crate::core::protection::read_deployment_body(signed, Some(body_store.as_ref()))?;
        deployments.push((
            signed.index,
            crate::core::schema::wire::DeploymentBody::decode(raw.as_ref())
                .map_err(|e| invalid(format!("invalid deployment body: {e}")))?,
        ));
    }
    let all_rank_count = envelope.ranks.len();
    let mut selected_deployment_index: Option<u32> = None;
    let deployments: Vec<crate::core::schema::wire::DeploymentBody> =
        if let Some(target_id) = deployment_id {
            let matching: Vec<usize> = deployments
                .iter()
                .enumerate()
                .filter(|(_, (_, body))| body.deployment_id == target_id)
                .map(|(index, _)| index)
                .collect();
            match matching.as_slice() {
                [index] => {
                    let (dep_index, selected) = deployments.remove(*index);
                    if tensor_parallel.is_some_and(|tp| selected.tensor_parallel != tp) {
                        return Err(invalid(format!(
                            "deployment {target_id:?} has tensor-parallel size {}, not {}",
                            selected.tensor_parallel,
                            tensor_parallel.unwrap()
                        )));
                    }
                    selected_deployment_index = Some(dep_index);
                    vec![selected]
                }
                [] => {
                    let available: Vec<&str> = deployments
                        .iter()
                        .map(|(_, body)| body.deployment_id.as_str())
                        .collect();
                    return Err(invalid(format!(
                        "core has no deployment named {target_id:?}; available: {available:?}"
                    )));
                }
                _ => {
                    return Err(invalid(format!(
                        "core repeats deployment id {target_id:?}"
                    )));
                }
            }
        } else if let Some(tensor_parallel) = tensor_parallel {
            let matching: Vec<usize> = deployments
                .iter()
                .enumerate()
                .filter(|(_, (_, body))| body.tensor_parallel == tensor_parallel)
                .map(|(index, _)| index)
                .collect();
            let available: Vec<u32> = deployments
                .iter()
                .map(|(_, body)| body.tensor_parallel)
                .collect();
            match matching.as_slice() {
                [index] => {
                    let (dep_index, selected) = deployments.remove(*index);
                    selected_deployment_index = Some(dep_index);
                    vec![selected]
                }
                [] => {
                    return Err(invalid(format!(
                        "core has no deployment with tensor-parallel size {tensor_parallel}; available: {available:?}"
                    )));
                }
                _ => {
                    let ids: Vec<&str> = matching
                        .iter()
                        .map(|&index| deployments[index].1.deployment_id.as_str())
                        .collect();
                    return Err(invalid(format!(
                        "core has several deployments with tensor-parallel size {tensor_parallel} ({ids:?}); select one with --deployment or omit --tensor-parallel to inspect the catalog"
                    )));
                }
            }
        } else {
            deployments.into_iter().map(|(_, body)| body).collect()
        };

    // Enforce the aggregate decoded rank-metadata budget before decompressing
    // any external rank body.
    let candidate_ranks: Vec<&crate::core::schema::wire::SignedRank> = envelope
        .ranks
        .iter()
        .filter(|signed| {
            selected_deployment_index.is_none_or(|dep| signed.deployment == dep)
        })
        .collect();
    let mut declared_rank_nbytes = 0u64;
    for signed in &candidate_ranks {
        let rank_nbytes = match &signed.external_body {
            Some(ext) => ext.decoded_nbytes,
            None => signed.body.len() as u64,
        };
        declared_rank_nbytes = declared_rank_nbytes
            .checked_add(rank_nbytes)
            .ok_or_else(|| invalid("rank metadata length overflow"))?;
        if declared_rank_nbytes > crate::core::schema::MAX_SELECTED_RANK_METADATA {
            return Err(invalid("unverified rank metadata exceeds its limit"));
        }
    }
    let mut rank_bodies = Vec::with_capacity(candidate_ranks.len());
    let mut raw_rank_nbytes = Vec::with_capacity(candidate_ranks.len());
    for signed in candidate_ranks {
        let raw = crate::core::protection::read_rank_body(signed, Some(body_store.as_ref()))?;
        raw_rank_nbytes.push(raw.len());
        rank_bodies.push(
            crate::core::schema::wire::RankBody::decode(raw.as_ref())
                .map_err(|e| invalid(format!("invalid rank body: {e}")))?,
        );
    }

    let selected_ranks: Vec<usize> = match rank {
        None => (0..rank_bodies.len()).collect(),
        Some(selected) => {
            let matches: Vec<usize> = rank_bodies
                .iter()
                .enumerate()
                .filter(|(_, body)| usize::try_from(body.rank).is_ok_and(|body| body == selected))
                .map(|(index, _)| index)
                .collect();
            match matches.len() {
                0 => return Err(invalid("requested rank is not part of this core")),
                1 => matches,
                _ => {
                    let ambiguous: Vec<&str> = matches
                        .iter()
                        .map(|&index| rank_bodies[index].deployment_id.as_str())
                        .collect();
                    return Err(invalid(format!(
                        "rank {selected} is ambiguous across deployments {ambiguous:?}; omit --rank to inspect the catalog"
                    )));
                }
            }
        }
    };

    let mut deployment_values = Vec::with_capacity(deployments.len());
    let mut vocabularies = Vec::new();
    for body in &deployments {
        let contract = body.contract.as_ref();
        let vocabulary = contract
            .and_then(|contract| contract.model_contract.as_ref())
            .map(|model| Value::from(model.vocabulary))
            .unwrap_or(Value::Null);
        vocabularies.push(vocabulary.clone());
        let max_active = contract
            .and_then(|contract| contract.max_active)
            .or_else(|| {
                rank_bodies
                    .iter()
                    .find(|rank| rank.deployment_id == body.deployment_id)
                    .and_then(|rank| rank.execution.as_ref())
                    .map(|execution| execution.max_active)
            });
        let model_contract = contract.and_then(|contract| contract.model_contract.as_ref());
        let frontend_default = crate::runtime_core::wire::FrontendSettings::default();
        let frontend = core.frontend.as_ref().unwrap_or(&frontend_default);
        let frontend_detail = if options.frontend || options.all {
            super::describe::frontend_json(
                frontend,
                model_contract.and_then(|model| model.frontend.as_ref()),
            )
        } else {
            Value::Null
        };
        let vision_detail = if options.frontend || options.all {
            super::describe::vision_json(
                model_contract.and_then(|model| model.vision.as_ref()),
                frontend,
                contract.map(|contract| contract.max_sequence_tokens),
            )
        } else {
            Value::Null
        };
        #[allow(deprecated)]
        let rebuild = &body.rebuild;
        let dep_ranks: Vec<&crate::core::schema::wire::RankBody> = rank_bodies
            .iter()
            .filter(|rank| rank.deployment_id == body.deployment_id)
            .collect();
        let has_device_pool = dep_ranks.iter().any(|r| {
            r.allocations.iter().any(|a| {
                a.sizing
                    .as_ref()
                    .is_some_and(|s| s.capacity == wire::Capacity::DevicePool as i32)
            })
        });
        let has_async_transfers = dep_ranks.iter().any(|r| {
            r.execution
                .as_ref()
                .is_some_and(|e| !e.async_transfers.is_empty())
        });
        let has_external_extents = dep_ranks.iter().any(|r| {
            !r.external_extents.is_empty()
                || r.execution
                    .as_ref()
                    .is_some_and(|e| e.async_transfers.iter().any(|c| !c.extents.is_empty()))
        });
        let strided_initializer_count: usize = dep_ranks
            .iter()
            .map(|r| r.strided_initializers.len())
            .sum();
        let world_size = usize::try_from(body.tensor_parallel)
            .ok()
            .filter(|&w| w > 0)
            .or_else(|| (!body.ranks.is_empty()).then_some(body.ranks.len()))
            .unwrap_or(dep_ranks.len());
        let parallelism =
            super::preparation::parallelism_from_preparation(body.preparation.as_ref(), world_size)?;
        let mut entry = json!({
            "id": body.deployment_id,
            "preparation": body.preparation.as_ref().map(super::preparation::preparation_json),
            "rebuild": rebuild,
            "frontend": frontend_detail,
            "vision": vision_detail,
            "tensor_parallel": body.tensor_parallel,
            "architecture": body.architecture,
            "has_device_pool": has_device_pool,
            "has_async_transfers": has_async_transfers,
            "has_external_extents": has_external_extents,
            "strided_initializers": strided_initializer_count,
            "pages": contract.map(|c| c.pages),
            "state_rows": contract.map(|c| c.state_rows),
            "max_sequence_tokens": contract.map(|c| c.max_sequence_tokens),
            "prefill_chunk_size": contract.map(|c| c.prefill_chunk_size),
            "max_active": max_active.map(Value::from).unwrap_or(Value::Null),
            "vocabulary": vocabulary,
            "ranks": body.ranks.iter().map(|rank| rank.rank).collect::<Vec<_>>(),
        });
        if parallelism.is_dp_ep() {
            entry["parallelism"] = serde_json::to_value(parallelism).map_err(|error| {
                invalid(format!("cannot serialize parallelism contract: {error}"))
            })?;
        }
        deployment_values.push(entry);
    }
    let common_vocabulary = match vocabularies.split_first() {
        None => Value::Null,
        Some((first, rest)) if !first.is_null() && rest.iter().all(|value| value == first) => {
            first.clone()
        }
        Some(_) => Value::Null,
    };

    // The selected deployment comes from the decoded rank body, never from commitment lists that
    // an unverified envelope could leave inconsistent.
    let selected_deployment = match rank {
        Some(selected) => rank_bodies
            .iter()
            .find(|body| usize::try_from(body.rank).is_ok_and(|rank| rank == selected))
            .and_then(|body| {
                deployment_values
                    .iter()
                    .find(|deployment| deployment["id"] == body.deployment_id)
            }),
        None if deployment_values.len() == 1 => deployment_values.first(),
        None => None,
    };
    let capacity = |name: &str| {
        selected_deployment
            .and_then(|deployment| deployment.get(name).cloned())
            .unwrap_or(Value::Null)
    };

    let mut reconstructed_nbytes = 0u64;
    for &index in &selected_ranks {
        let rank_nbytes = crate::core::prepared_weights::reconstructed_rank_nbytes(
            &rank_bodies[index],
            raw_rank_nbytes[index],
        )?;
        reconstructed_nbytes = reconstructed_nbytes
            .checked_add(rank_nbytes)
            .ok_or_else(|| invalid("rank metadata length overflow"))?;
        if reconstructed_nbytes > crate::core::schema::MAX_SELECTED_RANK_METADATA {
            return Err(invalid(
                "unverified reconstructed rank metadata exceeds its limit; pass --tensor-parallel (and --rank if needed) to narrow the selection",
            ));
        }
    }

    let location_external_repo: std::collections::BTreeMap<&[u8], u32> = metadata
        .locations
        .locations
        .iter()
        .map(|location| (location.payload_id.as_slice(), location.external_repository_id))
        .collect();
    let mut ranks = Vec::with_capacity(selected_ranks.len());
    for index in selected_ranks {
        let body = &rank_bodies[index];
        let execution = body.execution.as_ref();
        let rebuild_weights = super::describe::payload_rebuild_weights_json(body, options)?;
        let mut entry = json!({
            "rank": body.rank,
            "deployment": body.deployment_id,
            "rebuild_weights": rebuild_weights,
        });
        super::describe::insert_rank_dynamic_metadata(
            &mut entry,
            body.allocations.iter().map(|a| {
                (
                    a.name.as_str(),
                    a.sizing.as_ref(),
                    wire::Memory::try_from(a.memory).ok(),
                )
            }),
            execution,
            Some(&body.external_extents),
        );
        if options.memory_map || options.all {
            entry["reservations"] = json!(
                body.reservations
                    .iter()
                    .map(|reservation| json!({
                        "address": reservation.address, "nbytes": reservation.nbytes,
                    }))
                    .collect::<Vec<_>>()
            );
            entry["initializers"] = json!(body.initializers.iter().map(|initializer| {
                let external_repository_id = initializer
                    .source
                    .as_ref()
                    .and_then(|use_| use_.slice.as_ref())
                    .and_then(|slice| location_external_repo.get(slice.payload_id.as_slice()).copied())
                    .unwrap_or(0);
                json!({
                    "allocation": initializer.allocation,
                    "destination_offset": initializer.destination_offset,
                    "external_repository_id": external_repository_id,
                    "payload": initializer.source.as_ref().and_then(|use_| use_.slice.as_ref()).map(|slice| json!({
                        "id": slice.payload_id.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                        "offset": slice.offset, "nbytes": slice.nbytes,
                    })),
                })
            }).collect::<Vec<_>>());
            entry["strided_initializers"] = json!(body.strided_initializers.iter().map(|init| {
                let external_repository_id = init
                    .source
                    .as_ref()
                    .and_then(|use_| use_.slice.as_ref())
                    .and_then(|slice| location_external_repo.get(slice.payload_id.as_slice()).copied())
                    .unwrap_or(0);
                json!({
                    "record_stride": init.record_stride,
                    "record_count": init.record_count,
                    "external_repository_id": external_repository_id,
                    "payload": init.source.as_ref().and_then(|use_| use_.slice.as_ref()).map(|slice| json!({
                        "id": slice.payload_id.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                        "offset": slice.offset, "nbytes": slice.nbytes,
                    })),
                    "fields": init.fields.iter().map(|field| json!({
                        "allocation": field.allocation,
                        "destination_offset": field.destination_offset,
                        "destination_stride": field.destination_stride,
                        "source_offset": field.source_offset,
                        "nbytes": field.nbytes,
                        "inner_count": field.inner_count,
                        "inner_source_stride": field.inner_source_stride,
                        "inner_destination_stride": field.inner_destination_stride,
                    })).collect::<Vec<_>>(),
                })
            }).collect::<Vec<_>>());
            entry["execution_buffers"] = json!(body.execution.as_ref().map(|execution| execution.buffers.iter().map(|buffer| json!({
                "name": buffer.name, "nbytes": buffer.nbytes, "dtype": buffer.dtype,
                "shape": buffer.shape, "strides": buffer.strides,
                "allocation": buffer.reference.as_ref().map(|reference| reference.allocation.clone()),
                "offset": buffer.reference.as_ref().map(|reference| reference.offset),
            })).collect::<Vec<_>>()).unwrap_or_default());
            entry["allocations"] = json!(
                body.allocations
                    .iter()
                    .map(|allocation| json!({
                        "name": allocation.name, "nbytes": allocation.nbytes,
                        "address": allocation.address, "alignment": allocation.alignment,
                        "memory": allocation.memory, "sizing": allocation.sizing,
                    }))
                    .collect::<Vec<_>>()
            );
        }
        if options.graphs || options.all {
            entry["execution_graphs"] = json!(
                body.execution
                    .as_ref()
                    .map(|execution| {
                        execution.graphs.iter().map(|graph| json!({
                "name": graph.name, "kind": graph.kind, "sampling_mode": graph.sampling_mode,
                "batch_capacity": graph.batch_capacity, "token_capacity": graph.token_capacity,
                "packed_token_capacity": graph.packed_token_capacity,
                "prefill_capacity": graph.prefill_capacity,
                "draft_tokens": graph.draft_tokens, "verify_tokens": graph.verify_tokens,
                "estimated_duration_ns": graph.estimated_duration_ns,
            })).collect::<Vec<_>>()
                    })
                    .unwrap_or_default()
            );
            entry["graphs"] = json!(
                body.graphs
                    .iter()
                    .map(|graph| json!({
                        "name": graph.name, "node_count": graph.node_count,
                        "edge_count": graph.edge_count, "resource": graph.resource,
                        "min_compute_sms": graph.min_compute_sms,
                        "max_cluster_size": graph.max_cluster_size,
                    }))
                    .collect::<Vec<_>>()
            );
        }
        ranks.push(entry);
    }
    let assets = if options.frontend || options.all {
        core.assets.iter().map(|asset| json!({
            "name": asset.name,
            "bytes": asset.payload.as_ref().and_then(|use_| use_.slice.as_ref()).map(|slice| slice.nbytes).unwrap_or(0),
            "sha256": asset.sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
        })).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut model_value = json!({
        "model_id": core.model_identity,
        "identity": core.model_identity,
        "hardware": core.hardware_identity,
        "max_sequence_tokens": capacity("max_sequence_tokens"),
        "prefill_chunk_size": capacity("prefill_chunk_size"),
        "max_active": capacity("max_active"),
        "vocabulary": common_vocabulary,
    });
    let selected_parallelism = capacity("parallelism");
    if !selected_parallelism.is_null() {
        model_value["parallelism"] = selected_parallelism;
    }
    Ok(json!({
        "core": {
            "signatures_verified": false,
            "metadata": "unverified",
            "format": "payload",
            "format_version": core.format_version,
            "path": path.display().to_string(),
            "frontend_settings": if options.frontend || options.all {
                core.frontend.as_ref().and_then(|frontend| serde_json::to_value(frontend).ok()).unwrap_or(Value::Null)
            } else {
                Value::Null
            },
            "publisher": core.publisher.as_ref().map(|publisher| json!({
                "namespace": publisher.namespace,
                "official_source": publisher.official_source,
                "development": publisher.development,
            })),
            "external_repositories": super::describe::external_repositories_json(&metadata.locations),
        },
        "external_repositories": super::describe::external_repositories_json(&metadata.locations),
        "preparation": capacity("preparation"),
        "rebuild": capacity("rebuild"),
        "model": model_value,
        "deployments": deployment_values,
        "assets": assets,
        "payloads": core.payloads.len(),
        "ranks": ranks,
        "rank_count": if tensor_parallel.is_some() { rank_bodies.len() } else { all_rank_count },
        "selected_tensor_parallel": tensor_parallel,
        "selected_rank": rank,
    }))
}

#[cfg(test)]
mod tests {
    use std::fs;

    #[test]
    fn core_primary_requires_canonical_directory_primary() {
        let root = std::env::temp_dir().join(format!("flare-unverified-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        assert!(super::core_primary(&root).is_err(), "no primary");
        fs::write(root.join("model.safetensors"), b"x").unwrap();
        assert_eq!(
            super::core_primary(&root).unwrap(),
            root.join("model.safetensors")
        );
        let file = root.join("packed.safetensors");
        fs::write(&file, b"x").unwrap();
        assert_eq!(super::core_primary(&file).unwrap(), file);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn unverified_metadata_exposes_3d_strided_fields_and_external_repositories() {
        use crate::core::{
            PayloadId,
            container::{self, Source, Writer},
            protection::EnvelopeBuilder,
            reader,
            schema::{self, wire as pwire},
        };
        use prost::Message as _;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let root = std::env::temp_dir().join(format!(
            "flare-unverified-3d-ext-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let shard_id = PayloadId::of(b"3d-strided-external-shard");
        let sha = "0123456789abcdef0123456789abcdef01234567";

        let rank = pwire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(Default::default()),
            allocations: vec![pwire::Allocation {
                name: "w3d".into(),
                nbytes: 2048,
                alignment: 64,
                address: Some(0x1000),
                memory: crate::runtime_core::protobuf::wire::Memory::Device as i32,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(pwire::PayloadUse {
                    slice: Some(pwire::PayloadSlice {
                        payload_id: shard_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: 1024,
                    }),
                    role: pwire::PayloadRole::Weights as i32,
                }),
                record_stride: 256,
                record_count: 4,
                fields: vec![pwire::StridedField {
                    allocation: "w3d".into(),
                    destination_offset: 32,
                    destination_stride: 512,
                    source_offset: 0,
                    nbytes: 32,
                    inner_count: 8,
                    inner_source_stride: 32,
                    inner_destination_stride: 64,
                }],
            }],
            payloads: vec![pwire::PayloadDescriptor {
                id: shard_id.as_bytes().to_vec(),
                nbytes: 1024,
            }],
            ..Default::default()
        };
        let rank_bytes = rank.encode_to_vec();
        let deployment = pwire::DeploymentBody {
            deployment_id: "sm120-tp1".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            contract: Some(Default::default()),
            ranks: vec![pwire::RankCommitment {
                rank: 0,
                body_digest: crate::core::protection::sha256(&rank_bytes).to_vec(),
            }],
            payloads: vec![pwire::PayloadDescriptor {
                id: shard_id.as_bytes().to_vec(),
                nbytes: 1024,
            }],
            ..Default::default()
        };
        let dep_bytes = deployment.encode_to_vec();
        let core = pwire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: vec![0x55; 32],
            model_identity: "org/inspect-3d".into(),
            hardware_identity: "sm120".into(),
            frontend: Some(Default::default()),
            sampling_defaults: Some(Default::default()),
            deployments: vec![pwire::DeploymentCommitment {
                deployment_id: "sm120-tp1".into(),
                body_digest: crate::core::protection::sha256(&dep_bytes).to_vec(),
            }],
            ..Default::default()
        };
        let mut builder = EnvelopeBuilder::new(core.encode_to_vec(), public_key, [0x55; 32]).unwrap();
        builder.deployment(0, dep_bytes).unwrap();
        builder.rank(0, 0, rank_bytes).unwrap();
        let envelope = builder.sign(&key).unwrap();
        let locations = pwire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![pwire::PayloadLocation {
                payload_id: shard_id.as_bytes().to_vec(),
                file: "weights/shard-00/group-000.safetensors".into(),
                tensor: container::COMPANION_TENSOR.into(),
                external_repository_id: 1,
            }],
            available_deployments: vec!["sm120-tp1".into()],
            external_repositories: vec![pwire::ExternalRepositoryHint {
                id: 1,
                repository: "org/weights--v2".into(),
                commit_sha: sha.into(),
            }],
        }
        .encode_to_vec();

        let primary = root.join("model.safetensors");
        let mut out = fs::File::create(&primary).unwrap();
        let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
            .unwrap();
        writer
            .add(reader::LOCATIONS, locations.len() as u64, Source::Bytes(locations))
            .unwrap();
        writer.finish().unwrap();
        drop(out);

        let inspected = super::unverified_metadata(
            &root,
            crate::runtime_core::InspectionOptions {
                memory_map: true,
                ..Default::default()
            },
            Some(0),
        )
        .unwrap();
        assert_eq!(inspected["external_repositories"][0]["id"], 1);
        assert_eq!(inspected["external_repositories"][0]["repository"], "org/weights--v2");
        assert_eq!(inspected["external_repositories"][0]["commit_sha"], sha);
        assert_eq!(inspected["core"]["external_repositories"][0]["id"], 1);
        let strided = &inspected["ranks"][0]["strided_initializers"][0];
        assert_eq!(strided["external_repository_id"], 1);
        assert_eq!(strided["fields"][0]["inner_count"], 8);
        assert_eq!(strided["fields"][0]["inner_source_stride"], 32);
        assert_eq!(strided["fields"][0]["inner_destination_stride"], 64);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn unverified_payload_exposes_model_parallelism_for_single_dp_ep_deployment_and_omits_for_tp() {
        use crate::core::{
            PayloadId,
            container::{self, Source, Writer},
            protection::EnvelopeBuilder,
            reader,
            schema::{self, wire as pwire},
        };
        use crate::runtime_core::wire as rwire;
        use prost::Message;
        use ring::signature::{Ed25519KeyPair, KeyPair};
        use serde_json::Value;

        let run_case = |dp_ep: bool, tag: &str| -> Value {
            let root = std::env::temp_dir().join(format!(
                "helios-unverified-parallelism-{tag}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();

            let rng = ring::rand::SystemRandom::new();
            let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
            let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
            let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
            let graph_id = PayloadId::of(b"graph");
            let mut rank_bytes_list = Vec::new();
            let mut rank_commitments = Vec::new();
            for rank in 0..4u32 {
                let rb = pwire::RankBody {
                    rank,
                    deployment_id: "gb202-tp4".into(),
                    context: Some(Default::default()),
                    execution: Some(rwire::Execution {
                        max_active: 64,
                        ..Default::default()
                    }),
                    ..Default::default()
                }
                .encode_to_vec();
                rank_commitments.push(pwire::RankCommitment {
                    rank,
                    body_digest: crate::core::protection::sha256(&rb).to_vec(),
                });
                rank_bytes_list.push(rb);
            }
            let preparation = dp_ep.then(|| rwire::PreparationManifest {
                version: 1,
                parameters: vec![
                    rwire::PreparationParameter {
                        key: "dp_ep".into(),
                        scope: rwire::PreparationParameterScope::Deployment as i32,
                        value: Some(rwire::PreparationValue {
                            value: Some(rwire::preparation_value::Value::BoolValue(true)),
                        }),
                    },
                    rwire::PreparationParameter {
                        key: "ep_hetero_recv_tokens".into(),
                        scope: rwire::PreparationParameterScope::Deployment as i32,
                        value: Some(rwire::PreparationValue {
                            value: Some(rwire::preparation_value::Value::UintValue(8192)),
                        }),
                    },
                ],
                ..Default::default()
            });
            let dep_bytes = pwire::DeploymentBody {
                deployment_id: "gb202-tp4".into(),
                architecture: vec![12, 0],
                tensor_parallel: 4,
                contract: Some(rwire::ServingContract {
                    max_sequence_tokens: 131072,
                    prefill_chunk_size: 4096,
                    ..Default::default()
                }),
                preparation,
                ranks: rank_commitments,
                payloads: vec![pwire::PayloadDescriptor {
                    id: graph_id.as_bytes().to_vec(),
                    nbytes: 5,
                }],
                ..Default::default()
            }
            .encode_to_vec();
            let core_bytes = pwire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![0x44; 32],
                model_identity: "org/unverified-dp-ep".into(),
                hardware_identity: "gb202".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                deployments: vec![pwire::DeploymentCommitment {
                    deployment_id: "gb202-tp4".into(),
                    body_digest: crate::core::protection::sha256(&dep_bytes).to_vec(),
                }],
                ..Default::default()
            }
            .encode_to_vec();
            let mut builder = EnvelopeBuilder::new(core_bytes, public_key, [0x44; 32]).unwrap();
            builder.deployment(0, dep_bytes).unwrap();
            for (rank, rb) in rank_bytes_list.into_iter().enumerate() {
                builder.rank(0, rank as u32, rb).unwrap();
            }
            let envelope = builder.sign(&key).unwrap();
            let locations = pwire::LocationSet {
                version: schema::FORMAT_VERSION,
                available_deployments: vec!["gb202-tp4".into()],
                ..Default::default()
            }
            .encode_to_vec();
            let primary = root.join("model.safetensors");
            let mut out = fs::File::create(&primary).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
                .unwrap();
            writer
                .add(reader::LOCATIONS, locations.len() as u64, Source::Bytes(locations))
                .unwrap();
            writer.finish().unwrap();
            drop(out);

            let inspected =
                super::unverified_metadata(&root, crate::runtime_core::InspectionOptions::default(), None)
                    .unwrap();
            let _ = fs::remove_dir_all(&root);
            inspected
        };

        let dp = run_case(true, "dp");
        assert_eq!(dp["deployments"][0]["parallelism"]["mode"], "dp_ep");
        assert_eq!(dp["model"]["parallelism"]["mode"], "dp_ep");
        assert_eq!(dp["model"]["parallelism"]["world_size"], 4);
        assert_eq!(dp["model"]["parallelism"]["ep_hetero_recv_tokens"], 8192);

        let tp = run_case(false, "tp");
        assert!(tp["deployments"][0].get("parallelism").is_none());
        assert!(tp["model"].get("parallelism").is_none());
    }

    #[test]
    fn unverified_payload_rejects_malformed_dp_ep_preparation_metadata() {
        use crate::core::{
            PayloadId,
            container::{self, Source, Writer},
            protection::EnvelopeBuilder,
            reader,
            schema::{self, wire as pwire},
        };
        use crate::runtime_core::wire as rwire;
        use prost::Message;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let inspect_with_params = |world: u32, params: Vec<rwire::PreparationParameter>, tag: &str| {
            let root = std::env::temp_dir().join(format!(
                "helios-unverified-bad-dpep-{tag}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).unwrap();

            let rng = ring::rand::SystemRandom::new();
            let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
            let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
            let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
            let graph_id = PayloadId::of(b"graph");
            let mut rank_bytes_list = Vec::new();
            let mut rank_commitments = Vec::new();
            for rank in 0..world {
                let rb = pwire::RankBody {
                    rank,
                    deployment_id: "gb202-dp".into(),
                    context: Some(Default::default()),
                    execution: Some(rwire::Execution {
                        max_active: 64,
                        ..Default::default()
                    }),
                    ..Default::default()
                }
                .encode_to_vec();
                rank_commitments.push(pwire::RankCommitment {
                    rank,
                    body_digest: crate::core::protection::sha256(&rb).to_vec(),
                });
                rank_bytes_list.push(rb);
            }
            let dep_bytes = pwire::DeploymentBody {
                deployment_id: "gb202-dp".into(),
                architecture: vec![12, 0],
                tensor_parallel: world,
                contract: Some(rwire::ServingContract {
                    max_sequence_tokens: 131072,
                    prefill_chunk_size: 4096,
                    ..Default::default()
                }),
                preparation: Some(rwire::PreparationManifest {
                    version: 1,
                    parameters: params,
                    ..Default::default()
                }),
                ranks: rank_commitments,
                payloads: vec![pwire::PayloadDescriptor {
                    id: graph_id.as_bytes().to_vec(),
                    nbytes: 5,
                }],
                ..Default::default()
            }
            .encode_to_vec();
            let core_bytes = pwire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![0x45; 32],
                model_identity: "org/unverified-bad-dp-ep".into(),
                hardware_identity: "gb202".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                deployments: vec![pwire::DeploymentCommitment {
                    deployment_id: "gb202-dp".into(),
                    body_digest: crate::core::protection::sha256(&dep_bytes).to_vec(),
                }],
                ..Default::default()
            }
            .encode_to_vec();
            let mut builder = EnvelopeBuilder::new(core_bytes, public_key, [0x45; 32]).unwrap();
            builder.deployment(0, dep_bytes).unwrap();
            for (rank, rb) in rank_bytes_list.into_iter().enumerate() {
                builder.rank(0, rank as u32, rb).unwrap();
            }
            let envelope = builder.sign(&key).unwrap();
            let locations = pwire::LocationSet {
                version: schema::FORMAT_VERSION,
                available_deployments: vec!["gb202-dp".into()],
                ..Default::default()
            }
            .encode_to_vec();
            let primary = root.join("model.safetensors");
            let mut out = fs::File::create(&primary).unwrap();
            let mut writer = Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
            writer
                .add(reader::MANIFEST, envelope.len() as u64, Source::Bytes(envelope))
                .unwrap();
            writer
                .add(reader::LOCATIONS, locations.len() as u64, Source::Bytes(locations))
                .unwrap();
            writer.finish().unwrap();
            drop(out);

            let res = super::unverified_metadata(
                &root,
                crate::runtime_core::InspectionOptions::default(),
                None,
            );
            let _ = fs::remove_dir_all(&root);
            res
        };

        let bad_type = inspect_with_params(
            4,
            vec![rwire::PreparationParameter {
                key: "dp_ep".into(),
                scope: rwire::PreparationParameterScope::Deployment as i32,
                value: Some(rwire::PreparationValue {
                    value: Some(rwire::preparation_value::Value::StringValue("true".into())),
                }),
            }],
            "bad-type",
        );
        assert!(bad_type.is_err(), "string dp_ep must fail closed, got {bad_type:?}");

        let negative_recv = inspect_with_params(
            4,
            vec![
                rwire::PreparationParameter {
                    key: "dp_ep".into(),
                    scope: rwire::PreparationParameterScope::Deployment as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::BoolValue(true)),
                    }),
                },
                rwire::PreparationParameter {
                    key: "ep_hetero_recv_tokens".into(),
                    scope: rwire::PreparationParameterScope::Deployment as i32,
                    value: Some(rwire::PreparationValue {
                        value: Some(rwire::preparation_value::Value::IntValue(-1)),
                    }),
                },
            ],
            "neg-recv",
        );
        assert!(
            negative_recv.is_err(),
            "negative ep_hetero_recv_tokens must fail closed, got {negative_recv:?}"
        );

        let single_rank = inspect_with_params(
            1,
            vec![rwire::PreparationParameter {
                key: "dp_ep".into(),
                scope: rwire::PreparationParameterScope::Deployment as i32,
                value: Some(rwire::PreparationValue {
                    value: Some(rwire::preparation_value::Value::BoolValue(true)),
                }),
            }],
            "world1",
        );
        assert!(
            single_rank.is_err(),
            "1-rank dp_ep must fail closed, got {single_rank:?}"
        );

        let bad_scope = inspect_with_params(
            4,
            vec![rwire::PreparationParameter {
                key: "dp_ep".into(),
                scope: rwire::PreparationParameterScope::Combine as i32,
                value: Some(rwire::PreparationValue {
                    value: Some(rwire::preparation_value::Value::BoolValue(true)),
                }),
            }],
            "bad-scope",
        );
        assert!(
            bad_scope.is_err(),
            "non-DEPLOYMENT dp_ep must fail closed, got {bad_scope:?}"
        );
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Validation, legacy projection, inspection formatting, and generic compatibility
//! comparison for `PreparationManifest`.
//!
//! Core combination and cached-weight reuse compare preparation compatibility generically
//! through parameter scopes declared by Ignition, without hardcoding Ignition-specific
//! option names or inheritance rules. Serving reads only the signed parallel topology
//! parameters when present so data-parallel / expert-parallel deployments load without
//! changing the core wire schema.

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::format::invalid;
use super::wire;
use crate::Result;

/// Preparation manifest schema version written by current exporters.
pub const PREPARATION_MANIFEST_VERSION: u32 = 1;

const MAX_PARAMETERS: usize = 512;
const MAX_KEY_BYTES: usize = 128;
const MAX_STRING_BYTES: usize = 4096;
const MAX_LIST_VALUES: usize = 65_536;
const MAX_TOTAL_LIST_VALUES: usize = 65_536;
const MAX_VALUE_DEPTH: usize = 4;
const MAX_REPRODUCTION_ARGS: usize = 4096;
const MAX_REPRODUCTION_ARG_BYTES: usize = 4 << 20;
const MAX_REPRODUCTION_ARGS_BYTES: usize = 16 << 20;

fn check_bounded_text(value: &str, limit: usize, what: &str) -> Result<()> {
    if value.len() > limit {
        return Err(invalid(format!(
            "invalid {what}: length {} exceeds maximum {limit} bytes",
            value.len()
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(invalid(format!(
            "invalid {what}: contains control character"
        )));
    }
    Ok(())
}

fn validate_key(key: &str) -> Result<()> {
    if key.is_empty()
        || key.len() > MAX_KEY_BYTES
        || !key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
    {
        return Err(invalid(format!("invalid preparation parameter key {key:?}")));
    }
    Ok(())
}

fn validate_value(
    value: &wire::PreparationValue,
    depth: usize,
    remaining_list_values: &mut usize,
) -> Result<()> {
    use wire::preparation_value::Value as Kind;
    match value.value.as_ref() {
        Some(Kind::BoolValue(_) | Kind::IntValue(_) | Kind::UintValue(_)) => Ok(()),
        Some(Kind::FloatValue(number)) => {
            if !number.is_finite() {
                return Err(invalid("preparation parameter float value must be finite"));
            }
            Ok(())
        }
        Some(Kind::StringValue(text)) => {
            check_bounded_text(text, MAX_STRING_BYTES, "preparation parameter string value")
        }
        Some(Kind::ListValue(list)) => {
            if depth >= MAX_VALUE_DEPTH {
                return Err(invalid("preparation parameter list nesting exceeds limit"));
            }
            if list.values.len() > MAX_LIST_VALUES {
                return Err(invalid("preparation parameter list exceeds maximum length"));
            }
            let Some(next_remaining) = remaining_list_values.checked_sub(list.values.len()) else {
                return Err(invalid(
                    "preparation parameter list values exceed manifest budget",
                ));
            };
            *remaining_list_values = next_remaining;
            for item in &list.values {
                validate_value(item, depth + 1, remaining_list_values)?;
            }
            Ok(())
        }
        None => Err(invalid("preparation parameter value is required")),
    }
}

/// Validate structural bounds, key ordering, parameter scopes, and values.
pub fn validate_preparation_manifest(manifest: &wire::PreparationManifest) -> Result<()> {
    if manifest.version != PREPARATION_MANIFEST_VERSION {
        return Err(invalid(format!(
            "unsupported preparation manifest version {}",
            manifest.version
        )));
    }
    check_bounded_text(&manifest.recipe, MAX_STRING_BYTES, "preparation recipe")?;
    check_bounded_text(
        &manifest.source_identity,
        MAX_STRING_BYTES,
        "preparation source_identity",
    )?;
    check_bounded_text(
        &manifest.checkpoint_repository,
        MAX_STRING_BYTES,
        "preparation checkpoint_repository",
    )?;
    check_bounded_text(
        &manifest.checkpoint_revision,
        MAX_STRING_BYTES,
        "preparation checkpoint_revision",
    )?;
    if manifest.reproduction_args.len() > MAX_REPRODUCTION_ARGS {
        return Err(invalid("reproduction_args exceeds maximum entry count"));
    }
    let mut total_arg_bytes = 0usize;
    for (index, arg) in manifest.reproduction_args.iter().enumerate() {
        if arg.is_empty() {
            return Err(invalid("reproduction_args entries must be non-empty"));
        }
        check_bounded_text(
            arg,
            MAX_REPRODUCTION_ARG_BYTES,
            &format!("reproduction_args entry[{index}]"),
        )?;
        total_arg_bytes = total_arg_bytes
            .checked_add(arg.len())
            .filter(|&total| total <= MAX_REPRODUCTION_ARGS_BYTES)
            .ok_or_else(|| {
                invalid(format!(
                    "reproduction_args total length exceeds maximum {MAX_REPRODUCTION_ARGS_BYTES} bytes"
                ))
            })?;
    }
    if manifest.parameters.len() > MAX_PARAMETERS {
        return Err(invalid("preparation parameters exceed maximum count"));
    }
    let mut previous_key: Option<&str> = None;
    let mut remaining_list_values = MAX_TOTAL_LIST_VALUES;
    for parameter in &manifest.parameters {
        validate_key(&parameter.key)?;
        if previous_key.is_some_and(|prev| prev >= parameter.key.as_str()) {
            return Err(invalid(
                "preparation parameters must have unique keys in strictly ascending order",
            ));
        }
        previous_key = Some(&parameter.key);
        let scope = wire::PreparationParameterScope::try_from(parameter.scope)
            .map_err(|_| invalid("unknown preparation parameter scope"))?;
        if scope == wire::PreparationParameterScope::Unspecified {
            return Err(invalid("preparation parameter scope must be specified"));
        }
        let value = parameter
            .value
            .as_ref()
            .ok_or_else(|| invalid("preparation parameter value is required"))?;
        validate_value(value, 0, &mut remaining_list_values)?;
    }
    Ok(())
}

fn param_bool(value: bool) -> wire::PreparationValue {
    wire::PreparationValue {
        value: Some(wire::preparation_value::Value::BoolValue(value)),
    }
}

fn param_string(value: impl Into<String>) -> wire::PreparationValue {
    wire::PreparationValue {
        value: Some(wire::preparation_value::Value::StringValue(value.into())),
    }
}

/// Project a deprecated `RebuildManifest` into its canonical semantic
/// `PreparationManifest` form for cross-version core combination and
/// cached-weight reuse.
#[allow(deprecated)]
pub fn from_legacy_rebuild_manifest(legacy: &wire::RebuildManifest) -> wire::PreparationManifest {
    use wire::PreparationParameterScope as Scope;

    let mut parameters = BTreeMap::<String, (Scope, wire::PreparationValue)>::new();
    let mut insert = |key: &str, scope: Scope, value: wire::PreparationValue| {
        parameters.insert(key.to_owned(), (scope, value));
    };

    // Target-model weight semantics.
    insert(
        "online_mxfp8",
        Scope::TargetWeight,
        param_bool(legacy.online_mxfp8),
    );
    insert(
        "online_mxfp8_scope",
        Scope::TargetWeight,
        param_string(if legacy.online_mxfp8_scope.is_empty() {
            "all"
        } else {
            &legacy.online_mxfp8_scope
        }),
    );
    if let Some(compression) = &legacy.expert_scale_compression {
        insert(
            "expert_scale_compression",
            Scope::TargetWeight,
            param_string(compression.clone()),
        );
    }

    // Shared core-combination semantics.
    insert(
        "language_model_only",
        Scope::Combine,
        param_bool(legacy.language_model_only),
    );
    insert(
        "mla_compute_mode",
        Scope::Combine,
        param_string(legacy.mla_compute_mode.clone()),
    );
    if let Some(speculation) = &legacy.speculation {
        insert(
            "speculation.vocabulary_parallel_sampling",
            Scope::Combine,
            param_bool(speculation.vocabulary_parallel_sampling),
        );
        if !speculation.proposal_source.is_empty() {
            insert(
                "speculation.proposal_source",
                Scope::Combine,
                param_string(speculation.proposal_source.clone()),
            );
        }
        if speculation.history_drafts {
            insert("speculation.history_drafts", Scope::Combine, param_bool(true));
        }

        // Draft-model weight semantics.
        insert("speculation.has_draft", Scope::DraftWeight, param_bool(true));
        if !speculation.method.is_empty() {
            insert(
                "speculation.method",
                Scope::DraftWeight,
                param_string(speculation.method.clone()),
            );
        }
        if let Some(quant) = legacy.effective_draft_body_quantization() {
            insert(
                "speculation.draft_body_quantization",
                Scope::DraftWeight,
                param_string(quant),
            );
        }
        if let Some(quant) = &speculation.draft_head_quantization {
            insert(
                "speculation.draft_head_quantization",
                Scope::DraftWeight,
                param_string(quant.clone()),
            );
        }
        if let Some(quant) = &speculation.markov_head_quantization {
            insert(
                "speculation.markov_head_quantization",
                Scope::DraftWeight,
                param_string(quant.clone()),
            );
        }
    }

    wire::PreparationManifest {
        version: PREPARATION_MANIFEST_VERSION,
        recipe: legacy.recipe.clone(),
        source_identity: legacy.source_identity.clone(),
        checkpoint_repository: legacy.checkpoint_repository.clone(),
        checkpoint_revision: legacy.checkpoint_revision.clone(),
        local_checkpoint: legacy.local_checkpoint,
        reproduction_args: legacy.reproduction_args.clone(),
        parameters: parameters
            .into_iter()
            .map(|(key, (scope, value))| wire::PreparationParameter {
                key,
                scope: scope as i32,
                value: Some(value),
            })
            .collect(),
    }
}

/// Resolve either a `PreparationManifest` or a deprecated `RebuildManifest` into
/// one validated preparation view for compatibility checks.
#[allow(deprecated)]
pub fn resolve_preparation<'a>(
    preparation: Option<&'a wire::PreparationManifest>,
    legacy: Option<&'a wire::RebuildManifest>,
) -> Result<Option<Cow<'a, wire::PreparationManifest>>> {
    match (preparation, legacy) {
        (Some(_), Some(_)) => Err(invalid(
            "deployment cannot carry both preparation and deprecated rebuild metadata",
        )),
        (Some(manifest), None) => {
            validate_preparation_manifest(manifest)?;
            Ok(Some(Cow::Borrowed(manifest)))
        }
        (None, Some(rebuild)) => Ok(Some(Cow::Owned(from_legacy_rebuild_manifest(rebuild)))),
        (None, None) => Ok(None),
    }
}

fn find_deployment_parameter<'a>(
    manifest: &'a wire::PreparationManifest,
    key: &str,
) -> Result<Option<&'a wire::PreparationParameter>> {
    let deployment_scope = wire::PreparationParameterScope::Deployment as i32;
    let mut matches = manifest.parameters.iter().filter(|p| p.key == key);
    let Some(param) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        return Err(invalid(format!(
            "preparation parameter {key} must not be declared more than once"
        )));
    }
    if param.scope != deployment_scope {
        return Err(invalid(format!(
            "preparation parameter {key} must have DEPLOYMENT scope"
        )));
    }
    Ok(Some(param))
}

fn dp_ep_flag(manifest: &wire::PreparationManifest) -> Result<bool> {
    use wire::preparation_value::Value as Kind;
    match find_deployment_parameter(manifest, "dp_ep")? {
        None => Ok(false),
        Some(param) => match param.value.as_ref().and_then(|v| v.value.as_ref()) {
            Some(Kind::BoolValue(v)) => Ok(*v),
            _ => Err(invalid("preparation parameter dp_ep must be a boolean")),
        },
    }
}

/// Default single-strip local token cap for DP-EP deployments that enable
/// `ep_ping_pong = true` without declaring an explicit `ep_max_local_tokens`
/// limit (ping-pong kernels split at 2048 local tokens, so graphs strictly
/// below 2048 execute a single EP collective strip per MoE layer).
const DEFAULT_EP_PING_PONG_MAX_LOCAL_TOKENS: usize = 2047;

/// Extract the serving parallelism contract from signed preparation parameters.
///
/// Deployments without `dp_ep = true` default to tensor parallelism (`Tp`).
/// Recognized DP-EP parameters must carry `DEPLOYMENT` scope, appear at most
/// once, and have valid types/bounds whenever present (even when `dp_ep` is
/// absent or `false`).
pub fn parallelism_from_preparation(
    preparation: Option<&wire::PreparationManifest>,
    world_size: usize,
) -> Result<crate::model::ParallelismContract> {
    use wire::preparation_value::Value as Kind;
    let Some(manifest) = preparation else {
        return Ok(crate::model::ParallelismContract::Tp);
    };
    let find = |key: &str| find_deployment_parameter(manifest, key);
    let dp_ep = dp_ep_flag(manifest)?;
    let ep_ping_pong = match find("ep_ping_pong")? {
        None => false,
        Some(param) => match param.value.as_ref().and_then(|v| v.value.as_ref()) {
            Some(Kind::BoolValue(v)) => *v,
            _ => return Err(invalid("preparation parameter ep_ping_pong must be a boolean")),
        },
    };
    let parse_optional_nonnegative = |key: &str| -> Result<Option<usize>> {
        match find(key)? {
            None => Ok(None),
            Some(param) => match param.value.as_ref().and_then(|v| v.value.as_ref()) {
                Some(Kind::UintValue(v)) => usize::try_from(*v)
                    .map(Some)
                    .map_err(|_| invalid(format!("{key} exceeds platform bounds"))),
                Some(Kind::IntValue(v)) if *v >= 0 => usize::try_from(*v)
                    .map(Some)
                    .map_err(|_| invalid(format!("{key} exceeds platform bounds"))),
                _ => Err(invalid(format!(
                    "preparation parameter {key} must be a nonnegative integer"
                ))),
            },
        }
    };
    let canonical_narrow = parse_optional_nonnegative("dp_ep_narrow_max_fleet_concurrency")?;
    let legacy_narrow = parse_optional_nonnegative("dp_ep_narrow_lanes")?;
    let (narrow_key, dp_ep_narrow_max_fleet_concurrency) = match (canonical_narrow, legacy_narrow) {
        (Some(canonical), Some(legacy)) if canonical != legacy => {
            return Err(invalid(format!(
                "preparation parameters dp_ep_narrow_max_fleet_concurrency ({canonical}) and dp_ep_narrow_lanes ({legacy}) disagree"
            )));
        }
        (Some(canonical), _) => ("dp_ep_narrow_max_fleet_concurrency", canonical),
        (None, Some(legacy)) => ("dp_ep_narrow_lanes", legacy),
        (None, None) => ("dp_ep_narrow_max_fleet_concurrency", 0),
    };
    let ep_hetero_recv_tokens = parse_optional_nonnegative("ep_hetero_recv_tokens")?.unwrap_or(0);
    let ep_max_local_tokens_param = parse_optional_nonnegative("ep_max_local_tokens")?;
    if !dp_ep {
        if dp_ep_narrow_max_fleet_concurrency > 0 {
            return Err(invalid(format!(
                "preparation parameter {narrow_key} requires dp_ep = true"
            )));
        }
        if ep_ping_pong {
            return Err(invalid(
                "preparation parameter ep_ping_pong requires dp_ep = true",
            ));
        }
        return Ok(crate::model::ParallelismContract::Tp);
    }
    let ep_max_local_tokens = match ep_max_local_tokens_param {
        Some(v) if v > 0 => v,
        _ if ep_ping_pong => DEFAULT_EP_PING_PONG_MAX_LOCAL_TOKENS,
        _ => 0,
    };
    let contract = crate::model::ParallelismContract::DpEp {
        world_size,
        ep_hetero_recv_tokens,
        ep_max_local_tokens,
        dp_ep_narrow_max_fleet_concurrency,
    };
    contract.validate()?;
    Ok(contract)
}

/// Fleet concurrency (`per_rank * world_size`) declared by a DP-EP preparation manifest.
///
/// Returns `Ok(None)` when `preparation` or its `max_concurrency` parameter is absent so older
/// manifests without a recorded concurrency continue to use bare `<platform>-dp<N>ep<N>` cache
/// labels. Fails closed on malformed, non-positive, wrong-scope, duplicated, or overflowing values.
pub fn dp_ep_fleet_concurrency_from_preparation(
    preparation: Option<&wire::PreparationManifest>,
    world_size: u32,
) -> Result<Option<u64>> {
    use wire::preparation_value::Value as Kind;
    if world_size < 2 {
        return Err(invalid("dp_ep fleet concurrency requires at least two ranks"));
    }
    let Some(manifest) = preparation else {
        return Ok(None);
    };
    let Some(param) = find_deployment_parameter(manifest, "max_concurrency")? else {
        return Ok(None);
    };
    let per_rank = match param.value.as_ref().and_then(|v| v.value.as_ref()) {
        Some(Kind::IntValue(v)) if *v > 0 => *v as u64,
        Some(Kind::UintValue(v)) if *v > 0 => *v,
        _ => {
            return Err(invalid(
                "preparation parameter max_concurrency must be a positive integer",
            ));
        }
    };
    per_rank
        .checked_mul(u64::from(world_size))
        .map(Some)
        .ok_or_else(|| invalid("dp_ep fleet concurrency overflows u64"))
}

fn same_provenance(a: &wire::PreparationManifest, b: &wire::PreparationManifest) -> bool {
    a.recipe == b.recipe
        && a.checkpoint_repository == b.checkpoint_repository
        && a.checkpoint_revision == b.checkpoint_revision
        && a.local_checkpoint == b.local_checkpoint
}

fn scope_slice(
    manifest: &wire::PreparationManifest,
    include: impl Fn(i32) -> bool,
) -> Vec<(&str, i32, Option<&wire::PreparationValue>)> {
    manifest
        .parameters
        .iter()
        .filter(|parameter| include(parameter.scope))
        .map(|parameter| {
            (
                parameter.key.as_str(),
                parameter.scope,
                parameter.value.as_ref(),
            )
        })
        .collect()
}

fn same_dp_ep_mode(a: &wire::PreparationManifest, b: &wire::PreparationManifest) -> bool {
    matches!((dp_ep_flag(a), dp_ep_flag(b)), (Ok(x), Ok(y)) if x == y)
}

/// Return whether two parsed parallelism contracts may coexist in one combined
/// core: tensor-parallel deployments may mix sizes, while DP-EP deployments
/// must all use DP-EP with the same world size.
pub fn parallelism_compatible_for_combine(
    a: crate::model::ParallelismContract,
    b: crate::model::ParallelismContract,
) -> bool {
    use crate::model::ParallelismContract::{DpEp, Tp};
    match (a, b) {
        (Tp, Tp) => true,
        (DpEp { world_size: wa, .. }, DpEp { world_size: wb, .. }) => wa == wb,
        _ => false,
    }
}

/// Compare two resolved preparation manifests for multi-deployment combination.
///
/// Provenance (`recipe`, checkpoint repository/revision, and local-checkpoint flag),
/// all non-deployment-scoped parameters (`combine`, `target_weight`, and
/// `draft_weight`), and the `DEPLOYMENT`-scoped `dp_ep` mode must agree (malformed
/// `dp_ep` parameters fail closed as incompatible). Preparer `source_identity`,
/// `reproduction_args`, and other `deployment`-scoped parameters may differ
/// between combined deployments.
pub fn compatible_for_combine(
    a: Option<&wire::PreparationManifest>,
    b: Option<&wire::PreparationManifest>,
) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return a.is_none() && b.is_none();
    };
    let deployment = wire::PreparationParameterScope::Deployment as i32;
    same_provenance(a, b)
        && same_dp_ep_mode(a, b)
        && scope_slice(a, |scope| scope != deployment)
            == scope_slice(b, |scope| scope != deployment)
}

/// Compare a cached deployment's preparation manifest against the current export's
/// preparation manifest for `--reuse-weights`.
///
/// Provenance, the `DEPLOYMENT`-scoped `dp_ep` mode (failing closed when malformed),
/// and `target_weight`-scoped parameters must agree. `draft_weight`-scoped
/// parameters must agree whenever the current export declares any draft-weight
/// parameter; target-only exports (for example `--no-mtp`) omit draft-weight
/// parameters and can reuse target weights from a cached core that also has a draft.
pub fn compatible_for_weight_reuse(
    previous: &wire::PreparationManifest,
    expected: &wire::PreparationManifest,
) -> bool {
    if !same_provenance(previous, expected) || !same_dp_ep_mode(previous, expected) {
        return false;
    }
    let target = wire::PreparationParameterScope::TargetWeight as i32;
    if scope_slice(previous, |scope| scope == target)
        != scope_slice(expected, |scope| scope == target)
    {
        return false;
    }
    let draft = wire::PreparationParameterScope::DraftWeight as i32;
    let expected_draft = scope_slice(expected, |scope| scope == draft);
    expected_draft.is_empty()
        || scope_slice(previous, |scope| scope == draft) == expected_draft
}

/// Render a `PreparationManifest` into a structured JSON object for `flare inspect`.
/// Never fails on unfamiliar versions or scopes.
pub(crate) fn preparation_json(manifest: &wire::PreparationManifest) -> Value {
    json!({
        "version": manifest.version,
        "recipe": manifest.recipe,
        "source_identity": manifest.source_identity,
        "checkpoint_repository": manifest.checkpoint_repository,
        "checkpoint_revision": manifest.checkpoint_revision,
        "local_checkpoint": manifest.local_checkpoint,
        "reproduction_args": manifest.reproduction_args,
        "parameters": manifest
            .parameters
            .iter()
            .map(|parameter| {
                let scope = match wire::PreparationParameterScope::try_from(parameter.scope) {
                    Ok(wire::PreparationParameterScope::Deployment) => "deployment",
                    Ok(wire::PreparationParameterScope::Combine) => "combine",
                    Ok(wire::PreparationParameterScope::TargetWeight) => "target_weight",
                    Ok(wire::PreparationParameterScope::DraftWeight) => "draft_weight",
                    Ok(wire::PreparationParameterScope::Unspecified) | Err(_) => "unspecified",
                };
                json!({
                    "key": parameter.key,
                    "scope": scope,
                    "value": parameter
                        .value
                        .as_ref()
                        .map(preparation_value_json)
                        .unwrap_or(Value::Null),
                })
            })
            .collect::<Vec<_>>(),
    })
}

fn preparation_value_json(value: &wire::PreparationValue) -> Value {
    use wire::preparation_value::Value as Kind;
    match value.value.as_ref() {
        Some(Kind::BoolValue(value)) => Value::Bool(*value),
        Some(Kind::IntValue(value)) => json!(*value),
        Some(Kind::UintValue(value)) => json!(*value),
        Some(Kind::FloatValue(value)) => serde_json::Number::from_f64(*value)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        Some(Kind::StringValue(value)) => Value::String(value.clone()),
        Some(Kind::ListValue(list)) => {
            Value::Array(list.values.iter().map(preparation_value_json).collect())
        }
        None => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    fn param(
        key: &str,
        scope: wire::PreparationParameterScope,
        value: wire::PreparationValue,
    ) -> wire::PreparationParameter {
        wire::PreparationParameter {
            key: key.into(),
            scope: scope as i32,
            value: Some(value),
        }
    }

    fn base_manifest() -> wire::PreparationManifest {
        wire::PreparationManifest {
            version: PREPARATION_MANIFEST_VERSION,
            recipe: "fixture".into(),
            source_identity: "rev-a".into(),
            checkpoint_repository: "owner/model".into(),
            checkpoint_revision: "abc123".into(),
            local_checkpoint: false,
            reproduction_args: vec!["ignition".into(), "export".into(), "owner/model@abc123".into()],
            parameters: vec![
                param(
                    "language_model_only",
                    wire::PreparationParameterScope::Combine,
                    param_bool(false),
                ),
                param(
                    "max_concurrency",
                    wire::PreparationParameterScope::Deployment,
                    wire::PreparationValue {
                        value: Some(wire::preparation_value::Value::UintValue(8)),
                    },
                ),
                param(
                    "mla_compute_mode",
                    wire::PreparationParameterScope::Combine,
                    param_string("auto"),
                ),
                param(
                    "online_mxfp8",
                    wire::PreparationParameterScope::TargetWeight,
                    param_bool(true),
                ),
                param(
                    "online_mxfp8_scope",
                    wire::PreparationParameterScope::TargetWeight,
                    param_string("all"),
                ),
            ],
        }
    }

    #[test]
    fn validation_accepts_sorted_typed_parameters_and_rejects_malformed_inputs() {
        let valid = base_manifest();
        validate_preparation_manifest(&valid).unwrap();

        let encoded = valid.encode_to_vec();
        let decoded = wire::PreparationManifest::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, valid);
        validate_preparation_manifest(&decoded).unwrap();

        let mut bad_version = valid.clone();
        bad_version.version = 2;
        assert!(validate_preparation_manifest(&bad_version).is_err());

        let mut unsorted = valid.clone();
        unsorted.parameters.swap(0, 1);
        assert!(validate_preparation_manifest(&unsorted).is_err());

        let mut duplicate = valid.clone();
        duplicate.parameters.push(duplicate.parameters.last().unwrap().clone());
        assert!(validate_preparation_manifest(&duplicate).is_err());

        let mut unspecified_scope = valid.clone();
        unspecified_scope.parameters[0].scope =
            wire::PreparationParameterScope::Unspecified as i32;
        assert!(validate_preparation_manifest(&unspecified_scope).is_err());

        let mut missing_value = valid.clone();
        missing_value.parameters[0].value = None;
        assert!(validate_preparation_manifest(&missing_value).is_err());

        let mut nan_float = valid.clone();
        nan_float.parameters[0].value = Some(wire::PreparationValue {
            value: Some(wire::preparation_value::Value::FloatValue(f64::NAN)),
        });
        assert!(validate_preparation_manifest(&nan_float).is_err());

        let mut empty_arg = valid.clone();
        empty_arg.reproduction_args.push(String::new());
        assert!(validate_preparation_manifest(&empty_arg).is_err());
    }

    #[test]
    fn scope_compatibility_ignores_deployment_params_and_distinguishes_draft_reuse() {
        let mut first = base_manifest();
        first.parameters.push(param(
            "speculation.draft_body_quantization",
            wire::PreparationParameterScope::DraftWeight,
            param_string("mxfp8"),
        ));
        first.parameters.push(param(
            "speculation.has_draft",
            wire::PreparationParameterScope::DraftWeight,
            param_bool(true),
        ));
        validate_preparation_manifest(&first).unwrap();

        let mut second = first.clone();
        second.source_identity = "rev-b".into();
        second.reproduction_args.push("--row-shard-prefill".into());
        // Adding a new deployment-only Ignition parameter does not break combine or reuse.
        second.parameters.push(param(
            "z_future_ignition_flag",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        validate_preparation_manifest(&second).unwrap();
        assert!(compatible_for_combine(Some(&first), Some(&second)));
        assert!(compatible_for_weight_reuse(&first, &second));

        // Changing a target-weight parameter rejects both combine and reuse.
        let mut changed_target = first.clone();
        changed_target
            .parameters
            .iter_mut()
            .find(|p| p.key == "online_mxfp8_scope")
            .unwrap()
            .value = Some(param_string("kda-input"));
        assert!(!compatible_for_combine(Some(&first), Some(&changed_target)));
        assert!(!compatible_for_weight_reuse(&first, &changed_target));

        // Changing a combine-only parameter rejects combine while preserving target weight reuse.
        let mut changed_combine = first.clone();
        changed_combine
            .parameters
            .iter_mut()
            .find(|p| p.key == "language_model_only")
            .unwrap()
            .value = Some(param_bool(true));
        assert!(!compatible_for_combine(Some(&first), Some(&changed_combine)));
        assert!(compatible_for_weight_reuse(&first, &changed_combine));

        // Target-only export (--no-mtp) can reuse target weights from a draft-bearing cache,
        // while a draft-bearing export cannot reuse from a target-only cache.
        let target_only = base_manifest();
        assert!(!compatible_for_combine(Some(&first), Some(&target_only)));
        assert!(compatible_for_weight_reuse(&first, &target_only));
        assert!(!compatible_for_weight_reuse(&target_only, &first));
    }

    #[test]
    #[allow(deprecated)]
    fn legacy_rebuild_projection_matches_equivalent_preparation_manifest() {
        let legacy = wire::RebuildManifest {
            version: 1,
            recipe: "fixture".into(),
            source_identity: "old-rev".into(),
            checkpoint_repository: "owner/model".into(),
            checkpoint_revision: "abc123".into(),
            online_mxfp8: true,
            online_mxfp8_scope: String::new(),
            mla_compute_mode: "auto".into(),
            speculation: Some(wire::RebuildSpeculation {
                method: "dflash2".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let projected = from_legacy_rebuild_manifest(&legacy);
        validate_preparation_manifest(&projected).unwrap();

        let mut modern = base_manifest();
        modern.parameters.push(param(
            "speculation.draft_body_quantization",
            wire::PreparationParameterScope::DraftWeight,
            param_string("mxfp8"),
        ));
        modern.parameters.push(param(
            "speculation.has_draft",
            wire::PreparationParameterScope::DraftWeight,
            param_bool(true),
        ));
        modern.parameters.push(param(
            "speculation.method",
            wire::PreparationParameterScope::DraftWeight,
            param_string("dflash2"),
        ));
        modern.parameters.push(param(
            "speculation.vocabulary_parallel_sampling",
            wire::PreparationParameterScope::Combine,
            param_bool(false),
        ));
        validate_preparation_manifest(&modern).unwrap();
        assert!(compatible_for_combine(Some(&projected), Some(&modern)));
        assert!(compatible_for_weight_reuse(&projected, &modern));
        assert!(compatible_for_weight_reuse(&modern, &projected));

        // Different drafter methods must fail both combine and draft weight reuse,
        // while target-only exports (--no-mtp) can still reuse target weights.
        let mut mtp = modern.clone();
        mtp.parameters
            .iter_mut()
            .find(|p| p.key == "speculation.method")
            .unwrap()
            .value = Some(param_string("mtp"));
        validate_preparation_manifest(&mtp).unwrap();
        assert!(!compatible_for_combine(Some(&modern), Some(&mtp)));
        assert!(!compatible_for_weight_reuse(&modern, &mtp));
        assert!(!compatible_for_combine(Some(&projected), Some(&mtp)));
        assert!(!compatible_for_weight_reuse(&projected, &mtp));

        let target_only = base_manifest();
        assert!(compatible_for_weight_reuse(&modern, &target_only));
        assert!(compatible_for_weight_reuse(&projected, &target_only));
    }

    #[test]
    fn parallelism_from_preparation_parses_dp_ep_and_rejects_malformed_parameters() {
        use crate::model::ParallelismContract;
        assert_eq!(
            parallelism_from_preparation(None, 4).unwrap(),
            ParallelismContract::Tp
        );
        let mut manifest = base_manifest();
        assert_eq!(
            parallelism_from_preparation(Some(&manifest), 4).unwrap(),
            ParallelismContract::Tp
        );

        manifest.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(false),
        ));
        assert_eq!(
            parallelism_from_preparation(Some(&manifest), 4).unwrap(),
            ParallelismContract::Tp
        );

        manifest.parameters.clear();
        manifest.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        manifest.parameters.push(param(
            "ep_hetero_recv_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(8192)),
            },
        ));
        let parsed = parallelism_from_preparation(Some(&manifest), 4).unwrap();
        assert_eq!(
            parsed,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            }
        );
        let serialized = serde_json::to_value(parsed).unwrap();
        assert!(
            serialized.get("ep_max_local_tokens").is_none(),
            "zero ep_max_local_tokens should be omitted for wire compatibility"
        );
        assert!(serialized.get("dp_ep_narrow_max_fleet_concurrency").is_none());
        let decoded: ParallelismContract = serde_json::from_value(serialized).unwrap();
        assert_eq!(decoded, parsed);

        let mut dual = manifest.clone();
        dual.parameters.insert(
            1,
            param(
                "dp_ep_narrow_max_fleet_concurrency",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::UintValue(32)),
                },
            ),
        );
        let parsed_dual = parallelism_from_preparation(Some(&dual), 4).unwrap();
        assert_eq!(
            parsed_dual,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 32,
            }
        );
        assert!(parsed_dual.is_dual_catalog());
        let serialized_dual = serde_json::to_value(parsed_dual).unwrap();
        assert_eq!(serialized_dual["dp_ep_narrow_max_fleet_concurrency"], 32);
        let decoded_dual: ParallelismContract = serde_json::from_value(serialized_dual).unwrap();
        assert_eq!(decoded_dual, parsed_dual);

        // Positive dp_ep_narrow_max_fleet_concurrency without dp_ep = true is rejected.
        let mut narrow_without_dp_ep = base_manifest();
        narrow_without_dp_ep.parameters.push(param(
            "dp_ep_narrow_max_fleet_concurrency",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(16)),
            },
        ));
        assert!(parallelism_from_preparation(Some(&narrow_without_dp_ep), 4).is_err());

        // Out-of-bounds dp_ep_narrow_max_fleet_concurrency (> REQUEST_LANES) or negative is rejected.
        let mut too_many_lanes = dual.clone();
        too_many_lanes.parameters[1].value = Some(wire::PreparationValue {
            value: Some(wire::preparation_value::Value::UintValue(
                crate::execution::REQUEST_LANES as u64 + 1,
            )),
        });
        assert!(parallelism_from_preparation(Some(&too_many_lanes), 4).is_err());

        let mut negative_lanes = dual.clone();
        negative_lanes.parameters[1].value = Some(wire::PreparationValue {
            value: Some(wire::preparation_value::Value::IntValue(-4)),
        });
        assert!(parallelism_from_preparation(Some(&negative_lanes), 4).is_err());

        manifest.parameters.push(param(
            "ep_max_local_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(2048)),
            },
        ));
        let parsed_strip = parallelism_from_preparation(Some(&manifest), 4).unwrap();
        assert_eq!(
            parsed_strip,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            }
        );
        let serialized_strip = serde_json::to_value(parsed_strip).unwrap();
        assert_eq!(serialized_strip["ep_max_local_tokens"], 2048);
        let decoded_strip: ParallelismContract = serde_json::from_value(serialized_strip).unwrap();
        assert_eq!(decoded_strip, parsed_strip);

        assert!(parallelism_from_preparation(Some(&manifest), 1).is_err());

        let mut bad_bool = base_manifest();
        bad_bool.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_string("true"),
        ));
        assert!(parallelism_from_preparation(Some(&bad_bool), 4).is_err());

        let mut bad_hetero = manifest.clone();
        bad_hetero.parameters[1].value = Some(wire::PreparationValue {
            value: Some(wire::preparation_value::Value::IntValue(-1)),
        });
        assert!(parallelism_from_preparation(Some(&bad_hetero), 4).is_err());

        let mut missing_dp_ep_value = base_manifest();
        missing_dp_ep_value.parameters.push(wire::PreparationParameter {
            key: "dp_ep".into(),
            scope: wire::PreparationParameterScope::Deployment as i32,
            value: None,
        });
        assert!(
            parallelism_from_preparation(Some(&missing_dp_ep_value), 4).is_err(),
            "present dp_ep key with value: None must fail instead of defaulting to Tp"
        );

        let mut empty_dp_ep_value = base_manifest();
        empty_dp_ep_value.parameters.push(wire::PreparationParameter {
            key: "dp_ep".into(),
            scope: wire::PreparationParameterScope::Deployment as i32,
            value: Some(wire::PreparationValue { value: None }),
        });
        assert!(
            parallelism_from_preparation(Some(&empty_dp_ep_value), 4).is_err(),
            "present dp_ep key with empty PreparationValue must fail"
        );

        let mut missing_hetero_value = manifest.clone();
        missing_hetero_value.parameters[1].value = None;
        assert!(
            parallelism_from_preparation(Some(&missing_hetero_value), 4).is_err(),
            "present ep_hetero_recv_tokens key with value: None must fail"
        );

        let mut missing_strip_value = manifest.clone();
        missing_strip_value.parameters[2].value = None;
        assert!(
            parallelism_from_preparation(Some(&missing_strip_value), 4).is_err(),
            "present ep_max_local_tokens key with value: None must fail"
        );

        let mut bad_strip = manifest.clone();
        bad_strip.parameters[2].value = Some(wire::PreparationValue {
            value: Some(wire::preparation_value::Value::IntValue(-1)),
        });
        assert!(parallelism_from_preparation(Some(&bad_strip), 4).is_err());

        let mut bad_strip_type = manifest.clone();
        bad_strip_type.parameters[2].value = Some(param_string("2048"));
        assert!(parallelism_from_preparation(Some(&bad_strip_type), 4).is_err());

        // `ep_ping_pong = true` without explicit `ep_max_local_tokens` caps single-strip
        // eligibility to 2047 (< 2048 ping-pong strip split), while explicit
        // `ep_max_local_tokens > 0` takes precedence.
        let mut ping_pong = base_manifest();
        ping_pong.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        ping_pong.parameters.push(param(
            "ep_hetero_recv_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(8192)),
            },
        ));
        ping_pong.parameters.push(param(
            "ep_ping_pong",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        assert_eq!(
            parallelism_from_preparation(Some(&ping_pong), 4).unwrap(),
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: DEFAULT_EP_PING_PONG_MAX_LOCAL_TOKENS,
                dp_ep_narrow_max_fleet_concurrency: 0,
            }
        );

        let mut ping_pong_explicit = ping_pong.clone();
        ping_pong_explicit.parameters.push(param(
            "ep_max_local_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(1024)),
            },
        ));
        assert_eq!(
            parallelism_from_preparation(Some(&ping_pong_explicit), 4).unwrap(),
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 1024,
                dp_ep_narrow_max_fleet_concurrency: 0,
            }
        );

        let mut ping_pong_false = base_manifest();
        ping_pong_false.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        ping_pong_false.parameters.push(param(
            "ep_hetero_recv_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(8192)),
            },
        ));
        ping_pong_false.parameters.push(param(
            "ep_ping_pong",
            wire::PreparationParameterScope::Deployment,
            param_bool(false),
        ));
        assert_eq!(
            parallelism_from_preparation(Some(&ping_pong_false), 4).unwrap(),
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            }
        );

        let mut ping_pong_no_dp_ep = base_manifest();
        ping_pong_no_dp_ep.parameters.push(param(
            "ep_ping_pong",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        assert!(parallelism_from_preparation(Some(&ping_pong_no_dp_ep), 4).is_err());

        let mut ping_pong_bad_type = base_manifest();
        ping_pong_bad_type.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        ping_pong_bad_type.parameters.push(param(
            "ep_ping_pong",
            wire::PreparationParameterScope::Deployment,
            param_string("true"),
        ));
        assert!(parallelism_from_preparation(Some(&ping_pong_bad_type), 4).is_err());

        let mut ping_pong_bad_scope = base_manifest();
        ping_pong_bad_scope.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        ping_pong_bad_scope.parameters.push(param(
            "ep_ping_pong",
            wire::PreparationParameterScope::Combine,
            param_bool(true),
        ));
        assert!(parallelism_from_preparation(Some(&ping_pong_bad_scope), 4).is_err());
    }

    #[test]
    fn parallelism_contract_validation_matches_oracle_across_boundaries() {
        use crate::model::ParallelismContract;
        for world_size in [0usize, 1, 2, 3, 4, 8, 64, usize::MAX] {
            for hetero in [0usize, 1, 256, 8192, usize::MAX] {
                for strip in [0usize, 1, 2048, 4096, usize::MAX] {
                    for narrow in [0usize, 1, 32, crate::execution::REQUEST_LANES, crate::execution::REQUEST_LANES + 1] {
                        let c = ParallelismContract::DpEp {
                            world_size,
                            ep_hetero_recv_tokens: hetero,
                            ep_max_local_tokens: strip,
                            dp_ep_narrow_max_fleet_concurrency: narrow,
                        };
                        assert_eq!(
                            c.validate().is_ok(),
                            world_size >= 2 && narrow <= crate::execution::REQUEST_LANES
                        );
                        assert!(c.is_dp_ep());
                        assert_eq!(c.world_size(), world_size);
                        assert_eq!(c.is_dual_catalog(), narrow > 0);
                    }
                }
            }
        }
        assert!(ParallelismContract::Tp.validate().is_ok());
        assert!(!ParallelismContract::Tp.is_dp_ep());
        assert_eq!(ParallelismContract::Tp.world_size(), 1);

        // Exhaustive boundary check on signed/unsigned PreparationValue encodings.
        for world_size in [0usize, 1, 2, 4] {
            for dp_ep_val in [None, Some(false), Some(true)] {
                for int_val in [i64::MIN, -1, 0, 1, 4096, i64::MAX] {
                    let mut m = base_manifest();
                    if let Some(flag) = dp_ep_val {
                        m.parameters.push(param(
                            "dp_ep",
                            wire::PreparationParameterScope::Deployment,
                            wire::PreparationValue {
                                value: Some(wire::preparation_value::Value::BoolValue(flag)),
                            },
                        ));
                    }
                    m.parameters.push(param(
                        "ep_max_local_tokens",
                        wire::PreparationParameterScope::Deployment,
                        wire::PreparationValue {
                            value: Some(wire::preparation_value::Value::IntValue(int_val)),
                        },
                    ));
                    let res = parallelism_from_preparation(Some(&m), world_size);
                    match dp_ep_val {
                        None | Some(false) => {
                            if int_val >= 0 {
                                assert_eq!(res.unwrap(), ParallelismContract::Tp);
                            } else {
                                assert!(
                                    res.is_err(),
                                    "negative ep_max_local_tokens ({int_val}) must fail closed when dp_ep={dp_ep_val:?}"
                                );
                            }
                        }
                        Some(true) => {
                            let expected_ok = int_val >= 0 && world_size >= 2;
                            assert_eq!(res.is_ok(), expected_ok);
                            if let Ok(parsed) = res {
                                assert_eq!(
                                    parsed,
                                    ParallelismContract::DpEp {
                                        world_size,
                                        ep_hetero_recv_tokens: 0,
                                        ep_max_local_tokens: int_val as usize,
                                        dp_ep_narrow_max_fleet_concurrency: 0,
                                    }
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallelism_from_preparation_enforces_deployment_scope_and_validates_inactive_hetero() {
        for bad_scope in [
            wire::PreparationParameterScope::Unspecified,
            wire::PreparationParameterScope::TargetWeight,
            wire::PreparationParameterScope::DraftWeight,
            wire::PreparationParameterScope::Combine,
        ] {
            let mut bad_dp_ep = base_manifest();
            bad_dp_ep
                .parameters
                .push(param("dp_ep", bad_scope, param_bool(true)));
            let err = parallelism_from_preparation(Some(&bad_dp_ep), 4).unwrap_err();
            assert!(
                err.to_string().contains("DEPLOYMENT"),
                "dp_ep with scope {bad_scope:?} must fail with DEPLOYMENT error, got: {err}"
            );

            let mut bad_hetero = base_manifest();
            bad_hetero.parameters.push(param(
                "dp_ep",
                wire::PreparationParameterScope::Deployment,
                param_bool(true),
            ));
            bad_hetero.parameters.push(param(
                "ep_hetero_recv_tokens",
                bad_scope,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::UintValue(4096)),
                },
            ));
            let err = parallelism_from_preparation(Some(&bad_hetero), 4).unwrap_err();
            assert!(
                err.to_string().contains("DEPLOYMENT"),
                "ep_hetero_recv_tokens with scope {bad_scope:?} must fail with DEPLOYMENT error, got: {err}"
            );
        }

        // Duplicate dp_ep keys must fail closed even when the first entry is valid.
        let mut dup = base_manifest();
        dup.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(false),
        ));
        dup.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Combine,
            param_bool(true),
        ));
        assert!(
            parallelism_from_preparation(Some(&dup), 4).is_err(),
            "duplicate dp_ep parameter must fail closed"
        );

        // Malformed ep_hetero_recv_tokens must fail closed even when dp_ep is absent or false.
        for dp_ep_entry in [None, Some(false)] {
            let mut manifest = base_manifest();
            if let Some(flag) = dp_ep_entry {
                manifest.parameters.push(param(
                    "dp_ep",
                    wire::PreparationParameterScope::Deployment,
                    param_bool(flag),
                ));
            }
            manifest.parameters.push(param(
                "ep_hetero_recv_tokens",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::IntValue(-5)),
                },
            ));
            assert!(
                parallelism_from_preparation(Some(&manifest), 4).is_err(),
                "negative ep_hetero_recv_tokens must fail closed when dp_ep={dp_ep_entry:?}"
            );

            manifest.parameters.last_mut().unwrap().scope =
                wire::PreparationParameterScope::Combine as i32;
            manifest.parameters.last_mut().unwrap().value = Some(wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(1024)),
            });
            assert!(
                parallelism_from_preparation(Some(&manifest), 4).is_err(),
                "non-DEPLOYMENT ep_hetero_recv_tokens must fail closed when dp_ep={dp_ep_entry:?}"
            );
        }

        // Valid DEPLOYMENT-scoped ep_hetero_recv_tokens with dp_ep = false remains Tp.
        let mut inactive_valid = base_manifest();
        inactive_valid.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(false),
        ));
        inactive_valid.parameters.push(param(
            "ep_hetero_recv_tokens",
            wire::PreparationParameterScope::Deployment,
            wire::PreparationValue {
                value: Some(wire::preparation_value::Value::UintValue(4096)),
            },
        ));
        assert_eq!(
            parallelism_from_preparation(Some(&inactive_valid), 4).unwrap(),
            crate::model::ParallelismContract::Tp
        );
    }

    #[test]
    fn parallelism_from_preparation_validates_inactive_ep_max_local_tokens() {
        for dp_ep_entry in [None, Some(false), Some(true)] {
            for bad_scope in [
                wire::PreparationParameterScope::Unspecified,
                wire::PreparationParameterScope::TargetWeight,
                wire::PreparationParameterScope::DraftWeight,
                wire::PreparationParameterScope::Combine,
            ] {
                let mut manifest = base_manifest();
                if let Some(flag) = dp_ep_entry {
                    manifest.parameters.push(param(
                        "dp_ep",
                        wire::PreparationParameterScope::Deployment,
                        param_bool(flag),
                    ));
                }
                manifest.parameters.push(param(
                    "ep_max_local_tokens",
                    bad_scope,
                    wire::PreparationValue {
                        value: Some(wire::preparation_value::Value::UintValue(4096)),
                    },
                ));
                let err = parallelism_from_preparation(Some(&manifest), 4).unwrap_err();
                assert!(
                    err.to_string().contains("DEPLOYMENT"),
                    "ep_max_local_tokens with scope {bad_scope:?} (dp_ep={dp_ep_entry:?}) must fail with DEPLOYMENT error, got: {err}"
                );
            }

            let mut dup = base_manifest();
            if let Some(flag) = dp_ep_entry {
                dup.parameters.push(param(
                    "dp_ep",
                    wire::PreparationParameterScope::Deployment,
                    param_bool(flag),
                ));
            }
            dup.parameters.push(param(
                "ep_max_local_tokens",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::UintValue(4096)),
                },
            ));
            dup.parameters.push(param(
                "ep_max_local_tokens",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::UintValue(4096)),
                },
            ));
            assert!(
                parallelism_from_preparation(Some(&dup), 4).is_err(),
                "duplicate ep_max_local_tokens must fail closed when dp_ep={dp_ep_entry:?}"
            );
        }

        for dp_ep_entry in [None, Some(false)] {
            for bad_value in [
                wire::PreparationValue { value: None },
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::IntValue(-5)),
                },
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::StringValue("4096".into())),
                },
                param_bool(true),
            ] {
                let mut manifest = base_manifest();
                if let Some(flag) = dp_ep_entry {
                    manifest.parameters.push(param(
                        "dp_ep",
                        wire::PreparationParameterScope::Deployment,
                        param_bool(flag),
                    ));
                }
                manifest.parameters.push(param(
                    "ep_max_local_tokens",
                    wire::PreparationParameterScope::Deployment,
                    bad_value.clone(),
                ));
                assert!(
                    parallelism_from_preparation(Some(&manifest), 4).is_err(),
                    "malformed ep_max_local_tokens {bad_value:?} must fail closed when dp_ep={dp_ep_entry:?}"
                );
            }

            for valid in [0u64, 4096] {
                let mut manifest = base_manifest();
                if let Some(flag) = dp_ep_entry {
                    manifest.parameters.push(param(
                        "dp_ep",
                        wire::PreparationParameterScope::Deployment,
                        param_bool(flag),
                    ));
                }
                manifest.parameters.push(param(
                    "ep_max_local_tokens",
                    wire::PreparationParameterScope::Deployment,
                    wire::PreparationValue {
                        value: Some(wire::preparation_value::Value::UintValue(valid)),
                    },
                ));
                assert_eq!(
                    parallelism_from_preparation(Some(&manifest), 4).unwrap(),
                    crate::model::ParallelismContract::Tp
                );
            }
        }
    }

    #[test]
    fn compatibility_isolates_dp_ep_from_tp_and_malformed_flags() {
        let tp = base_manifest();
        let mut tp_explicit = base_manifest();
        tp_explicit.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(false),
        ));
        let mut dp_ep = base_manifest();
        dp_ep.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Deployment,
            param_bool(true),
        ));
        let mut malformed = base_manifest();
        malformed.parameters.push(param(
            "dp_ep",
            wire::PreparationParameterScope::Combine,
            param_bool(true),
        ));

        assert!(compatible_for_combine(Some(&tp), Some(&tp_explicit)));
        assert!(compatible_for_weight_reuse(&tp, &tp_explicit));
        assert!(compatible_for_combine(Some(&dp_ep), Some(&dp_ep)));
        assert!(compatible_for_weight_reuse(&dp_ep, &dp_ep));
        assert!(!compatible_for_combine(Some(&tp), Some(&dp_ep)));
        assert!(!compatible_for_combine(Some(&dp_ep), Some(&tp)));
        assert!(!compatible_for_weight_reuse(&tp, &dp_ep));
        assert!(!compatible_for_weight_reuse(&dp_ep, &tp));
        assert!(!compatible_for_combine(Some(&malformed), Some(&malformed)));
        assert!(!compatible_for_weight_reuse(&malformed, &malformed));
    }

    #[test]
    fn validation_accepts_large_reproduction_args_and_list_parameters_within_budget() {
        let entries: Vec<String> = (0..512)
            .map(|i| format!("narrow-packed-speculative24x8-drafts7-tokens{i:04}"))
            .collect();
        let joined = entries.join(",");
        assert!(joined.len() > MAX_STRING_BYTES);
        assert!(entries.len() > 256);

        let mut manifest = base_manifest();
        manifest.reproduction_args.push("--deployment-items".into());
        manifest.reproduction_args.push(joined);
        manifest.parameters.insert(
            0,
            param(
                "deployment_items",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::ListValue(
                        wire::PreparationValueList {
                            values: entries.into_iter().map(param_string).collect(),
                        },
                    )),
                },
            ),
        );
        validate_preparation_manifest(&manifest).unwrap();
        let decoded =
            wire::PreparationManifest::decode(manifest.encode_to_vec().as_slice()).unwrap();
        validate_preparation_manifest(&decoded).unwrap();
    }

    #[test]
    fn validation_rejects_control_chars_and_excessive_reproduction_args_or_lists() {
        let mut with_control = base_manifest();
        with_control.reproduction_args.push("init1\nprefill1024".into());
        let err = validate_preparation_manifest(&with_control).unwrap_err();
        assert!(err.to_string().contains("reproduction_args entry"), "{err}");
        assert!(err.to_string().contains("control character"), "{err}");

        let mut oversized_arg = base_manifest();
        oversized_arg
            .reproduction_args
            .push("g".repeat(MAX_REPRODUCTION_ARG_BYTES + 1));
        let err = validate_preparation_manifest(&oversized_arg).unwrap_err();
        assert!(err.to_string().contains("reproduction_args entry"), "{err}");
        assert!(err.to_string().contains("exceeds maximum"), "{err}");

        let mut oversized_total = base_manifest();
        let chunk = "g".repeat(MAX_REPRODUCTION_ARG_BYTES);
        for _ in 0..=(MAX_REPRODUCTION_ARGS_BYTES / MAX_REPRODUCTION_ARG_BYTES) {
            oversized_total.reproduction_args.push(chunk.clone());
        }
        let err = validate_preparation_manifest(&oversized_total).unwrap_err();
        assert!(
            err.to_string().contains("reproduction_args total length"),
            "{err}"
        );

        let mut oversized_list = base_manifest();
        oversized_list.parameters.insert(
            0,
            param(
                "deployment_items",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::ListValue(
                        wire::PreparationValueList {
                            values: vec![param_string("g"); MAX_LIST_VALUES + 1],
                        },
                    )),
                },
            ),
        );
        let err = validate_preparation_manifest(&oversized_list).unwrap_err();
        assert!(err.to_string().contains("exceeds maximum length"), "{err}");

        let mut over_budget = base_manifest();
        let half = MAX_TOTAL_LIST_VALUES / 2 + 1;
        over_budget.parameters.insert(
            0,
            param(
                "deployment_items_a",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::ListValue(
                        wire::PreparationValueList {
                            values: vec![param_string("a"); half],
                        },
                    )),
                },
            ),
        );
        over_budget.parameters.insert(
            1,
            param(
                "deployment_items_b",
                wire::PreparationParameterScope::Deployment,
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::ListValue(
                        wire::PreparationValueList {
                            values: vec![param_string("b"); half],
                        },
                    )),
                },
            ),
        );
        let err = validate_preparation_manifest(&over_budget).unwrap_err();
        assert!(err.to_string().contains("manifest budget"), "{err}");
    }

    #[test]
    fn parallelism_from_preparation_accepts_canonical_and_legacy_narrow_keys_and_rejects_conflicts() {
        use crate::model::ParallelismContract;
        let uint = |v: u64| wire::PreparationValue {
            value: Some(wire::preparation_value::Value::UintValue(v)),
        };
        let manifest_with = |entries: &[(&str, wire::PreparationValue)]| {
            let mut m = base_manifest();
            for (k, v) in entries {
                m.parameters
                    .push(param(k, wire::PreparationParameterScope::Deployment, v.clone()));
            }
            m
        };

        // Canonical key parses into dual-catalog DP-EP and emits the canonical JSON field name.
        let canonical = manifest_with(&[
            ("dp_ep", param_bool(true)),
            ("dp_ep_narrow_max_fleet_concurrency", uint(32)),
        ]);
        let parsed_canonical = parallelism_from_preparation(Some(&canonical), 4).unwrap();
        assert!(parsed_canonical.is_dual_catalog());
        let json_canonical = serde_json::to_value(parsed_canonical).unwrap();
        assert_eq!(json_canonical["dp_ep_narrow_max_fleet_concurrency"], 32);
        assert!(json_canonical.get("dp_ep_narrow_lanes").is_none());

        // Compatibility key parses identically and normalizes serialized output to the canonical name.
        let legacy = manifest_with(&[
            ("dp_ep", param_bool(true)),
            ("dp_ep_narrow_lanes", uint(32)),
        ]);
        let parsed_legacy = parallelism_from_preparation(Some(&legacy), 4).unwrap();
        assert_eq!(parsed_legacy, parsed_canonical);
        let json_legacy = serde_json::to_value(parsed_legacy).unwrap();
        assert_eq!(json_legacy["dp_ep_narrow_max_fleet_concurrency"], 32);
        assert!(json_legacy.get("dp_ep_narrow_lanes").is_none());

        // Both keys present with matching values parse identically.
        let both_equal = manifest_with(&[
            ("dp_ep", param_bool(true)),
            ("dp_ep_narrow_lanes", uint(32)),
            ("dp_ep_narrow_max_fleet_concurrency", uint(32)),
        ]);
        assert_eq!(
            parallelism_from_preparation(Some(&both_equal), 4).unwrap(),
            parsed_canonical
        );

        // Both keys present with conflicting values fail closed (with and without dp_ep = true).
        for dp_ep_flag in [true, false] {
            let conflict = manifest_with(&[
                ("dp_ep", param_bool(dp_ep_flag)),
                ("dp_ep_narrow_lanes", uint(16)),
                ("dp_ep_narrow_max_fleet_concurrency", uint(32)),
            ]);
            let err = parallelism_from_preparation(Some(&conflict), 4).unwrap_err();
            assert!(err.to_string().contains("disagree"), "{err}");
        }

        // Malformed compatibility key is still rejected when the canonical key is valid.
        let mut malformed_legacy = manifest_with(&[
            ("dp_ep", param_bool(true)),
            ("dp_ep_narrow_max_fleet_concurrency", uint(32)),
        ]);
        malformed_legacy.parameters.push(wire::PreparationParameter {
            key: "dp_ep_narrow_lanes".into(),
            scope: wire::PreparationParameterScope::Deployment as i32,
            value: None,
        });
        assert!(parallelism_from_preparation(Some(&malformed_legacy), 4).is_err());

        // Malformed canonical key is rejected regardless of dp_ep flag.
        let bad_canonical = manifest_with(&[
            ("dp_ep", param_bool(false)),
            (
                "dp_ep_narrow_max_fleet_concurrency",
                wire::PreparationValue {
                    value: Some(wire::preparation_value::Value::IntValue(-1)),
                },
            ),
        ]);
        assert!(parallelism_from_preparation(Some(&bad_canonical), 4).is_err());

        // Positive canonical key without dp_ep = true fails closed naming the canonical key.
        let canonical_without_dp_ep =
            manifest_with(&[("dp_ep_narrow_max_fleet_concurrency", uint(16))]);
        let err = parallelism_from_preparation(Some(&canonical_without_dp_ep), 4).unwrap_err();
        assert!(
            err.to_string()
                .contains("dp_ep_narrow_max_fleet_concurrency requires dp_ep = true"),
            "{err}"
        );
        let legacy_without_dp_ep = manifest_with(&[("dp_ep_narrow_lanes", uint(16))]);
        let err = parallelism_from_preparation(Some(&legacy_without_dp_ep), 4).unwrap_err();
        assert!(
            err.to_string()
                .contains("dp_ep_narrow_lanes requires dp_ep = true"),
            "{err}"
        );

        // JSON deserialization accepts either field name, omits when zero, and rejects duplicates or unknown fields.
        let from_legacy_json: ParallelismContract = serde_json::from_value(serde_json::json!({
            "mode": "dp_ep",
            "world_size": 4,
            "dp_ep_narrow_lanes": 32,
        }))
        .unwrap();
        assert_eq!(from_legacy_json, parsed_canonical);
        let duplicate_json = serde_json::from_value::<ParallelismContract>(serde_json::json!({
            "mode": "dp_ep",
            "world_size": 4,
            "dp_ep_narrow_lanes": 32,
            "dp_ep_narrow_max_fleet_concurrency": 32,
        }));
        assert!(duplicate_json.is_err());
        let unknown_json = serde_json::from_value::<ParallelismContract>(serde_json::json!({
            "mode": "dp_ep",
            "world_size": 4,
            "dp_ep_narrow_unknown": 32,
        }));
        assert!(unknown_json.is_err());
    }

    #[test]
    fn dp_ep_fleet_concurrency_from_preparation_scales_and_fails_closed() {
        let param = |key: &str, scope: i32, value: wire::preparation_value::Value| {
            wire::PreparationParameter {
                key: key.into(),
                scope,
                value: Some(wire::PreparationValue { value: Some(value) }),
            }
        };
        let dep = wire::PreparationParameterScope::Deployment as i32;
        let prep = |params: Vec<wire::PreparationParameter>| wire::PreparationManifest {
            version: PREPARATION_MANIFEST_VERSION,
            parameters: params,
            ..Default::default()
        };

        assert_eq!(dp_ep_fleet_concurrency_from_preparation(None, 4).unwrap(), None);
        assert_eq!(
            dp_ep_fleet_concurrency_from_preparation(Some(&prep(vec![])), 4).unwrap(),
            None
        );

        let c512 = prep(vec![param(
            "max_concurrency",
            dep,
            wire::preparation_value::Value::IntValue(128),
        )]);
        assert_eq!(
            dp_ep_fleet_concurrency_from_preparation(Some(&c512), 4).unwrap(),
            Some(512)
        );

        let c1024 = prep(vec![param(
            "max_concurrency",
            dep,
            wire::preparation_value::Value::UintValue(256),
        )]);
        assert_eq!(
            dp_ep_fleet_concurrency_from_preparation(Some(&c1024), 4).unwrap(),
            Some(1024)
        );

        // Single-rank, zero/negative, wrong type, wrong scope, duplicate, and overflow all fail closed.
        assert!(dp_ep_fleet_concurrency_from_preparation(Some(&c512), 1).is_err());
        for bad in [
            prep(vec![param(
                "max_concurrency",
                dep,
                wire::preparation_value::Value::IntValue(0),
            )]),
            prep(vec![param(
                "max_concurrency",
                dep,
                wire::preparation_value::Value::IntValue(-4),
            )]),
            prep(vec![param(
                "max_concurrency",
                dep,
                wire::preparation_value::Value::UintValue(0),
            )]),
            prep(vec![param(
                "max_concurrency",
                dep,
                wire::preparation_value::Value::StringValue("128".into()),
            )]),
            prep(vec![param(
                "max_concurrency",
                wire::PreparationParameterScope::Unspecified as i32,
                wire::preparation_value::Value::IntValue(128),
            )]),
            prep(vec![
                param(
                    "max_concurrency",
                    dep,
                    wire::preparation_value::Value::IntValue(128),
                ),
                param(
                    "max_concurrency",
                    dep,
                    wire::preparation_value::Value::IntValue(128),
                ),
            ]),
            prep(vec![param(
                "max_concurrency",
                dep,
                wire::preparation_value::Value::UintValue(u64::MAX),
            )]),
        ] {
            assert!(
                dp_ep_fleet_concurrency_from_preparation(Some(&bad), 4).is_err(),
                "expected error for malformed max_concurrency manifest"
            );
        }
    }
}

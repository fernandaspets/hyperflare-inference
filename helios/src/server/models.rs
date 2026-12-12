/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Model discovery uses the same effective configuration as request admission.

use crate::model::ModelConfig;
use axum::{
    Json, Router,
    extract::{Path, State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

struct ModelCatalog {
    card: Value,
    names: HashSet<String>,
    ollama_model: Value,
    ollama_info: Value,
}

pub(super) fn response_name<'a>(model: &'a ModelConfig, served_names: &'a [String]) -> &'a str {
    served_names
        .iter()
        .find(|name| !name.is_empty())
        .map(String::as_str)
        .unwrap_or(&model.model_id)
}

impl ModelCatalog {
    fn new(
        model: &ModelConfig,
        served_names: &[String],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let id = response_name(model, served_names);
        let names = std::iter::once(&model.model_id)
            .chain(served_names)
            .filter(|name| !name.is_empty())
            .cloned()
            .collect();
        // One card represents the loaded model; its other names only resolve lookups.
        // Bootstrap validated these capacities before serving; a text-only core has none.
        let limits = model
            .contract
            .vision
            .enabled()
            .then(|| {
                super::config::image_limits(
                    &model.contract.vision,
                    model.limits.max_sequence_tokens,
                )
                .ok()
            })
            .flatten();
        let core_parameters: Vec<_> = model
            .contract
            .core_parameters
            .iter()
            .map(|parameter| {
                let range = parameter.range.map(|range| {
                    crate::model::contract::CoreParameterRange {
                        min: crate::model::contract::canonical_core_parameter(range.min),
                        max: crate::model::contract::canonical_core_parameter(range.max),
                    }
                });
                json!({
                    "name": &parameter.name,
                    "default": crate::model::contract::canonical_core_parameter(parameter.default_value),
                    "range": range,
                })
            })
            .collect();
        let (max_concurrency, max_concurrency_per_rank) = match model.parallelism {
            crate::model::ParallelismContract::DpEp { world_size, .. } => (
                model.limits.max_active.saturating_mul(world_size),
                Some(model.limits.max_active),
            ),
            crate::model::ParallelismContract::Tp => (model.limits.max_active, None),
        };
        let mut flare_fields = serde_json::Map::new();
        flare_fields.insert("vocab_size".into(), json!(model.contract.vocabulary));
        flare_fields.insert("max_top_logprobs".into(), json!(model.max_top_logprobs));
        flare_fields.insert("max_concurrency".into(), json!(max_concurrency));
        if let Some(per_rank) = max_concurrency_per_rank {
            flare_fields.insert("max_concurrency_per_rank".into(), json!(per_rank));
        }
        flare_fields.insert("prefill_chunk_size".into(), json!(model.limits.prefill_chunk_size));
        flare_fields.insert("default_max_tokens".into(), json!(model.max_new_tokens));
        flare_fields.insert("sampling_defaults".into(), json!(model.sampling_defaults));
        flare_fields.insert("thinking_token_budget".into(), json!(thinking_token_budget));
        flare_fields.insert("sampling_ranges".into(), json!(model.sampling_ranges));
        flare_fields.insert("core_parameters".into(), json!(core_parameters));
        flare_fields.insert(
            "max_images_per_prompt".into(),
            json!(limits.map_or(0, |l| l.max_images)),
        );
        flare_fields.insert(
            "max_image_tokens_per_prompt".into(),
            json!(limits.map_or(0, |l| l.max_image_tokens_per_prompt())),
        );
        flare_fields.insert(
            "image_feature_window_tokens".into(),
            json!(model.contract.vision.features_per_request),
        );
        flare_fields.insert(
            "max_image_tokens_per_image".into(),
            json!(limits.map_or(0, |l| l.max_image_tokens_per_image())),
        );
        flare_fields.insert(
            "max_image_pixels".into(),
            json!(limits.map_or(0, |l| l.max_input_pixels)),
        );
        flare_fields.insert(
            "max_image_bytes".into(),
            json!(limits.map_or(0, |l| l.max_encoded_bytes)),
        );
        flare_fields.insert(
            "input_modalities".into(),
            json!(if model.contract.vision.enabled() {
                vec!["text", "image"]
            } else {
                vec!["text"]
            }),
        );
        flare_fields.insert("output_modalities".into(), json!(["text"]));
        // Match vLLM's ModelCard / ModelPermission wire fields while
        // advertising only features supported by this server.
        let card = json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "local",
            "root": model.model_id,
            "parent": null,
            "max_model_len": model.limits.max_sequence_tokens,
            "permission": [{
                "id": format!("modelperm-{created}-0"),
                "object": "model_permission",
                "created": created,
                "allow_create_engine": false,
                "allow_sampling": true,
                "allow_logprobs": model.max_top_logprobs != 0,
                "allow_search_indices": false,
                "allow_view": true,
                "allow_fine_tuning": false,
                "organization": "*",
                "group": null,
                "is_blocking": false,
            }],
            "flare": Value::Object(flare_fields),
        });
        let mut capabilities = vec!["completion"];
        if model.contract.vision.enabled() {
            capabilities.push("vision");
        }
        if model.contract.frontend.tools.is_some() {
            capabilities.push("tools");
        }
        if model.contract.frontend.reasoning.is_some() {
            capabilities.push("thinking");
        }
        let details = json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        });
        let ollama_info = json!({
            "details": details,
            "capabilities": capabilities,
            "model_info": {
                "general.name": id,
                "flare.context_length": model.limits.max_sequence_tokens,
                "flare.vocab_size": model.contract.vocabulary,
            },
        });
        // Discovery clients cache /api/show by digest, including across server restarts.
        let mut digest = Sha256::new();
        digest.update(model.identity);
        digest.update(ollama_info.to_string().as_bytes());
        let ollama_model = json!({
            "name": id,
            "model": id,
            "modified_at": "0001-01-01T00:00:00Z",
            "size": 0,
            "digest": format!("{:x}", digest.finalize()),
            "details": details,
        });
        Self {
            card,
            names,
            ollama_model,
            ollama_info,
        }
    }
}

pub(super) fn router<S>(
    model: &ModelConfig,
    served_names: &[String],
    thinking_token_budget: Option<u32>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", get(list))
        // A wildcard also accepts repository IDs such as organization/model.
        .route("/v1/models/{*model}", get(retrieve))
        .route("/api/tags", get(ollama_list))
        .route("/api/show", post(ollama_show))
        .with_state(Arc::new(ModelCatalog::new(
            model,
            served_names,
            thinking_token_budget,
        )))
}

async fn ollama_list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"models": [&catalog.ollama_model]}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowRequest {
    model: String,
    #[serde(default, rename = "verbose")]
    _verbose: bool,
}

async fn ollama_show(
    State(catalog): State<Arc<ModelCatalog>>,
    request: Result<Json<ShowRequest>, JsonRejection>,
) -> Response {
    let request = match request {
        Ok(Json(request)) => request,
        Err(error) => {
            let status = match error.status() {
                StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
                status => status,
            };
            return (status, Json(json!({"error": error.body_text()}))).into_response();
        }
    };
    if request.model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "model is required"})),
        )
            .into_response();
    }
    if catalog.names.contains(&request.model) {
        Json(catalog.ollama_info.clone()).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": format!("model '{}' not found", request.model),
            })),
        )
            .into_response()
    }
}

async fn list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [&catalog.card]}))
}

async fn retrieve(State(catalog): State<Arc<ModelCatalog>>, Path(model): Path<String>) -> Response {
    if catalog.names.contains(&model) {
        Json(catalog.card.clone()).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {
                "message": format!("The model `{model}` does not exist."),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }})),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{SamplingParameters, VisionCapabilities},
        scheduler::SchedulerLimits,
    };
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        time::Duration,
    };

    fn config() -> ModelConfig {
        ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 16384,
            contract: crate::model::PreparedContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "organization/model".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![2],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters {
                temperature: 0.75,
                top_p: 1.,
                top_k: -1,
                ..Default::default()
            },
            max_new_tokens: 2048,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            parallelism: Default::default(),
        }
    }

    #[test]
    fn metadata_reports_effective_limits_and_prepared_modalities() {
        let mut model = config();
        let text = ModelCatalog::new(&model, &[], None).card;
        assert_eq!(text["max_model_len"], 8192);
        assert_eq!(text["flare"]["max_concurrency"], 3);
        assert_eq!(text["flare"]["prefill_chunk_size"], 512);
        assert_eq!(text["flare"]["vocab_size"], 1024);
        assert_eq!(text["flare"]["default_max_tokens"], 2048);
        assert_eq!(text["flare"]["thinking_token_budget"], Value::Null);
        assert_eq!(
            text["flare"]["sampling_defaults"],
            json!(model.sampling_defaults)
        );
        assert_eq!(
            text["flare"]["sampling_ranges"],
            json!(model.sampling_ranges)
        );
        assert_eq!(text["flare"]["core_parameters"], json!([]));
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "gain".into(),
                default_value: -0.,
                range: Some(crate::model::contract::CoreParameterRange {
                    min: -0.,
                    max: 1.,
                }),
            },
            crate::model::contract::CoreParameter {
                name: "residual_gain".into(),
                default_value: 0.25,
                range: None,
            },
        ];
        let parameter_card = ModelCatalog::new(&model, &[], None).card;
        assert_eq!(
            parameter_card["flare"]["core_parameters"],
            json!([
                {"name":"gain","default":0.,"range":{"min":0.,"max":1.}},
                {"name":"residual_gain","default":0.25,"range":null},
            ])
        );
        assert_eq!(
            parameter_card["flare"]["core_parameters"][0]["default"]
                .as_f64()
                .unwrap()
                .to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(text["flare"]["input_modalities"], json!(["text"]));
        assert_eq!(text["flare"]["output_modalities"], json!(["text"]));
        assert_eq!(text["flare"]["max_images_per_prompt"], 0);
        assert_eq!(text["flare"]["max_image_tokens_per_image"], 0);
        assert_eq!(text["flare"]["max_image_pixels"], 0);
        assert_eq!(text["flare"]["max_image_bytes"], 0);
        assert_eq!(text["permission"][0]["allow_logprobs"], false);
        assert_eq!(text["permission"][0]["allow_sampling"], true);
        assert_eq!(text["permission"][0]["allow_fine_tuning"], false);
        assert!(text["created"].as_u64().unwrap() > 0);
        assert_eq!(text["permission"][0]["created"], text["created"]);

        assert_eq!(text["flare"]["max_top_logprobs"], 0);
        model.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
        let logprobs = ModelCatalog::new(&model, &[], None).card;
        assert_eq!(logprobs["permission"][0]["allow_logprobs"], true);
        assert_eq!(
            logprobs["flare"]["max_top_logprobs"],
            crate::execution::MAX_TOP_LOGPROBS
        );
        model.limits.max_sequence_tokens = 4096;
        model.contract.vision = VisionCapabilities {
            feature_slots: 4,
            max_images: 4,
            features_per_request: 256,
            patches_per_feature: 4,
            patch_capacities: vec![1024],
        };
        let vision = ModelCatalog::new(&model, &[], None).card;
        assert_eq!(vision["max_model_len"], 4096);
        assert_eq!(
            vision["flare"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(
            vision["flare"]["max_images_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(
            vision["flare"]["max_image_tokens_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(vision["flare"]["image_feature_window_tokens"], 256);
        // One image fits the smaller of one graph's patches and the live feature window.
        assert_eq!(vision["flare"]["max_image_tokens_per_image"], 256);
        assert_eq!(vision["flare"]["max_image_pixels"], 64 * 1024 * 1024);
        assert_eq!(vision["flare"]["max_image_bytes"], 32 * 1024 * 1024);
    }

    #[test]
    fn discovery_uses_the_first_nonempty_alias_or_checkpoint_id() {
        for (aliases, expected) in [
            (vec![], "organization/model"),
            (vec!["", ""], "organization/model"),
            (vec!["", "alias", "alias", "other"], "alias"),
            (vec!["organization/model", "alias"], "organization/model"),
        ] {
            let aliases = aliases.into_iter().map(String::from).collect::<Vec<_>>();
            let catalog = ModelCatalog::new(&config(), &aliases, None);
            assert_eq!(catalog.card["id"], expected);
            assert_eq!(catalog.card["root"], "organization/model");
            assert!(catalog.names.contains("organization/model"));
            assert!(!catalog.names.contains(""));
            assert!(
                aliases
                    .iter()
                    .filter(|name| !name.is_empty())
                    .all(|name| catalog.names.contains(name))
            );
        }
    }

    fn get(address: SocketAddr, path: &str) -> (u16, Value) {
        request(address, "GET", path, "")
    }

    fn request(address: SocketAddr, method: &str, path: &str, body: &str) -> (u16, Value) {
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains("application/json"));
        let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    #[test]
    fn ollama_capabilities_follow_prepared_frontend_and_vision() {
        use crate::model::contract::{
            ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind,
        };
        for vision in [false, true] {
            for tools in [false, true] {
                for thinking in [false, true] {
                    let mut model = config();
                    if vision {
                        model.contract.vision = VisionCapabilities {
                            feature_slots: 4,
                            max_images: 4,
                            features_per_request: 256,
                            patches_per_feature: 4,
                            patch_capacities: vec![1024],
                        };
                    }
                    model.contract.frontend.tools = tools.then(|| ToolParser {
                        kind: ToolParserKind::QwenCoder,
                        wrapping_newlines: 0,
                        tag_separator: String::new(),
                        open: String::new(),
                        close: String::new(),
                    });
                    model.contract.frontend.reasoning = thinking.then(|| ReasoningParser {
                        kind: ReasoningParserKind::ThinkTags,
                        open: "<think>".into(),
                        close: "</think>".into(),
                        wrapping_newlines: 0,
                        terminal_markers: vec![],
                    });
                    let catalog = ModelCatalog::new(&model, &[], None);
                    let capabilities = catalog.ollama_info["capabilities"].as_array().unwrap();
                    assert!(capabilities.contains(&json!("completion")));
                    assert_eq!(capabilities.contains(&json!("vision")), vision);
                    assert_eq!(capabilities.contains(&json!("tools")), tools);
                    assert_eq!(capabilities.contains(&json!("thinking")), thinking);
                    assert_eq!(
                        capabilities.len(),
                        1 + vision as usize + tools as usize + thinking as usize
                    );
                }
            }
        }
    }

    #[test]
    fn ollama_digest_invalidates_cached_metadata() {
        let mut model = config();
        let original = ModelCatalog::new(&model, &[], None).ollama_model["digest"].clone();
        assert_eq!(
            original,
            ModelCatalog::new(&model, &[], None).ollama_model["digest"]
        );
        model.limits.max_sequence_tokens /= 2;
        let reduced = ModelCatalog::new(&model, &[], None).ollama_model["digest"].clone();
        assert_ne!(original, reduced);
        model.identity[0] = 1;
        assert_ne!(
            reduced,
            ModelCatalog::new(&model, &[], None).ollama_model["digest"]
        );
        assert_ne!(
            original,
            ModelCatalog::new(&config(), &["alias".into()], None).ollama_model["digest"]
        );
    }

    #[tokio::test]
    async fn ollama_http_discovery_resolves_aliases_and_validates_requests() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let router = router::<()>(&config(), &aliases, None)
            .layer(axum::extract::DefaultBodyLimit::max(1024));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, tags) = get(address, "/api/tags");
            assert_eq!(status, 200);
            let models = tags["models"].as_array().unwrap();
            assert_eq!(models.len(), 1);
            let model = &models[0];
            assert_eq!(model["name"], "alias");
            assert_eq!(model["model"], "alias");
            assert_eq!(model["details"]["format"], "flare");
            for field in ["family", "parameter_size", "quantization_level"] {
                assert!(model["details"][field].is_string());
            }
            assert_eq!(model["modified_at"], "0001-01-01T00:00:00Z");
            assert_eq!(model["size"], 0);
            assert_eq!(model["digest"].as_str().unwrap().len(), 64);
            let show = |body: Value| request(address, "POST", "/api/show", &body.to_string());
            let (status, info) = show(json!({"model": "alias"}));
            assert_eq!(status, 200);
            assert_eq!(info["details"], model["details"]);
            assert_eq!(info["capabilities"], json!(["completion"]));
            assert_eq!(info["model_info"]["general.name"], "alias");
            assert_eq!(info["model_info"]["flare.context_length"], 8192);
            assert_eq!(info["model_info"]["flare.vocab_size"], 1024);
            for name in ["organization/model", "alias with space"] {
                assert_eq!(
                    show(json!({"model": name, "verbose": true})),
                    (200, info.clone())
                );
            }
            assert_eq!(get(address, "/api/tags").1, tags);
            for body in [
                json!({}),
                json!({"model": ""}),
                json!({"model": null}),
                json!({"model": 1}),
                json!({"model": "alias", "verbose": "true"}),
                json!({"model": "alias", "options": {"num_ctx": 1}}),
            ] {
                let (status, error) = show(body);
                assert_eq!(status, 400);
                assert!(error["error"].is_string());
            }
            let (status, error) = show(json!({"model": "unknown"}));
            assert_eq!(status, 404);
            assert!(error["error"].as_str().unwrap().contains("unknown"));
            assert_eq!(request(address, "POST", "/api/show", "{").0, 400);
            assert_eq!(show(json!({"model": "x".repeat(2048)})).0, 413);
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn http_discovery_and_lookup_share_cards_and_handle_repository_ids() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let router = router::<()>(&config(), &aliases, Some(1536));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            assert_eq!(list["object"], "list");
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 1);
            let card = &cards[0];
            assert_eq!(card["id"], "alias");
            assert_eq!(card["object"], "model");
            assert_eq!(card["owned_by"], "local");
            assert_eq!(card["root"], "organization/model");
            assert_eq!(card.get("parent"), Some(&Value::Null));
            assert_eq!(card["max_model_len"], 8192);
            assert_eq!(card["flare"]["max_concurrency"], 3);
            assert!(card["flare"].get("max_concurrency_per_rank").is_none());
            assert_eq!(card["flare"]["thinking_token_budget"], 1536);
            assert_eq!(card["permission"][0]["object"], "model_permission");
            for path in [
                "/v1/models/organization/model",
                "/v1/models/organization%2Fmodel",
                "/v1/models/alias",
                "/v1/models/alias%20with%20space",
            ] {
                let (status, retrieved) = get(address, path);
                assert_eq!(status, 200, "{path}");
                assert_eq!(&retrieved, card);
            }
            assert_eq!(get(address, "/v1/models").1, list);
            for path in ["/v1/models/unknown", "/v1/models/organization/model/extra"] {
                let (status, error) = get(address, path);
                assert_eq!(status, 404);
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert_eq!(error["error"]["param"], "model");
                assert_eq!(error["error"]["code"], "model_not_found");
            }
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn dp_ep_model_card_reports_fleet_and_per_rank_concurrency() {
        let mut cfg = config();
        cfg.limits.max_active = 64;
        cfg.parallelism = crate::model::ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 0,
            dp_ep_narrow_max_fleet_concurrency: 0,
        };
        let router = router::<()>(&cfg, &["dp-ep-alias".into()], None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            let card = &list["data"][0];
            assert_eq!(card["flare"]["max_concurrency"], 256);
            assert_eq!(card["flare"]["max_concurrency_per_rank"], 64);
        })
        .await;
        serving.abort();
        result.unwrap();
    }
}

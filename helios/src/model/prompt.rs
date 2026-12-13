/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared frontend syntax and image layouts construct shared request data.

use crate::{
    Result,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageProcessor, RgbImage},
        within_ordinary,
    },
    model::{ModelConfig, PreparedInput, PromptData, contract::ImageLayoutKind},
};
use serde_json::{Map, Value};

pub fn prepare_input(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: Vec<RgbImage>,
) -> Result<PreparedInput> {
    let images = if images.is_empty() { vec![] } else {
        let processor = processor.ok_or("image processing is unavailable")?;
        images.into_iter().map(|image| Ok(crate::frontend::images::ImageInput {
            description: processor.describe_image(&image)?,
            source: crate::frontend::images::ImageSource::Decoded(std::sync::Arc::new(image)),
        })).collect::<Result<Vec<_>>>()?
    };
    prepare_image_inputs(config, frontend, processor, rendered, images)
}

pub fn prepare_image_inputs(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    inputs: Vec<crate::frontend::images::ImageInput>,
) -> Result<PreparedInput> {
    let images = inputs.iter().map(|i| i.description.clone()).collect::<Vec<_>>();
    let rejected = &config.contract.frontend.rejected_tokens;
    if !rejected.is_empty()
        && rendered
            .token_ids
            .iter()
            .any(|token| rejected.contains(token))
    {
        return Err("prompt contains an input token outside the prepared frontend contract".into());
    }
    let prepared = match config.contract.frontend.image_layout {
        Some(ImageLayoutKind::Bracketed) => crate::frontend::images::layouts::bracketed::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Glm) => crate::frontend::images::layouts::glm::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::ClassToken) => crate::frontend::images::layouts::class_token::prepare_input(
            config.contract.frontend.image_tokens.as_ref()
                .ok_or("class-token image layout requires a prepared feature token")?.feature_token,
            processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Qwen) => crate::frontend::images::layouts::qwen::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Moonvit) => crate::frontend::images::layouts::moonvit::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Radio) => crate::frontend::images::layouts::radio::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Step) => crate::frontend::images::layouts::step::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Mimo) => crate::frontend::images::layouts::mimo::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::DeepseekRowMajor) => {
            crate::frontend::images::layouts::deepseek::prepare_row_major_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        Some(ImageLayoutKind::Deepseek) => {
            crate::frontend::images::layouts::deepseek::prepare_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        None => {
            if !images.is_empty() {
                return Err("prepared input contract has no image layout".into());
            }
            PreparedInput {
                tokens: rendered.token_ids.clone(),
                token_expansions: vec![],
                data: PromptData {
                    positions: if config.contract.frontend.position_dimensions == 3 {
                        (0..rendered.token_ids.len())
                            .map(|p| [p as i64; 3])
                            .collect()
                    } else {
                        vec![]
                    },
                    ..Default::default()
                },
                conditioning: vec![],
                conditioned_inputs: vec![],
            }
        }
    };
    finalize_prepared_image_inputs(config, processor, inputs, &images, prepared)
}

/// Owned-token fast path for server request preparation: takes `rendered.token_ids`
/// without cloning on text-only `None` / `Deepseek` / `DeepseekRowMajor` prompts while
/// preserving exact validation and output parity with [`prepare_image_inputs`].
pub(crate) fn prepare_image_inputs_owned(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &mut RenderedPrompt,
    inputs: Vec<crate::frontend::images::ImageInput>,
) -> Result<PreparedInput> {
    let images = inputs.iter().map(|i| i.description.clone()).collect::<Vec<_>>();
    let rejected = &config.contract.frontend.rejected_tokens;
    if !rejected.is_empty()
        && rendered
            .token_ids
            .iter()
            .any(|token| rejected.contains(token))
    {
        return Err("prompt contains an input token outside the prepared frontend contract".into());
    }
    let prepared = match config.contract.frontend.image_layout {
        Some(ImageLayoutKind::DeepseekRowMajor) => {
            crate::frontend::images::layouts::deepseek::prepare_row_major_input_owned(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        Some(ImageLayoutKind::Deepseek) => {
            crate::frontend::images::layouts::deepseek::prepare_input_owned(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        None => {
            if !images.is_empty() {
                return Err("prepared input contract has no image layout".into());
            }
            let tokens = std::mem::take(&mut rendered.token_ids);
            let positions = if config.contract.frontend.position_dimensions == 3 {
                (0..tokens.len()).map(|p| [p as i64; 3]).collect()
            } else {
                vec![]
            };
            PreparedInput {
                tokens,
                token_expansions: vec![],
                data: PromptData {
                    positions,
                    ..Default::default()
                },
                conditioning: vec![],
                conditioned_inputs: vec![],
            }
        }
        _ => return prepare_image_inputs(config, frontend, processor, rendered, inputs),
    };
    finalize_prepared_image_inputs(config, processor, inputs, &images, prepared)
}

fn finalize_prepared_image_inputs(
    config: &ModelConfig,
    processor: Option<&ImageProcessor>,
    inputs: Vec<crate::frontend::images::ImageInput>,
    images: &[crate::frontend::images::ImageDescription],
    mut prepared: PreparedInput,
) -> Result<PreparedInput> {
    if prepared.token_expansions.len() != inputs.len() {
        return Err("image expansions do not match input descriptions".into());
    }
    if !images.is_empty() {
        let processor = std::sync::Arc::new(processor.ok_or("image processing is unavailable")?.clone());
        let geometry = images.iter().map(|i| i.geometry).collect::<Vec<_>>();
        let mut feature_offset = 0;
        let mut expansion_offset = 0;
        for ((input, geometry), (original, additional)) in inputs.into_iter().zip(&geometry)
            .zip(&prepared.token_expansions) {
            let start = original + expansion_offset;
            prepared.conditioned_inputs.push(crate::frontend::images::PreparedImageInput::new(
                input, start..start + additional + 1,
                feature_offset..feature_offset + geometry.tokens, processor.clone(),
            ));
            feature_offset += geometry.tokens;
            expansion_offset += additional;
        }
    }
    super::validate_prompt_data(config, &prepared.tokens, &prepared.data)?;
    validate_conditioned_inputs(config, &prepared.tokens, &prepared.data, &prepared.conditioned_inputs)?;
    Ok(prepared)
}

pub(crate) fn validate_conditioned_inputs(
    config: &ModelConfig, tokens: &[u32], data: &PromptData,
    inputs: &[crate::frontend::images::PreparedImageInput],
) -> Result<()> {
    let mut token_end = 0;
    let mut feature_end = 0;
    let vision = &config.contract.vision;
    for input in inputs {
        if input.token_span.start < token_end || input.token_span.start >= input.token_span.end
            || input.token_span.end > tokens.len() || input.feature_range.start != feature_end
            || input.feature_range.end.checked_sub(feature_end) != Some(input.geometry.tokens)
            || input.geometry.tokens == 0 || input.geometry.tokens > vision.features_per_request
            || input.geometry.patches > vision.patch_capacities.last().copied().unwrap_or(0)
            || input.geometry.tokens.checked_mul(vision.patches_per_feature) != Some(input.geometry.patches)
            || input.feature_range.end > tokens.len() || input.feature_range.end > i32::MAX as usize
        {
            return Err("conditioned input spans or features violate prompt geometry".into());
        }
        let indices = data.vision_token_indices.get(input.token_span.clone())
            .ok_or("conditioned input has no prompt feature indices")?;
        let mut seen = vec![false; input.geometry.tokens];
        for index in indices.iter().copied().filter(|index| *index >= 0) {
            let local = (index as usize).checked_sub(feature_end)
                .filter(|local| *local < seen.len()).ok_or("conditioned feature belongs to another input")?;
            if std::mem::replace(&mut seen[local], true) {
                return Err("conditioned feature appears more than once in the prompt".into());
            }
        }
        if seen.iter().any(|seen| !seen) {
            return Err("conditioned input features are absent from its prompt span".into());
        }
        token_end = input.token_span.end;
        feature_end = input.feature_range.end;
    }
    let bad_feature_count = if feature_end == 0 {
        data.vision_token_indices.iter().any(|&index| index >= 0)
    } else {
        data.vision_token_indices
            .iter()
            .filter(|&&index| index >= 0)
            .count()
            != feature_end
    };
    if bad_feature_count {
        return Err("prompt features are not owned by conditioned input spans".into());
    }
    Ok(())
}

/// Reasoning delimiters that the tokenizer encodes as one token which decodes back
/// to the delimiter, for output parsers that gate on token identity. Generated text
/// spells them in ordinary pieces when it mentions them, so only the token delimits.
/// Grammars and output parsers must share one derivation.
pub fn reasoning_delimiter_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<(u32, String)>> {
    let Some(reasoning) = syntax
        .reasoning
        .as_ref()
        .filter(|_| crate::output::OutputPipeline::gates_reasoning_tokens(syntax))
    else {
        return Ok(vec![]);
    };
    let mut tokens = Vec::new();
    for marker in [&reasoning.open, &reasoning.close] {
        if let [id] = frontend.encode(marker, false)?[..] {
            if frontend.decode(&[id], false)? == *marker {
                tokens.push((id, marker.clone()));
            }
        }
    }
    Ok(tokens)
}

/// The added tokens of the markers that the prepared syntax names: its reasoning delimiters and
/// terminal markers, the delimiters of the tool-call parser kind it selects, and its image feature
/// and span tokens. Request text that spells one must stay ordinary text even when the tokenizer does not
/// mark the token special and the chat template does not name it.
pub fn declared_control_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for marker in crate::output::OutputPipeline::declared_markers(syntax) {
        tokens.extend(frontend.encode(marker, false)?);
    }
    tokens.extend(syntax.image_tokens.iter().flat_map(super::contract::ImageTokenLayout::token_ids));
    Ok(tokens)
}

/// `delimiters` comes from `reasoning_delimiter_tokens` for this frontend and contract.
pub fn prepare_output(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &Map<String, Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<crate::output::OutputConfig> {
    let tools = options
        .get("tools")
        .or_else(|| frontend.template_default("tools"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    prepare_output_with_tools(
        config,
        frontend,
        rendered,
        messages,
        options,
        tools,
        structured,
        delimiters,
    )
}

/// Variant of [`prepare_output`] that moves `options["tools"]` out of `options`
/// without deep-cloning the tool schema array (preserving exact fallback semantics
/// when `"tools"` is absent or non-array).
pub(crate) fn prepare_output_taking_options(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &mut Map<String, Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<crate::output::OutputConfig> {
    let tools = match options.remove("tools") {
        Some(Value::Array(tools)) => tools,
        Some(_) => Vec::new(),
        None => frontend
            .template_default("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    };
    prepare_output_with_tools(
        config,
        frontend,
        rendered,
        messages,
        options,
        tools,
        structured,
        delimiters,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_output_with_tools(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &Map<String, Value>,
    tools: Vec<Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<crate::output::OutputConfig> {
    let syntax = &config.contract.frontend;
    let effective = |name: &str| {
        options
            .get(name)
            .or_else(|| frontend.template_default(name))
    };
    let continuation = effective("continue_final_message")
        .is_some_and(|v| v == &Value::Bool(true) || v.as_str().is_some_and(|s| !s.is_empty()));
    let open_assistant = effective("add_generation_prompt") == Some(&Value::Bool(true))
        || (continuation && messages.last().is_some_and(|m| m["role"] == "assistant"));
    // Markers are found in the rendered text, skipping a spelling that request text wrote
    // completely. A marker the template builds from request fields (`'<|im_start|>' + role`)
    // has template-written bytes and stays a marker.
    let text = rendered.text.as_str();
    let ordinary = rendered.ordinary.as_slice();
    let find_last = |marker: &str, from: usize| {
        text[from..]
            .rmatch_indices(marker)
            .map(|(at, _)| from + at..from + at + marker.len())
            .find(|range| !within_ordinary(ordinary, range.start, range.end))
    };
    let starts = |at: usize, marker: &str| {
        text[at..].starts_with(marker) && !within_ordinary(ordinary, at, at + marker.len())
    };
    let body_start = open_assistant
        .then(|| find_last(&syntax.assistant_marker, 0))
        .flatten()
        .map(|marker| marker.end);
    let prefix = body_start.filter(|&body_start| {
        !syntax
            .message_end_markers
            .iter()
            .any(|end| find_last(end, body_start).is_some())
    });
    // A template may resume the assistant turn after an embedded tool response.
    let resumed = body_start.map(|body_start| {
        syntax
            .message_end_markers
            .iter()
            .filter_map(|end| find_last(end, body_start).map(|marker| marker.end))
            .max()
            .unwrap_or(body_start)
    });
    let mut reasoning = syntax.reasoning.as_ref().is_some_and(|r| {
        resumed.is_some_and(|from| {
            find_last(&r.open, from).is_some_and(|open| {
                find_last(&r.close, from).is_none_or(|close| open.start > close.start)
            })
        })
    });
    if let Some(r) = syntax
        .reasoning
        .as_ref()
        .filter(|r| r.kind == super::contract::ReasoningParserKind::XtmlThink)
    {
        // Ordinary XTML text can spell a delimiter without containing its control tokens.
        let last_marker = |marker: &str| -> Result<Option<usize>> {
            let ids = frontend.encode(marker, false)?;
            if ids.is_empty() {
                return Err("reasoning delimiters must encode to nonempty token sequences".into());
            }
            Ok(rendered
                .token_ids
                .windows(ids.len())
                .rposition(|tokens| tokens == ids))
        };
        let opened = last_marker(&r.open)?;
        let closed = last_marker(&r.close)?;
        reasoning =
            open_assistant && opened.is_some_and(|open| closed.is_none_or(|close| open > close));
    }
    if !tools.is_empty() && syntax.tools.is_none() {
        return Err("tool parsing is not prepared".into());
    }
    let markers = syntax
        .tools
        .as_ref()
        .map_or(&[] as &[&str], |tool| crate::output::OutputPipeline::envelope_markers(tool.kind));
    let mut control_tokens = markers
        .iter()
        .map(|&marker| {
            let ids = frontend.encode(marker, false)?;
            if ids.len() != 1 {
                return Err("output envelope delimiters must each occupy one tokenizer token".into());
            }
            Ok((ids[0], marker.to_owned()))
        })
        .collect::<Result<Vec<_>>>()?;
    if syntax.tools.as_ref().is_some_and(|tool| tool.kind == super::contract::ToolParserKind::Dsml) {
        let added_vocab = frontend.tokenizer().get_added_vocabulary().get_vocab();
        for name in crate::output::dsml::CONTROL_MARKERS {
            if let Some(&id) = added_vocab.get(name) {
                if !delimiters.iter().any(|(existing, _)| *existing == id) {
                    control_tokens.push((id, name.to_owned()));
                }
            }
        }
    }
    control_tokens.extend_from_slice(delimiters);
    let recipient = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::Atem);
    if recipient {
        reasoning = prefix.is_some_and(|from| starts(from, " to=self<|message|>"));
    }
    let content_headers = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::TmlJson);
    let start = if content_headers {
        // The last framing token generated as a control token decides whether the
        // prompt ends between frames, inside a header, or inside a frame body.
        crate::output::tml::prompt_start(&rendered.token_ids, &control_tokens)
    } else if recipient && !open_assistant {
        crate::output::tagged::OutputStart::RecipientFrame
    } else if recipient && prefix.is_some_and(|from| find_last("<|message|>", from).is_none()) {
        crate::output::tagged::OutputStart::RecipientHeader
    } else if recipient && prefix.is_some_and(|from| {
        starts(from, " to=") && ![" to=self<|message|>", " to=user<|message|>", " to=commentary<|message|>"].iter().any(|m| starts(from, m))
    }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if !tools.is_empty()
        && syntax.tools.as_ref().is_some_and(|tool| {
            tool.kind == super::contract::ToolParserKind::Dsml
                && prefix.is_some_and(|from| {
                    let open = if tool.tag_separator == " " {
                        "<｜DSML｜ calls>"
                    } else {
                        "<｜DSML｜tool_calls>"
                    };
                    let body_end = from + text[from..].trim_end().len();
                    text[from..body_end].ends_with(open)
                        && !within_ordinary(ordinary, body_end - open.len(), body_end)
                })
        }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if reasoning {
        crate::output::tagged::OutputStart::Reasoning
    } else {
        crate::output::tagged::OutputStart::Content
    };
    Ok(crate::output::OutputConfig {
        syntax: syntax.clone(),
        control_tokens,
        content: crate::output::tagged::OutputConfig {
            structured,
            start,
            tools,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn image_frontend() -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!("flare-image-history-{}-{}", std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id)).collect();
        let model = tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.add_special_tokens([
            "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
            "<｜deepseek_image｜>", "<|media_pad|>", "<|media_begin|>", "<|media_content|>",
            "<|media_end|>", "<im_patch>", "<patch_start>", "<patch_end>", "<patch_newline>",
            "<im_start>", "<im_end>", "<image>", "<img>", "</img>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
        ].map(|text| tokenizers::AddedToken::from(text, true))).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name); std::fs::write(&path, bytes).unwrap();
            Asset { range: None, path, sha256: format!("{:x}", Sha256::digest(bytes)) }
        };
        let frontend = Frontend::load(FrontendAssets {
            tokenizer: asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
            tokens: Default::default(), chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
        }, Map::new()).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn every_image_layout_describes_history_larger_than_the_feature_window() {
        use crate::frontend::images::{DeepseekRowMajorImageSettings, ImageSettings,
            MimoImageSettings, QwenImageSettings};
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let profiles = [
            (ImageLayoutKind::Qwen, ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 4096, max_pixels: 65536, position_side: 48,
                image_token_id: token("<|image_pad|>"), video_token_id: token("<|video_pad|>"),
            }), "<|image_pad|>", 4),
            (ImageLayoutKind::Mimo, ImageSettings::Mimo(MimoImageSettings {
                min_pixels: 4096, max_pixels: 65536, image_mean: [0.5; 3], image_std: [0.5; 3],
            }), "<|image_pad|>", 4),
            (ImageLayoutKind::Deepseek, ImageSettings::Deepseek4 {}, "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::DeepseekRowMajor, ImageSettings::DeepseekRowMajor(
                DeepseekRowMajorImageSettings { min_pixels: 46656, max_tokens: 1024,
                    max_width_height_ratio: None }), "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::Moonvit, ImageSettings::Moonvit {}, "<|media_pad|>", 4),
            (ImageLayoutKind::Step, ImageSettings::Step {}, "<im_patch>", 16),
            (ImageLayoutKind::Radio, ImageSettings::Radio {}, "<image>", 4),
            (ImageLayoutKind::ClassToken, ImageSettings::PaddedGrid {}, "<image>", 4),
        ];
        for (layout, settings, placeholder, merge) in profiles {
            let initial = ImageProcessor::load(settings.clone(), Default::default()).unwrap();
            let geometry = initial.geometry(64, 64).unwrap();
            let mut config = super::super::tests::config();
            config.limits.max_sequence_tokens = 8192;
            config.limits.prefill_chunk_size = 4096;
            config.contract.vocabulary = 1000;
            config.contract.input_vocabulary = 1005;
            config.contract.vision = crate::model::VisionCapabilities {
                feature_slots: 4, features_per_request: geometry.tokens,
                max_images: 1, patches_per_feature: merge, patch_capacities: vec![geometry.patches],
            };
            let syntax = &mut config.contract.frontend;
            syntax.image_layout = Some(layout);
            syntax.position_dimensions = if layout == ImageLayoutKind::Qwen { 3 } else { 0 };
            syntax.rejected_tokens.clear();
            syntax.image_tokens = Some(ImageTokenLayout {
                feature_token: match layout { ImageLayoutKind::Deepseek => 1002,
                    ImageLayoutKind::DeepseekRowMajor => 1001, _ => token(placeholder) },
                span: match layout {
                    ImageLayoutKind::Deepseek => Some(ImageSpan { start_token: 1000, end_token: 1004,
                        max_tokens: 4096, interior_tokens: vec![1003], unscoped_tokens: vec![1001] }),
                    ImageLayoutKind::DeepseekRowMajor => Some(ImageSpan { start_token: 1000, end_token: 1003,
                        max_tokens: 4096, interior_tokens: vec![1002], unscoped_tokens: vec![] }),
                    _ => None,
                },
            });
            let limits = crate::frontend::images::ImageLimits {
                max_images: config.limits.max_sequence_tokens,
                max_total_patches: config.limits.max_sequence_tokens * merge,
                max_patches_per_image: geometry.patches, patches_per_feature: merge,
                ..Default::default()
            };
            let processor = ImageProcessor::load(settings, limits).unwrap();
            let text = format!("a{placeholder}b{placeholder}c{placeholder}d");
            let rendered = RenderedPrompt { message_boundaries: Vec::new(), token_ids: frontend.encode(&text, false).unwrap(),
                text, image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![] };
            let images = (0..3).map(|i| RgbImage::new(64, 64, vec![i; 64 * 64 * 3]).unwrap()).collect();
            let prepared = prepare_input(&config, &frontend, Some(&processor), &rendered, images).unwrap();
            assert_eq!(prepared.conditioned_inputs.len(), 3, "{layout:?}");
            for (index, input) in prepared.conditioned_inputs.iter().enumerate() {
                assert_eq!(input.feature_range, index * geometry.tokens..(index + 1) * geometry.tokens);
                assert_eq!(input.geometry, geometry);
            }
            assert_eq!(prepared.data.vision_token_indices.iter().copied().max(), Some((3 * geometry.tokens - 1) as i32));
            assert_eq!(processor.preparation_counts().prepared_images, 0);
            assert!(prepared.tokens.len() < config.limits.max_sequence_tokens);
            let mut malformed = prepared.data.clone();
            let first = malformed.vision_token_indices.iter_mut().find(|index| **index >= 0).unwrap();
            *first = geometry.tokens as i32;
            assert!(validate_conditioned_inputs(&config, &prepared.tokens, &malformed,
                &prepared.conditioned_inputs).is_err());
            let mut oversized = config.clone();
            oversized.contract.vision.features_per_request -= 1;
            assert!(validate_conditioned_inputs(&oversized, &prepared.tokens, &prepared.data,
                &prepared.conditioned_inputs).is_err());
        }
    }

    #[test]
    fn xtml_continuation_distinguishes_literal_channel_markers() {
        use crate::frontend::{Asset, FrontendAssets};
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use sha2::{Digest, Sha256};

        let root = std::env::temp_dir().join(format!("flare-xtml-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                ["<|open|>", "<|close|>", "<|sep|>"]
                    .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|open|>message role=\"assistant\"<|sep|>".into();
        syntax.message_end_markers = vec!["<|close|>message<|sep|>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::Xtml;
        let reason = syntax.reasoning.as_mut().unwrap();
        reason.kind = ReasoningParserKind::XtmlThink;
        reason.open = "<|open|>think<|sep|>".into();
        reason.close = "<|close|>think<|sep|>".into();
        config.contract.frontend = syntax;
        for (protocol, literal, expected) in [
            (
                "<|open|>think<|sep|>",
                "literal <|close|>think<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|>",
                "literal <|close|>message<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>",
                "literal <|open|>think<|sep|>",
                false,
            ),
        ] {
            let prefix = config.contract.frontend.assistant_marker.clone() + protocol;
            let mut token_ids = frontend.encode(&prefix, false).unwrap();
            token_ids.extend(literal.bytes().map(u32::from));
            let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: prefix + literal,
                token_ids,
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"assistant", "content":literal})],
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                expected,
                "{literal}"
            );
        }
    }

    /// ASCII byte tokens 0..128, then `added` as non-special tokens from 128.
    fn ascii_frontend(added: &[&str]) -> Frontend {
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_tokens(
                added
                    .iter()
                    .map(|text| tokenizers::AddedToken::from(*text, false))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        tokenizer_frontend(&tokenizer)
    }

    fn tokenizer_frontend(tokenizer: &tokenizers::Tokenizer) -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-ascii-frontend-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn declared_markers_are_controls_that_request_text_cannot_spell() {
        use super::super::contract::{ImageSpan, ImageTokenLayout};
        // The tokenizer marks none of these special and the template names none of them.
        let declared = [
            "<think>", "</think>", "<tool_call>", "</tool_call>", "<feature>", "<begin>", "<end>",
            "<row>",
        ];
        let added = [&declared[..], &["/nothink"]].concat();
        let frontend = ascii_frontend(&added);
        let id = |text: &str| frontend.encode(text, false).unwrap()[0];
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.image_tokens = Some(ImageTokenLayout {
            feature_token: id("<feature>"),
            span: Some(ImageSpan {
                start_token: id("<begin>"),
                end_token: id("<end>"),
                max_tokens: 4,
                interior_tokens: vec![id("<row>")],
                unscoped_tokens: vec![],
            }),
        });
        let content = added.join(" ");
        let render = |frontend: &Frontend| {
            frontend
                .render_chat(&[json!({"role": "user", "content": content})], &Map::new())
                .unwrap()
                .token_ids
        };
        let count = |ids: &[u32], text: &str| ids.iter().filter(|token| **token == id(text)).count();
        let lexical = render(&frontend);
        assert!(declared.iter().all(|text| count(&lexical, text) == 1), "{lexical:?}");
        let tokens = declared_control_tokens(&frontend, &syntax).unwrap();
        assert!(declared.iter().all(|text| tokens.contains(&id(text))), "{tokens:?}");
        assert!(!tokens.contains(&id("/nothink")));
        let ids = render(&ascii_frontend(&added).with_controls(tokens));
        for text in declared {
            assert_eq!(count(&ids, text), 0, "{text}");
        }
        assert_eq!(count(&ids, "/nothink"), 1);
    }

    #[test]
    fn single_token_reasoning_delimiters_gate_generated_output() {
        use crate::output::{Event, Input, OutputPipeline, Termination};
        let mut config = super::super::tests::config();
        config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
            include_str!("../../tests/support/contracts/qwen38.json"),
        )
        .unwrap()
        .frontend;
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
            text: format!("{}<think>\n", config.contract.frontend.assistant_marker),
            token_ids: vec![],
        };
        let options = json!({"add_generation_prompt":true});
        let prepare = |frontend: &Frontend| {
            prepare_output(
                &config,
                frontend,
                &rendered,
                &[],
                options.as_object().unwrap(),
                false,
                &reasoning_delimiter_tokens(frontend, &config.contract.frontend).unwrap(),
            )
            .unwrap()
        };
        assert!(prepare(&ascii_frontend(&[])).control_tokens.is_empty());
        let frontend = ascii_frontend(&["<think>", "</think>"]);
        let output = prepare(&frontend);
        assert_eq!(
            output.content.start,
            crate::output::tagged::OutputStart::Reasoning
        );
        assert_eq!(
            output.control_tokens,
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]
        );
        let unknown = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".to_owned(), 0)].into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let unknown = tokenizer_frontend(&tokenizers::Tokenizer::new(unknown));
        assert_eq!(unknown.encode("</think>", false).unwrap(), [0]);
        assert!(prepare(&unknown).control_tokens.is_empty());
        let mut dsml = config.contract.frontend.clone();
        dsml.tools = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap()
        .frontend
        .tools;
        assert_eq!(reasoning_delimiter_tokens(&frontend, &dsml).unwrap(),
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]);
        let spelled = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
        let tokens = [
            spelled("Quote </think> here.\n"),
            vec![129],
            spelled("\n\nWrite <think> too."),
        ]
        .concat();
        let mut parser = OutputPipeline::new(output);
        let mut events = Vec::new();
        for token in tokens {
            events.extend(parser.push(Input::Token(token)).unwrap());
            events.extend(
                parser
                    .push(Input::Text(&frontend.decode(&[token], false).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let text = |reasoning: bool| -> String {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Reasoning(text) if reasoning => Some(text.as_str()),
                    Event::Content(text) if !reasoning => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(text(true), "Quote </think> here.");
        assert_eq!(text(false), "Write <think> too.");
    }

    #[test]
    fn initial_reasoning_uses_only_an_open_assistant_prefix() {
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract =
            serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json"))
                .unwrap();
        config.contract.frontend = prepared.frontend;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/frontend/qwen38.json"
        )))
        .unwrap();
        for (name, reasoning) in [
            ("generation_prompt", true),
            ("thinking_disabled", false),
            ("assistant_continuation", false),
            ("reasoning_continuation", true),
            ("continuation_trailing_spaces", false),
            ("continuation_text_blocks", false),
        ] {
            let case = fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == name)
                .unwrap();
            let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: case["rendered"].as_str().unwrap().into(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                case["messages"].as_array().unwrap(),
                case["options"].as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                reasoning,
                "{name}"
            );
        }
        for role in ["user", "tool"] {
            let messages = vec![json!({"role":role,"content":"literal <think>"})];
            for (options, suffix, expected) in [
                (json!({}), "", false),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n",
                    false,
                ),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n<think>\n",
                    true,
                ),
            ] {
                let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                    image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<|im_start|>{role}\nliteral <think><|im_end|>\n{suffix}"),
                    token_ids: vec![],
                };
                assert_eq!(
                    prepare_output(
                        &config,
                        &frontend,
                        &rendered,
                        &messages,
                        options.as_object().unwrap(),
                        false,
                        &[],
                    )
                    .unwrap()
                    .content
                    .start
                        == crate::output::tagged::OutputStart::Reasoning,
                    expected
                );
            }
        }
        let messages = vec![json!({"role":"user","content":"<think>"})];
        let rendered = RenderedPrompt { message_boundaries: Vec::new(),
            image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
            text: "<|im_start|>user\n<think>".into(),
            token_ids: vec![],
        };
        assert!(
            prepare_output(
                &config,
                &frontend,
                &rendered,
                &messages,
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap()
            .content
            .start
                != crate::output::tagged::OutputStart::Reasoning
        );
    }

    #[test]
    fn output_start_follows_the_open_dsml_assistant_suffix() {
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract = serde_json::from_str(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap();
        config.contract.frontend = prepared.frontend;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        for separator in ["", " "] {
            config
                .contract
                .frontend
                .tools
                .as_mut()
                .unwrap()
                .tag_separator = separator.into();
            let open = if separator.is_empty() {
                "<｜DSML｜tool_calls>"
            } else {
                "<｜DSML｜ calls>"
            };
            for (suffix, expected) in [
                (format!("</think>\n\n{open}\n"), OutputStart::ToolBody),
                ("<think>".into(), OutputStart::Reasoning),
                ("</think>".into(), OutputStart::Content),
            ] {
                let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                    image_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<｜User｜>Hello<｜Assistant｜>{suffix}"),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hello"})],
                    options.as_object().unwrap(),
                    true,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{suffix}");
                let envelope = crate::output::OutputPipeline::grammar_envelope(&output).unwrap();
                assert_eq!(envelope.tool_body_start, expected == OutputStart::ToolBody);
            }
        }
    }

    #[test]
    fn reasoning_resumes_after_an_embedded_tool_response() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|turn>model\n".into();
        syntax.message_end_markers = vec!["<turn|>".into(), "<|tool_response>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::GemmaCall;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec![],
        });
        config.contract.frontend = syntax;
        let call = "<|turn>user\nHi<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|>\
                    <|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>";
        for (text, expected) in [
            (format!("{call}<|channel>thought\n"), OutputStart::Reasoning),
            (call.into(), OutputStart::Content),
            (
                "<|turn>user\n<|channel>thought<turn|>\n<|turn>model\n".into(),
                OutputStart::Content,
            ),
            (
                "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>".into(),
                OutputStart::Content,
            ),
        ] {
            let rendered = RenderedPrompt {
                message_boundaries: Vec::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
                text: text.clone(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"user","content":"Hi"})],
                json!({"add_generation_prompt":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(output.content.start, expected, "{text}");
        }
    }

    #[test]
    fn request_text_that_spells_a_marker_does_not_set_the_output_start() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{Content, Reasoning, RecipientHeader, ToolBody};
        let frontend = image_frontend();
        let contract = |json: &str| {
            serde_json::from_str::<crate::model::PreparedContract>(json).unwrap().frontend
        };
        let qwen = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        let mut deepseek = contract(include_str!("../../tests/support/contracts/deepseek41.json"));
        deepseek.tools.as_mut().unwrap().tag_separator.clear();
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        // `text` ends with a marker; `spelled` is its last occurrence, which the request may have
        // written instead of the template.
        for (frontend_syntax, text, spelled, templated, requested) in [
            (qwen.clone(), "<|im_start|>assistant\n<think>\n", "<think>", Reasoning, Content),
            (qwen.clone(), "<|im_start|>assistant\n<think>\n<|im_end|>", "<|im_end|>", Content, Reasoning),
            (
                qwen.clone(),
                "<|im_start|>assistant\n<think>\n<|im_start|>assistant\n",
                "<|im_start|>assistant\n",
                Content,
                Reasoning,
            ),
            (atem, "<|start|>assistant to=self<|message|>", " to=self<|message|>", Reasoning, RecipientHeader),
            (
                deepseek,
                "<｜User｜>Hello<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>\n",
                "<｜DSML｜tool_calls>",
                ToolBody,
                Content,
            ),
        ] {
            let mut config = super::super::tests::config();
            config.contract.frontend = frontend_syntax;
            let at = text.rfind(spelled).unwrap();
            for (ordinary, expected) in [(vec![], templated), (vec![at..at + spelled.len()], requested)] {
                let rendered = RenderedPrompt {
                    message_boundaries: Vec::new(),
                    image_sources: vec![],
                    image_checkpoint_hints: vec![],
                    ordinary,
                    text: text.into(),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hi"})],
                    options.as_object().unwrap(),
                    false,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{text:?} {:?}", rendered.ordinary);
            }
        }
    }

    /// A marker is skipped only when request text spelled all of it. Templates build markers from
    /// request fields (`'<|im_start|>' + message.role`, ` to=` + `message.recipient`); the start
    /// is then the one the same text has when no request ranges are recorded.
    #[test]
    fn markers_built_from_request_fields_give_the_start_of_a_prompt_without_ranges() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{self, Content, Reasoning, ToolBody};
        let frontend = image_frontend();
        let qwen = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let user = json!({"role":"user","content":"Hi"});
        let reply = json!({"role":"assistant","content":"plan"});
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        let start = |syntax: &crate::model::contract::FrontendContract, text: &str, ordinary: Vec<std::ops::Range<usize>>, messages: &[Value], options: Value| {
            let mut config = super::super::tests::config();
            config.contract.frontend = syntax.clone();
            let rendered = RenderedPrompt {
                message_boundaries: Vec::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary,
                text: text.into(),
                token_ids: vec![],
            };
            prepare_output(&config, &frontend, &rendered, messages, options.as_object().unwrap(), false, &[])
                .unwrap()
                .content
                .start
        };
        let span = |text: &str, part: &str| {
            let at = text.rfind(part).unwrap();
            at..at + part.len()
        };
        // ChatML: the role inside the header and the continued message are request text.
        let text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nplan";
        let ordinary = vec![span(text, "Hi"), span(text, "assistant"), span(text, "plan")];
        let continued = json!({"continue_final_message": true});
        for ranges in [vec![], ordinary] {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone(), reply.clone()], continued.clone());
            assert_eq!(actual, Reasoning, "{ranges:?}");
        }
        // Atem: the recipient inside ` to=<recipient><|message|>` is request text.
        for (recipient, expected) in
            [("self", Reasoning), ("user", Content), ("commentary", Content), ("lookup", ToolBody)]
        {
            let text = format!("<|start|>assistant to={recipient}<|message|>");
            let options = json!({"add_generation_prompt": true, "tools": tools});
            for ranges in [vec![], vec![span(&text, recipient)]] {
                let actual = start(&atem, &text, ranges.clone(), &[user.clone()], options.clone());
                assert_eq!(actual, expected, "{text:?} {ranges:?}");
            }
        }
        // A marker inside one longer request range is skipped; one that template bytes complete is not.
        let text = "<|im_start|>assistant\n<think>\nsay: <|im_start|>assistant\n";
        let options = json!({"add_generation_prompt": true});
        let cases: [(Vec<std::ops::Range<usize>>, OutputStart); 3] = [
            (vec![], Content),
            (vec![span(text, "say: <|im_start|>assistant\n")], Reasoning),
            (vec![span(text, "say: <|im_start|>assist")], Content),
        ];
        for (ranges, expected) in cases {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone()], options.clone());
            assert_eq!(actual, expected, "{ranges:?}");
        }
    }

    #[test]
    fn deepseek_layout_owned_and_borrowed_preserve_exact_parity_and_precedence() {
        use crate::frontend::images::{
            DeepseekRowMajorImageSettings, ImageInput, ImageLimits, ImageSettings, ImageSource,
        };
        use crate::model::contract::{ImageSpan, ImageTokenLayout};

        let frontend = image_frontend();
        let placeholder_id = frontend.image_placeholder_token_id().unwrap();
        let profiles = [
            (ImageLayoutKind::Deepseek, ImageSettings::Deepseek4 {}),
            (
                ImageLayoutKind::DeepseekRowMajor,
                ImageSettings::DeepseekRowMajor(DeepseekRowMajorImageSettings {
                    min_pixels: 46656,
                    max_tokens: 1024,
                    max_width_height_ratio: None,
                }),
            ),
        ];

        for (layout, settings) in profiles {
            let initial = ImageProcessor::load(settings.clone(), Default::default()).unwrap();
            let geometry = initial.geometry(64, 64).unwrap();
            let mut config = super::super::tests::config();
            config.limits.max_sequence_tokens = 16_384;
            config.limits.prefill_chunk_size = 4096;
            config.contract.vocabulary = 1000;
            config.contract.input_vocabulary = 1005;
            config.contract.vision = crate::model::VisionCapabilities {
                feature_slots: 4,
                features_per_request: geometry.tokens,
                max_images: 1,
                patches_per_feature: 9,
                patch_capacities: vec![geometry.patches],
            };
            let syntax = &mut config.contract.frontend;
            syntax.image_layout = Some(layout);
            syntax.position_dimensions = 0;
            syntax.rejected_tokens.clear();
            syntax.image_tokens = Some(ImageTokenLayout {
                feature_token: match layout {
                    ImageLayoutKind::Deepseek => 1002,
                    ImageLayoutKind::DeepseekRowMajor => 1001,
                    _ => unreachable!(),
                },
                span: match layout {
                    ImageLayoutKind::Deepseek => Some(ImageSpan {
                        start_token: 1000,
                        end_token: 1004,
                        max_tokens: 4096,
                        interior_tokens: vec![1003],
                        unscoped_tokens: vec![1001],
                    }),
                    ImageLayoutKind::DeepseekRowMajor => Some(ImageSpan {
                        start_token: 1000,
                        end_token: 1003,
                        max_tokens: 4096,
                        interior_tokens: vec![1002],
                        unscoped_tokens: vec![],
                    }),
                    _ => unreachable!(),
                },
            });
            let limits = ImageLimits {
                max_images: 16,
                max_total_patches: 16 * geometry.patches,
                max_patches_per_image: geometry.patches,
                patches_per_feature: 9,
                ..Default::default()
            };
            let processor = ImageProcessor::load(settings, limits).unwrap();

            // 1. Text-only zero-copy move: same allocation pointer, exact `-1` indices.
            let text_tokens: Vec<u32> = (0..4096u32).map(|i| 32 + (i % 64)).collect();
            let mut owned_rendered = RenderedPrompt {
                message_boundaries: vec![128, 2048],
                token_ids: text_tokens.clone(),
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let original_ptr = owned_rendered.token_ids.as_ptr();
            let borrowed_rendered = RenderedPrompt {
                message_boundaries: vec![128, 2048],
                token_ids: text_tokens,
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let owned_out = prepare_image_inputs_owned(
                &config,
                &frontend,
                Some(&processor),
                &mut owned_rendered,
                vec![],
            )
            .unwrap();
            let borrowed_out = prepare_image_inputs(
                &config,
                &frontend,
                Some(&processor),
                &borrowed_rendered,
                vec![],
            )
            .unwrap();
            assert_eq!(owned_out.tokens.as_ptr(), original_ptr, "{layout:?}: expected zero-copy move");
            assert_eq!(owned_out.tokens, borrowed_out.tokens);
            assert_eq!(owned_out.data.vision_token_indices, vec![-1; 4096]);
            assert_eq!(owned_out.data.positions, borrowed_out.data.positions);
            assert_eq!(owned_out.data.vision_token_indices, borrowed_out.data.vision_token_indices);
            assert_eq!(owned_out.data.spans, borrowed_out.data.spans);
            assert!(owned_out.token_expansions.is_empty());

            // 2. Exact error precedence: out-of-vocab beats placeholder-count mismatch even when
            //    the unmatched placeholder appears earlier in the prompt.
            let mut both_errors = RenderedPrompt {
                message_boundaries: vec![],
                token_ids: vec![placeholder_id, 65, 1000],
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let err = prepare_image_inputs_owned(
                &config,
                &frontend,
                Some(&processor),
                &mut both_errors,
                vec![],
            )
            .err()
            .unwrap()
            .to_string();
            assert!(err.contains("invalid DeepSeek image placeholder or prompt vocabulary"), "{err}");

            let mut count_err = RenderedPrompt {
                message_boundaries: vec![],
                token_ids: vec![65, placeholder_id, 66],
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let err = prepare_image_inputs_owned(
                &config,
                &frontend,
                Some(&processor),
                &mut count_err,
                vec![],
            )
            .err()
            .unwrap()
            .to_string();
            assert!(err.contains("image placeholder count does not match input images"), "{err}");

            // 3. Multi-image parity covering adjacent placeholders and all position % 4 phases.
            let mut multi_tokens = vec![65, 66, placeholder_id, placeholder_id, 67, placeholder_id, 68];
            multi_tokens.extend(std::iter::repeat_n(69u32, 3));
            multi_tokens.push(placeholder_id);
            let make_inputs = || -> Vec<ImageInput> {
                (0..4u8)
                    .map(|i| {
                        let image = RgbImage::new(64, 64, vec![i; 64 * 64 * 3]).unwrap();
                        let description = processor.describe_image(&image).unwrap();
                        ImageInput {
                            description,
                            source: ImageSource::Decoded(std::sync::Arc::new(image)),
                        }
                    })
                    .collect()
            };
            let mut multi_owned = RenderedPrompt {
                message_boundaries: vec![],
                token_ids: multi_tokens.clone(),
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let multi_borrowed = RenderedPrompt {
                message_boundaries: vec![],
                token_ids: multi_tokens,
                text: String::new(),
                image_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
            };
            let a = prepare_image_inputs_owned(
                &config,
                &frontend,
                Some(&processor),
                &mut multi_owned,
                make_inputs(),
            )
            .unwrap();
            let b = prepare_image_inputs(
                &config,
                &frontend,
                Some(&processor),
                &multi_borrowed,
                make_inputs(),
            )
            .unwrap();
            assert_eq!(a.tokens, b.tokens, "{layout:?}");
            assert_eq!(a.data.positions, b.data.positions, "{layout:?}");
            assert_eq!(a.data.vision_token_indices, b.data.vision_token_indices, "{layout:?}");
            assert_eq!(a.data.spans, b.data.spans, "{layout:?}");
            assert_eq!(a.token_expansions, b.token_expansions, "{layout:?}");
            assert_eq!(a.conditioning, b.conditioning, "{layout:?}");
            assert_eq!(a.conditioned_inputs.len(), 4, "{layout:?}");
        }
    }

    #[test]
    fn prepare_output_taking_options_preserves_tools_fallback_semantics() {
        let frontend = image_frontend();
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract = serde_json::from_str(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap();
        config.contract.frontend = prepared.frontend;
        let rendered = RenderedPrompt {
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
            text: "<｜User｜>Hi<｜Assistant｜><think>".into(),
            token_ids: vec![],
        };
        let messages = [json!({"role": "user", "content": "Hi"})];
        let tool_list = json!([
            {"type": "function", "function": {"name": "search", "description": "find files", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "edit", "description": "patch code", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
        ]);

        // Array moved out of `options`, leaving sibling keys intact.
        let mut opts_array = json!({"add_generation_prompt": true, "continue_final_message": false, "tools": tool_list})
            .as_object()
            .unwrap()
            .clone();
        let ref_out = prepare_output(&config, &frontend, &rendered, &messages, &opts_array, false, &[]).unwrap();
        let fast_out = prepare_output_taking_options(&config, &frontend, &rendered, &messages, &mut opts_array, false, &[]).unwrap();
        assert_eq!(fast_out.content.start, ref_out.content.start);
        assert_eq!(fast_out.content.tools, ref_out.content.tools);
        assert_eq!(fast_out.control_tokens, ref_out.control_tokens);
        assert!(!opts_array.contains_key("tools"));
        assert_eq!(opts_array.get("add_generation_prompt"), Some(&Value::Bool(true)));
        assert_eq!(opts_array.get("continue_final_message"), Some(&Value::Bool(false)));

        // Explicit non-array `tools: null` must yield empty tools without falling back.
        let mut opts_null = json!({"add_generation_prompt": true, "tools": null})
            .as_object()
            .unwrap()
            .clone();
        let ref_null = prepare_output(&config, &frontend, &rendered, &messages, &opts_null, false, &[]).unwrap();
        let fast_null = prepare_output_taking_options(&config, &frontend, &rendered, &messages, &mut opts_null, false, &[]).unwrap();
        assert!(ref_null.content.tools.is_empty());
        assert!(fast_null.content.tools.is_empty());
        assert!(!opts_null.contains_key("tools"));

        // Absent `tools` matches `prepare_output` fallback.
        let mut opts_absent = json!({"add_generation_prompt": true})
            .as_object()
            .unwrap()
            .clone();
        let ref_absent = prepare_output(&config, &frontend, &rendered, &messages, &opts_absent, false, &[]).unwrap();
        let fast_absent = prepare_output_taking_options(&config, &frontend, &rendered, &messages, &mut opts_absent, false, &[]).unwrap();
        assert_eq!(fast_absent.content.tools, ref_absent.content.tools);
    }

    #[test]
    fn validate_continuation_prompt_data_fast_paths_preserve_all_span_and_feature_guards() {
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let mut config = super::super::tests::config();
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 16,
            max_images: 4,
            patches_per_feature: 9,
            patch_capacities: vec![144],
        };
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 1002,
            span: Some(ImageSpan {
                start_token: 1000,
                end_token: 1004,
                max_tokens: 64,
                interior_tokens: vec![1003],
                unscoped_tokens: vec![1001],
            }),
        });

        // 1. All-`-1` vision fast path accepts clean text + unscoped token (`1001` lies inside
        //    `min_scoped..=max_scoped = 1000..=1004`!) and rejects stray feature/interior/start/end tokens.
        let clean_tokens = vec![10, 20, 1001, 30, 40];
        let clean_data = PromptData {
            vision_token_indices: vec![-1; clean_tokens.len()],
            ..Default::default()
        };
        super::super::validate_prompt_data(&config, &clean_tokens, &clean_data).unwrap();

        for (bad_tok, expected_err) in [
            (1002u32, "image feature tokens do not match"),
            (1000u32, "image token spans do not match"),
            (1003u32, "image token spans do not match"),
            (1004u32, "image token spans do not match"),
        ] {
            let mut bad_tokens = clean_tokens.clone();
            bad_tokens[3] = bad_tok;
            let err = super::super::validate_prompt_data(&config, &bad_tokens, &clean_data)
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected_err), "tok={bad_tok}: {err}");
        }

        // 2. Multi-span monotonic cursor accepts tokens inside both spans and rejects a stray
        //    scoped token positioned before span 0, between spans 0..1, or after span 1.
        // Layout: [10, (1000, 1002, 1003, 1004), 20, 30, (1000, 1002, 1004), 40]
        let spanned_tokens = vec![10, 1000, 1002, 1003, 1004, 20, 30, 1000, 1002, 1004, 40];
        let spanned_data = PromptData {
            vision_token_indices: vec![-1, -1, 0, -1, -1, -1, -1, -1, 1, -1, -1],
            spans: vec![1..5, 7..10],
            ..Default::default()
        };
        super::super::validate_prompt_data(&config, &spanned_tokens, &spanned_data).unwrap();

        for stray_pos in [0usize, 5, 6, 10] {
            let mut bad = spanned_tokens.clone();
            bad[stray_pos] = 1003;
            let err = super::super::validate_prompt_data(&config, &bad, &spanned_data)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("image token spans do not match"),
                "pos={stray_pos}: {err}"
            );
        }

        // 3. Invalid `-2` vision index is caught before feature-token validation.
        let mut bad_idx = clean_data.clone();
        bad_idx.vision_token_indices[2] = -2;
        let err = super::super::validate_prompt_data(&config, &clean_tokens, &bad_idx)
            .unwrap_err()
            .to_string();
        assert!(err.contains("prompt arrays violate prepared geometry"), "{err}");
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_deepseek_layout_and_prepare_output_18k_65k() {
        use crate::frontend::images::{
            DeepseekRowMajorImageSettings, ImageInput, ImageLimits, ImageSettings, ImageSource,
        };
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        use std::hint::black_box;
        use std::time::Instant;

        fn legacy_deepseek_prepare(
            vocabulary: usize,
            placeholder: u32,
            token_ids: &[u32],
            images: usize,
        ) -> Result<(Vec<u32>, Vec<i32>)> {
            if token_ids.iter().any(|t| *t as usize >= vocabulary) {
                return Err("invalid DeepSeek image placeholder or prompt vocabulary".into());
            }
            if token_ids.iter().filter(|t| **t == placeholder).count() != images {
                return Err("image placeholder count does not match input images".into());
            }
            let mut tokens = Vec::new();
            let mut vision_token_indices = Vec::new();
            for token in token_ids {
                tokens.push(*token);
                vision_token_indices.push(-1);
            }
            Ok((tokens, vision_token_indices))
        }

        let frontend = image_frontend();
        let placeholder_id = frontend.image_placeholder_token_id().unwrap();
        let settings = ImageSettings::DeepseekRowMajor(DeepseekRowMajorImageSettings {
            min_pixels: 46656,
            max_tokens: 1024,
            max_width_height_ratio: None,
        });
        let initial = ImageProcessor::load(settings.clone(), Default::default()).unwrap();
        let geometry = initial.geometry(256, 256).unwrap();
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract = serde_json::from_str(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap();
        config.contract.frontend = prepared.frontend;
        config.limits.max_sequence_tokens = 131_072;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 129_280;
        config.contract.input_vocabulary = 129_285;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: geometry.tokens,
            max_images: 4,
            patches_per_feature: 9,
            patch_capacities: vec![geometry.patches],
        };
        config.contract.frontend.image_layout = Some(ImageLayoutKind::DeepseekRowMajor);
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.rejected_tokens.clear();
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 129_281,
            span: Some(ImageSpan {
                start_token: 129_280,
                end_token: 129_283,
                max_tokens: 4096,
                interior_tokens: vec![129_282],
                unscoped_tokens: vec![],
            }),
        });
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_images: 16,
                max_total_patches: 16 * geometry.patches,
                max_patches_per_image: geometry.patches,
                patches_per_feature: 9,
                ..Default::default()
            },
        )
        .unwrap();

        // 20 realistic coding-agent tools (~36 KB JSON schema payload)
        let tools_vec: Vec<Value> = (0..20)
            .map(|i| {
                let mut props = Map::new();
                for p in 0..8 {
                    props.insert(
                        format!("param_{p}"),
                        json!({
                            "type": "string",
                            "description": format!("Detailed schema guidance for tool {i} argument {p} in agentic coding workflows.")
                        }),
                    );
                }
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("agent_tool_{i}"),
                        "description": format!("Execute agent tool #{i} across repository files and return structured diagnostics."),
                        "parameters": {
                            "type": "object",
                            "properties": props,
                            "required": ["param_0", "param_1"]
                        }
                    }
                })
            })
            .collect();
        let messages = [json!({"role": "user", "content": "Investigate issue"})];

        for &len in &[18_432usize, 65_536usize] {
            let base_tokens: Vec<u32> = (0..len as u32).map(|i| 32 + (i % 64)).collect();
            let iters = if len <= 20_000 { 200 } else { 80 };
            let mut old_us = Vec::with_capacity(5);
            let mut new_us = Vec::with_capacity(5);
            for _ in 0..5 {
                let old_inputs: Vec<(RenderedPrompt, Map<String, Value>)> = (0..iters)
                    .map(|_| {
                        (
                            RenderedPrompt {
                                message_boundaries: vec![1024, 4096, 12288],
                                token_ids: base_tokens.clone(),
                                text: "<｜User｜>Investigate<｜Assistant｜><think>".into(),
                                image_sources: vec![],
                                image_checkpoint_hints: vec![],
                                ordinary: vec![],
                            },
                            json!({"add_generation_prompt": true, "tools": tools_vec.clone()})
                                .as_object()
                                .unwrap()
                                .clone(),
                        )
                    })
                    .collect();
                // Measure legacy 3-pass unallocated DeepSeek prepare + prepare_output deep-cloning 20 tools
                let t0 = Instant::now();
                let mut sink = 0usize;
                for (rendered, opts) in &old_inputs {
                    let out = prepare_output(&config, &frontend, rendered, &messages, opts, false, &[]).unwrap();
                    let (toks, idx) = legacy_deepseek_prepare(
                        config.contract.vocabulary,
                        placeholder_id,
                        &rendered.token_ids,
                        0,
                    )
                    .unwrap();
                    let data = PromptData {
                        vision_token_indices: idx,
                        ..Default::default()
                    };
                    super::super::validate_prompt_data(&config, &toks, &data).unwrap();
                    validate_conditioned_inputs(&config, &toks, &data, &[]).unwrap();
                    sink = sink.wrapping_add(
                        toks.len() + data.vision_token_indices.len() + out.content.tools.len(),
                    );
                }
                black_box(sink);
                old_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                drop(old_inputs);

                let mut new_inputs: Vec<(RenderedPrompt, Map<String, Value>)> = (0..iters)
                    .map(|_| {
                        (
                            RenderedPrompt {
                                message_boundaries: vec![1024, 4096, 12288],
                                token_ids: base_tokens.clone(),
                                text: "<｜User｜>Investigate<｜Assistant｜><think>".into(),
                                image_sources: vec![],
                                image_checkpoint_hints: vec![],
                                ordinary: vec![],
                            },
                            json!({"add_generation_prompt": true, "tools": tools_vec.clone()})
                                .as_object()
                                .unwrap()
                                .clone(),
                        )
                    })
                    .collect();
                // Measure optimized prepare_output_taking_options + owned zero-copy DeepSeek prepare
                let t1 = Instant::now();
                let mut sink2 = 0usize;
                for (rendered, opts) in &mut new_inputs {
                    let out = prepare_output_taking_options(
                        &config,
                        &frontend,
                        rendered,
                        &messages,
                        opts,
                        false,
                        &[],
                    )
                    .unwrap();
                    let prep = prepare_image_inputs_owned(
                        &config,
                        &frontend,
                        Some(&processor),
                        rendered,
                        vec![],
                    )
                    .unwrap();
                    sink2 = sink2.wrapping_add(
                        prep.tokens.len() + prep.data.vision_token_indices.len() + out.content.tools.len(),
                    );
                }
                black_box(sink2);
                new_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            old_us.sort_by(f64::total_cmp);
            new_us.sort_by(f64::total_cmp);
            println!(
                "BENCH_PROMPT_LAYOUT_TOOLS(len={len}, tools=20): old={:.2}us new={:.2}us speedup={:.2}x",
                old_us[2],
                new_us[2],
                old_us[2] / new_us[2]
            );
        }

        // Also benchmark pure prepare_image_inputs_owned vs legacy on 18k text + 2 images.
        let mut img_tokens: Vec<u32> = (0..18_432u32).map(|i| 32 + (i % 64)).collect();
        img_tokens[4096] = placeholder_id;
        img_tokens[12288] = placeholder_id;
        let img = RgbImage::new(256, 256, vec![42; 256 * 256 * 3]).unwrap();
        let desc = processor.describe_image(&img).unwrap();
        let make_two = || -> Vec<ImageInput> {
            vec![
                ImageInput {
                    description: desc.clone(),
                    source: ImageSource::Decoded(std::sync::Arc::new(img.clone())),
                },
                ImageInput {
                    description: desc.clone(),
                    source: ImageSource::Decoded(std::sync::Arc::new(img.clone())),
                },
            ]
        };
        let mut img_times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t = Instant::now();
            let mut sink = 0usize;
            for _ in 0..200 {
                let mut rendered = RenderedPrompt {
                    message_boundaries: vec![],
                    token_ids: img_tokens.clone(),
                    text: String::new(),
                    image_sources: vec![],
                    image_checkpoint_hints: vec![],
                    ordinary: vec![],
                };
                let prep = prepare_image_inputs_owned(
                    &config,
                    &frontend,
                    Some(&processor),
                    &mut rendered,
                    make_two(),
                )
                .unwrap();
                sink = sink.wrapping_add(prep.tokens.len());
            }
            black_box(sink);
            img_times.push(t.elapsed().as_secs_f64() * 1e6 / 200.0);
        }
        img_times.sort_by(f64::total_cmp);
        println!("BENCH_DEEPSEEK_LAYOUT_2IMG(len=18432): new={:.2}us", img_times[2]);
    }
}

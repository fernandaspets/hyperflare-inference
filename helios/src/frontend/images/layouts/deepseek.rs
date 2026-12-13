/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::model::PromptData;
use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageProcessor, ImageDescription},
    },
    model::PreparedInput,
};

type PushBlockFn = fn(usize, usize, usize, usize, usize, &mut Vec<u32>, &mut Vec<i32>) -> usize;

fn push_image_block(
    vocabulary: usize,
    height: usize,
    width: usize,
    position: usize,
    feature_offset: usize,
    tokens: &mut Vec<u32>,
    indices: &mut Vec<i32>,
) -> usize {
    let base = vocabulary as u32;
    let padding = 3 - position % 4;
    tokens.extend(std::iter::repeat_n(base + 1, padding));
    indices.extend(std::iter::repeat_n(-1, padding));
    tokens.push(base);
    indices.push(-1);
    let rows = height.next_multiple_of(2);
    for pair in 0..rows / 2 {
        for column in 0..=width {
            for row in pair * 2..pair * 2 + 2 {
                let feature = row < height && column < width;
                tokens.push(
                    base + if row >= height {
                        1
                    } else if feature {
                        2
                    } else {
                        3
                    },
                );
                indices.push(if feature {
                    (feature_offset + row * width + column) as i32
                } else {
                    -1
                });
            }
        }
    }
    let last = rows / 2 * (width + 1) % 2 * 2;
    tokens.extend(std::iter::repeat_n(base + 1, last));
    indices.extend(std::iter::repeat_n(-1, last));
    tokens.push(base + 4);
    indices.push(-1);
    padding
}

pub(crate) fn prepare_input(
    vocabulary: usize,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    prepare(
        vocabulary,
        frontend,
        processor,
        &rendered.token_ids,
        None,
        images,
        push_image_block,
        false,
    )
}

pub(crate) fn prepare_input_owned(
    vocabulary: usize,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &mut RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let owned = std::mem::take(&mut rendered.token_ids);
    let result = prepare(
        vocabulary,
        frontend,
        processor,
        &[],
        Some(owned),
        images,
        push_image_block,
        false,
    );
    result
}

pub(crate) fn prepare_row_major_input(
    vocabulary: usize,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    prepare(
        vocabulary,
        frontend,
        processor,
        &rendered.token_ids,
        None,
        images,
        push_row_major_block,
        true,
    )
}

pub(crate) fn prepare_row_major_input_owned(
    vocabulary: usize,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &mut RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let owned = std::mem::take(&mut rendered.token_ids);
    prepare(
        vocabulary,
        frontend,
        processor,
        &[],
        Some(owned),
        images,
        push_row_major_block,
        true,
    )
}

fn push_row_major_block(
    vocabulary: usize,
    height: usize,
    width: usize,
    _position: usize,
    feature_offset: usize,
    tokens: &mut Vec<u32>,
    indices: &mut Vec<i32>,
) -> usize {
    // Input-only IDs carry the type; the graph replaces every image embedding.
    let base = vocabulary as u32;
    tokens.push(base);
    indices.push(-1);
    for row in 0..height {
        for column in 0..width {
            tokens.push(base + 1);
            indices.push((feature_offset + row * width + column) as i32);
        }
        tokens.push(base + 2);
        indices.push(-1);
    }
    tokens.push(base + 3);
    indices.push(-1);
    0
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    vocabulary: usize,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    borrowed_tokens: &[u32],
    owned_tokens: Option<Vec<u32>>,
    images: &[ImageDescription],
    push_block: PushBlockFn,
    row_major: bool,
) -> Result<PreparedInput> {
    let token_ids: &[u32] = owned_tokens.as_deref().unwrap_or(borrowed_tokens);
    let placeholder = frontend.image_placeholder_token_id()?;
    // Single-pass validation preserving exact error precedence: out-of-vocabulary
    // tokens are rejected before placeholder-count mismatches.
    let mut placeholder_count = 0usize;
    for &token in token_ids {
        if token as usize >= vocabulary {
            return Err("invalid DeepSeek image placeholder or prompt vocabulary".into());
        }
        if token == placeholder {
            placeholder_count += 1;
        }
    }
    if placeholder_count != images.len() {
        return Err("image placeholder count does not match input images".into());
    }
    // Fast path for text-only prompts on vision-enabled DeepSeek cores: zero-copy
    // token ownership transfer (when owned) and a single allocation for `-1` indices.
    if images.is_empty() {
        let len = token_ids.len();
        let tokens = match owned_tokens {
            Some(tokens) => tokens,
            None => borrowed_tokens.to_vec(),
        };
        return Ok(PreparedInput {
            tokens,
            token_expansions: Vec::new(),
            data: PromptData {
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioning: Vec::new(),
            conditioned_inputs: Vec::new(),
        });
    }
    let processed = processor
        .ok_or("image processing is unavailable")?
        .describe_inputs(images)?;
    let extra_capacity: usize = processed
        .geometry
        .iter()
        .map(|geometry| {
            let height = (geometry.grid_thw[1] as usize).div_ceil(3);
            let width = (geometry.grid_thw[2] as usize).div_ceil(3);
            if row_major {
                height.saturating_mul(width + 1).saturating_add(1)
            } else {
                height
                    .next_multiple_of(2)
                    .saturating_mul(width + 1)
                    .saturating_add(6)
            }
        })
        .fold(0usize, usize::saturating_add);
    let cap = token_ids.len().saturating_add(extra_capacity);
    let mut tokens = Vec::with_capacity(cap);
    let mut data = PromptData {
        vision_token_indices: Vec::with_capacity(cap),
        spans: Vec::with_capacity(images.len()),
        ..Default::default()
    };
    let mut conditioning = Vec::with_capacity(images.len());
    let mut token_expansions = Vec::with_capacity(images.len());
    let mut image_index = 0;
    let mut feature_offset = 0;
    let mut run_start = 0;
    for (source_index, &token) in token_ids.iter().enumerate() {
        if token != placeholder {
            continue;
        }
        if run_start < source_index {
            let run = &token_ids[run_start..source_index];
            tokens.extend_from_slice(run);
            data.vision_token_indices
                .resize(data.vision_token_indices.len() + run.len(), -1);
        }
        let source = &images[image_index];
        let geometry = &processed.geometry[image_index];
        let start = tokens.len();
        let padding = push_block(
            vocabulary,
            (geometry.grid_thw[1] as usize).div_ceil(3),
            (geometry.grid_thw[2] as usize).div_ceil(3),
            start,
            feature_offset,
            &mut tokens,
            &mut data.vision_token_indices,
        );
        data.spans.push(start + padding..tokens.len());
        conditioning.push(ConditioningEvent {
            position: start as u64,
            identity: source.identity,
        });
        feature_offset += geometry.tokens;
        image_index += 1;
        token_expansions.push((source_index, tokens.len() - start - 1));
        run_start = source_index + 1;
    }
    if run_start < token_ids.len() {
        let run = &token_ids[run_start..];
        tokens.extend_from_slice(run);
        data.vision_token_indices
            .resize(data.vision_token_indices.len() + run.len(), -1);
    }
    Ok(PreparedInput {
        tokens,
        token_expansions,
        data,
        conditioning,
        conditioned_inputs: vec![],
    })
}

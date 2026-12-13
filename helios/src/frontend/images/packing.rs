/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Image-layout tensors consumed through prepared semantic bindings.
use super::ProcessedImages;
use crate::{
    Result,
    execution::Dtype,
    model::{ModelConfig, contract::ImageLayoutKind, inputs::UploadBatch},
    scheduler::RequestHandle,
};

pub(crate) fn tensor_layout(
    kind: ImageLayoutKind,
    name: &str,
    patches: usize,
) -> Result<(Dtype, usize)> {
    use Dtype::{Float32, Int32, Int64};
    let layout = match (kind, name) {
        (ImageLayoutKind::Qwen | ImageLayoutKind::Mimo, "vision_pixel_values") => {
            (Float32, patches * 1536)
        }
        (
            ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor | ImageLayoutKind::Moonvit | ImageLayoutKind::Step,
            "vision_pixel_values",
        ) => (Float32, patches * 588),
        (ImageLayoutKind::Bracketed, "vision_pixel_values") => (Float32, patches * 1176),
        (ImageLayoutKind::Radio, "vision_pixel_values") => (Float32, patches * 768),
        (ImageLayoutKind::Glm, "vision_pixel_values") => (Float32, patches * 1176),
        (ImageLayoutKind::ClassToken, "vision_pixel_values") => (Float32, patches * 1200),
        // One class-token row precedes each image's patch positions.
        (ImageLayoutKind::ClassToken, "vision_position_ids") => (Int64, (patches + 1) * 2),
        (_, "vision_position_ids") => (Int64, patches * 2),
        (ImageLayoutKind::Step, "vision_cu_seqlens") => (Int32, super::step::MAX_VIEWS + 1),
        (_, "vision_cu_seqlens") => (Int32, 2),
        (_, "vision_num_patches" | "vision_feature_offset") => (Int32, 1),
        (
            ImageLayoutKind::Bracketed | ImageLayoutKind::Mimo
            | ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken,
            "vision_num_features",
        ) => (Int32, 1),
        (
            ImageLayoutKind::Qwen
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken,
            "vision_interpolation_indices",
        ) => (Int64, patches * 4),
        (
            ImageLayoutKind::Qwen
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken,
            "vision_interpolation_weights",
        ) => (Float32, patches * 4),
        (ImageLayoutKind::Mimo, "vision_column_indices" | "vision_row_indices") => {
            (Int32, patches / 4)
        }
        (
            ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor | ImageLayoutKind::Moonvit | ImageLayoutKind::Radio,
            "vision_merge_indices",
        ) => (Int32, patches),
        (ImageLayoutKind::Step, "vision_downsample1_indices") => (Int32, patches / 4 * 9),
        (ImageLayoutKind::Step, "vision_downsample2_indices") => (Int32, patches / 16 * 9),
        _ => return Err(format!("image layout has no tensor {name}").into()),
    };
    Ok(layout)
}

#[cfg(test)]
pub(crate) fn prepare(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let validated = validate(config, handle, images, image, destination_feature_offset)?;
    let mut staging = UploadBatch::default();
    validated.write_all(&mut staging);
    Ok(staging)
}

enum LayoutExtra {
    Qwen,
    Glm,
    Bracketed,
    ClassToken,
    Deepseek { h: usize, w: usize, actual: usize },
    SpatialMerge { h: usize, w: usize },
    Mimo { h: usize, w: usize },
    Step { local: usize },
}

/// Validated, zero-copy view of one image's tensors ready to write directly into an
/// [`UploadBatch`] without allocating an intermediate staging copy.
pub(crate) struct ValidatedVision<'a> {
    pixels: &'a [f32],
    positions: &'a [[i64; 2]],
    interp_indices: Option<&'a [[i64; 4]]>,
    interp_weights: Option<&'a [[f32; 4]]>,
    patches: usize,
    tokens: usize,
    destination_feature_offset: usize,
    extra: LayoutExtra,
}

pub(crate) fn validate<'a>(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &'a ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<ValidatedVision<'a>> {
    let geometry = images.geometry.get(image).ok_or("missing scheduled image")?;
    if destination_feature_offset
        .checked_add(geometry.tokens)
        .is_none_or(|end| end > config.contract.vision.features_per_request)
    {
        return Err("invalid destination vision feature extent".into());
    }
    i32::try_from(destination_feature_offset)
        .map_err(|_| "vision feature offset exceeds int32")?;
    let layout = config
        .contract
        .frontend
        .image_layout
        .ok_or("image layout is not prepared")?;
    let start: usize = images.geometry[..image].iter().map(|g| g.patches).sum();
    let end = start + geometry.patches;
    match layout {
        ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor => {
            let h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
            let w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
            let capacity = *config
                .contract
                .vision
                .patch_capacities
                .last()
                .ok_or("missing vision capacities")?;
            let actual = h
                .checked_mul(w)
                .filter(|n| *n > 0 && *n <= capacity)
                .ok_or("invalid vision grid")?;
            if geometry.patches > capacity
                || geometry.patches != h.div_ceil(3) * w.div_ceil(3) * 9
                || geometry.tokens != geometry.patches / 9
                || end / 9 > config.contract.vision.features_per_request
                || handle.slot as usize >= config.limits.max_active
                || handle.generation == 0
                || handle.generation > i64::MAX as u64
            {
                return Err("invalid DeepSeek vision graph extent".into());
            }
            let pixels = images
                .pixel_values
                .get(start * 588..end * 588)
                .ok_or("truncated vision pixels")?;
            let positions = images
                .position_ids
                .get(start..end)
                .ok_or("truncated vision positions")?;
            Ok(ValidatedVision {
                pixels,
                positions,
                interp_indices: None,
                interp_weights: None,
                patches: geometry.patches,
                tokens: geometry.tokens,
                destination_feature_offset,
                extra: LayoutExtra::Deepseek { h, w, actual },
            })
        }
        ImageLayoutKind::Qwen
        | ImageLayoutKind::Glm
        | ImageLayoutKind::Moonvit
        | ImageLayoutKind::Radio
        | ImageLayoutKind::Step => {
            let extra = match layout {
                ImageLayoutKind::Moonvit | ImageLayoutKind::Radio => {
                    let h =
                        usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
                    let w =
                        usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
                    let max_side = if layout == ImageLayoutKind::Radio {
                        13312
                    } else {
                        512
                    };
                    if h == 0
                        || w == 0
                        || h > max_side
                        || w > max_side
                        || h % 2 != 0
                        || w % 2 != 0
                        || geometry.grid_thw[0] != 1
                        || h.checked_mul(w) != Some(geometry.patches)
                        || geometry.tokens != geometry.patches / 4
                    {
                        return Err("invalid spatial merge vision grid".into());
                    }
                    LayoutExtra::SpatialMerge { h, w }
                }
                ImageLayoutKind::Step => {
                    let ny =
                        usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid crop rows")?;
                    let nx = usize::try_from(geometry.grid_thw[2])
                        .map_err(|_| "invalid crop columns")?;
                    let local = ny
                        .checked_mul(nx)
                        .filter(|n| *n < super::step::MAX_VIEWS)
                        .ok_or("too many image crops")?;
                    if geometry.grid_thw[0] != 1
                        || (nx == 0) != (ny == 0)
                        || geometry.patches != local * 1296 + 2704
                        || geometry.tokens != geometry.patches / 16
                    {
                        return Err("invalid Step image geometry".into());
                    }
                    LayoutExtra::Step { local }
                }
                ImageLayoutKind::Glm => LayoutExtra::Glm,
                _ => LayoutExtra::Qwen,
            };
            let pixel_width = match layout {
                ImageLayoutKind::Moonvit | ImageLayoutKind::Step => 588,
                ImageLayoutKind::Radio => 768,
                ImageLayoutKind::Glm => 1176,
                _ => 1536,
            };
            if geometry.patches == 0
                || geometry.patches
                    > *config
                        .contract
                        .vision
                        .patch_capacities
                        .last()
                        .ok_or("missing vision capacities")?
                || end / config.contract.vision.patches_per_feature
                    > config.contract.vision.features_per_request
                || handle.slot as usize >= config.limits.max_active
                || handle.generation == 0
                || handle.generation > i64::MAX as u64
            {
                return Err("invalid vision graph input extent".into());
            }
            let pixels = images
                .pixel_values
                .get(start * pixel_width..end * pixel_width)
                .ok_or("truncated vision pixels")?;
            let (interp_indices, interp_weights) = if layout != ImageLayoutKind::Glm {
                (
                    Some(
                        images
                            .interpolation_indices
                            .get(start..end)
                            .ok_or("truncated vision interpolation indices")?,
                    ),
                    Some(
                        images
                            .interpolation_weights
                            .get(start..end)
                            .ok_or("truncated vision interpolation weights")?,
                    ),
                )
            } else {
                (None, None)
            };
            let positions = images
                .position_ids
                .get(start..end)
                .ok_or("truncated vision positions")?;
            Ok(ValidatedVision {
                pixels,
                positions,
                interp_indices,
                interp_weights,
                patches: geometry.patches,
                tokens: geometry.tokens,
                destination_feature_offset,
                extra,
            })
        }
        ImageLayoutKind::Mimo => {
            let h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
            let w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
            if h == 0
                || w == 0
                || h % 2 != 0
                || w % 2 != 0
                || geometry.grid_thw[0] != 1
                || geometry.patches > 16384
                || h.checked_mul(w) != Some(geometry.patches)
                || geometry.tokens != geometry.patches / 4
                || end / 4 > config.contract.vision.features_per_request
                || handle.slot as usize >= config.limits.max_active
                || handle.generation == 0
                || handle.generation > i64::MAX as u64
            {
                return Err("invalid MiMo vision graph extent".into());
            }
            let pixels = images
                .pixel_values
                .get(start * 1536..end * 1536)
                .ok_or("truncated vision pixels")?;
            let positions = images
                .position_ids
                .get(start..end)
                .ok_or("truncated vision positions")?;
            Ok(ValidatedVision {
                pixels,
                positions,
                interp_indices: None,
                interp_weights: None,
                patches: geometry.patches,
                tokens: geometry.tokens,
                destination_feature_offset,
                extra: LayoutExtra::Mimo { h, w },
            })
        }
        ImageLayoutKind::Bracketed => {
            let [t, h, w] = geometry.grid_thw;
            if t != 1
                || h <= 0
                || w <= 0
                || h % 2 != 0
                || w % 2 != 0
                || (h as usize).checked_mul(w as usize) != Some(geometry.patches)
                || geometry.tokens != geometry.patches / 4
                || config.contract.vision.patches_per_feature != 4
                || geometry.patches
                    > *config
                        .contract
                        .vision
                        .patch_capacities
                        .last()
                        .ok_or("missing vision capacities")?
                || handle.slot as usize >= config.limits.max_active
                || handle.generation == 0
                || handle.generation > i64::MAX as u64
            {
                return Err("invalid temporal patch-merge image extent".into());
            }
            let pixels = images
                .pixel_values
                .get(start * 1176..end * 1176)
                .ok_or("truncated vision pixels")?;
            let positions = images
                .position_ids
                .get(start..end)
                .ok_or("truncated vision positions")?;
            Ok(ValidatedVision {
                pixels,
                positions,
                interp_indices: None,
                interp_weights: None,
                patches: geometry.patches,
                tokens: geometry.tokens,
                destination_feature_offset,
                extra: LayoutExtra::Bracketed,
            })
        }
        ImageLayoutKind::ClassToken => {
            let [t, h, w] = geometry.grid_thw;
            if t != 1
                || h <= 0
                || w <= 0
                || h % 2 != 0
                || w % 2 != 0
                || (h as usize).checked_mul(w as usize) != Some(geometry.patches)
                || geometry.tokens.checked_mul(4) != Some(geometry.patches)
                || config.contract.vision.patches_per_feature != 4
                || geometry.patches
                    > *config
                        .contract
                        .vision
                        .patch_capacities
                        .last()
                        .ok_or("missing vision capacities")?
                || geometry.patches >= i32::MAX as usize
                || handle.slot as usize >= config.limits.max_active
                || handle.generation == 0
                || handle.generation > i64::MAX as u64
            {
                return Err("invalid class-token image extent".into());
            }
            let width = super::padded_grid::FEATURES;
            let pixels = images
                .pixel_values
                .get(start * width..end * width)
                .ok_or("truncated vision pixels")?;
            let positions = images
                .position_ids
                .get(start..end)
                .ok_or("truncated vision positions")?;
            let interp_indices = images
                .interpolation_indices
                .get(start..end)
                .ok_or("truncated vision interpolation indices")?;
            let interp_weights = images
                .interpolation_weights
                .get(start..end)
                .ok_or("truncated vision interpolation weights")?;
            Ok(ValidatedVision {
                pixels,
                positions,
                interp_indices: Some(interp_indices),
                interp_weights: Some(interp_weights),
                patches: geometry.patches,
                tokens: geometry.tokens,
                destination_feature_offset,
                extra: LayoutExtra::ClassToken,
            })
        }
    }
}

impl ValidatedVision<'_> {
    fn tensor_byte_len(&self, name: &str) -> Option<usize> {
        match name {
            "vision_pixel_values" => Some(self.pixels.len() * size_of::<f32>()),
            "vision_position_ids" => match self.extra {
                LayoutExtra::ClassToken => Some((self.positions.len() + 1) * 2 * size_of::<i64>()),
                _ => Some(self.positions.len() * 2 * size_of::<i64>()),
            },
            "vision_interpolation_indices" => self
                .interp_indices
                .map(|s| s.len() * 4 * size_of::<i64>()),
            "vision_interpolation_weights" => self
                .interp_weights
                .map(|s| s.len() * 4 * size_of::<f32>()),
            "vision_cu_seqlens" => match self.extra {
                LayoutExtra::Step { .. } => Some((super::step::MAX_VIEWS + 1) * size_of::<i32>()),
                _ => Some(2 * size_of::<i32>()),
            },
            "vision_num_patches" | "vision_feature_offset" => Some(size_of::<i32>()),
            "vision_num_features" => match self.extra {
                LayoutExtra::Qwen | LayoutExtra::Glm => None,
                _ => Some(size_of::<i32>()),
            },
            "vision_merge_indices" => match self.extra {
                LayoutExtra::Deepseek { .. } | LayoutExtra::SpatialMerge { .. } => {
                    Some(self.patches * size_of::<i32>())
                }
                _ => None,
            },
            "vision_column_indices" | "vision_row_indices" => match self.extra {
                LayoutExtra::Mimo { h, w } => Some((h / 2) * (w / 2) * size_of::<i32>()),
                _ => None,
            },
            "vision_downsample1_indices" => match self.extra {
                LayoutExtra::Step { .. } => Some(self.patches / 4 * 9 * size_of::<i32>()),
                _ => None,
            },
            "vision_downsample2_indices" => match self.extra {
                LayoutExtra::Step { .. } => Some(self.patches / 16 * 9 * size_of::<i32>()),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn write_tensor(
        &self,
        tensor_name: &str,
        buffer_name: &str,
        max_bytes: usize,
        staging: &mut UploadBatch,
    ) -> Result<()> {
        let byte_len = self
            .tensor_byte_len(tensor_name)
            .ok_or("image layout did not produce a required tensor")?;
        if byte_len > max_bytes {
            return Err("image tensor exceeds prepared graph capacity".into());
        }
        self.write_tensor_unchecked(tensor_name, buffer_name, staging);
        Ok(())
    }

    fn write_tensor_unchecked(
        &self,
        tensor_name: &str,
        buffer_name: &str,
        staging: &mut UploadBatch,
    ) {
        match tensor_name {
            "vision_pixel_values" => staging.put_f32_slice(buffer_name, 0, self.pixels),
            "vision_position_ids" => match self.extra {
                LayoutExtra::ClassToken => {
                    staging.i64(
                        buffer_name,
                        0,
                        [0, 0]
                            .into_iter()
                            .chain(self.positions.iter().flat_map(|[r, c]| [r + 1, c + 1])),
                    );
                }
                _ => staging.put_i64_slice(buffer_name, 0, self.positions.as_flattened()),
            },
            "vision_interpolation_indices" => {
                let slice = self.interp_indices.unwrap();
                staging.put_i64_slice(buffer_name, 0, slice.as_flattened());
            }
            "vision_interpolation_weights" => {
                let slice = self.interp_weights.unwrap();
                staging.put_f32_slice(buffer_name, 0, slice.as_flattened());
            }
            "vision_cu_seqlens" => match self.extra {
                LayoutExtra::Deepseek { actual, .. } => {
                    staging.i32(buffer_name, 0, [0, actual as i32]);
                }
                LayoutExtra::ClassToken => {
                    staging.i32(buffer_name, 0, [0, self.patches as i32 + 1]);
                }
                LayoutExtra::Step { local } => {
                    let mut cu = Vec::with_capacity(super::step::MAX_VIEWS + 1);
                    cu.push(0i32);
                    let mut base = 0usize;
                    for view in 0..=local {
                        let side = if view == local { 52 } else { 36 };
                        base += side * side;
                        cu.push(base as i32);
                    }
                    cu.resize(super::step::MAX_VIEWS + 1, base as i32);
                    staging.put_i32_slice(buffer_name, 0, &cu);
                }
                _ => staging.i32(buffer_name, 0, [0, self.patches as i32]),
            },
            "vision_num_patches" => match self.extra {
                LayoutExtra::Deepseek { actual, .. } => {
                    staging.i32(buffer_name, 0, [actual as i32]);
                }
                _ => staging.i32(buffer_name, 0, [self.patches as i32]),
            },
            "vision_num_features" => {
                staging.i32(buffer_name, 0, [self.tokens as i32]);
            }
            "vision_feature_offset" => {
                staging.i32(buffer_name, 0, [self.destination_feature_offset as i32]);
            }
            "vision_merge_indices" => match self.extra {
                LayoutExtra::Deepseek { h, w, .. } => {
                    let dst =
                        staging.put_zeroed_mut(buffer_name, 0, self.patches * size_of::<i32>());
                    let (chunks, _) = dst.as_chunks_mut::<4>();
                    let mut idx = 0usize;
                    let row_blocks = h.div_ceil(3);
                    let col_blocks = w.div_ceil(3);
                    for row in 0..row_blocks {
                        let y0 = row * 3;
                        let full_row = y0 + 2 < h;
                        for col in 0..col_blocks {
                            let x0 = col * 3;
                            if full_row && x0 + 2 < w {
                                let r0 = y0 * w + x0;
                                let r1 = r0 + w;
                                let r2 = r1 + w;
                                chunks[idx] = (r0 as i32).to_le_bytes();
                                chunks[idx + 1] = ((r0 + 1) as i32).to_le_bytes();
                                chunks[idx + 2] = ((r0 + 2) as i32).to_le_bytes();
                                chunks[idx + 3] = (r1 as i32).to_le_bytes();
                                chunks[idx + 4] = ((r1 + 1) as i32).to_le_bytes();
                                chunks[idx + 5] = ((r1 + 2) as i32).to_le_bytes();
                                chunks[idx + 6] = (r2 as i32).to_le_bytes();
                                chunks[idx + 7] = ((r2 + 1) as i32).to_le_bytes();
                                chunks[idx + 8] = ((r2 + 2) as i32).to_le_bytes();
                                idx += 9;
                            } else {
                                for dy in 0..3 {
                                    let y = y0 + dy;
                                    for dx in 0..3 {
                                        let x = x0 + dx;
                                        chunks[idx] = if y < h && x < w {
                                            ((y * w + x) as i32).to_le_bytes()
                                        } else {
                                            (-1i32).to_le_bytes()
                                        };
                                        idx += 1;
                                    }
                                }
                            }
                        }
                    }
                    debug_assert_eq!(idx, self.patches);
                }
                LayoutExtra::SpatialMerge { h, w } => {
                    let dst =
                        staging.put_zeroed_mut(buffer_name, 0, self.patches * size_of::<i32>());
                    let (chunks, _) = dst.as_chunks_mut::<4>();
                    let mut idx = 0usize;
                    for y in (0..h).step_by(2) {
                        let r0 = y * w;
                        let r1 = r0 + w;
                        for x in (0..w).step_by(2) {
                            chunks[idx] = ((r0 + x) as i32).to_le_bytes();
                            chunks[idx + 1] = ((r0 + x + 1) as i32).to_le_bytes();
                            chunks[idx + 2] = ((r1 + x) as i32).to_le_bytes();
                            chunks[idx + 3] = ((r1 + x + 1) as i32).to_le_bytes();
                            idx += 4;
                        }
                    }
                    debug_assert_eq!(idx, self.patches);
                }
                _ => unreachable!(),
            },
            "vision_column_indices" => {
                let LayoutExtra::Mimo { h, w } = self.extra else {
                    unreachable!()
                };
                let (columns, _) = column_permutation(h / 2, w / 2);
                staging.put_i32_slice(buffer_name, 0, &columns);
            }
            "vision_row_indices" => {
                let LayoutExtra::Mimo { h, w } = self.extra else {
                    unreachable!()
                };
                let (_, rows) = column_permutation(h / 2, w / 2);
                staging.put_i32_slice(buffer_name, 0, &rows);
            }
            "vision_downsample1_indices" => {
                let LayoutExtra::Step { local } = self.extra else {
                    unreachable!()
                };
                let mut first = Vec::with_capacity(self.patches / 4 * 9);
                let mut base = 0;
                for view in 0..=local {
                    let side = if view == local { 52 } else { 36 };
                    first.extend(convolution_indices(side, base));
                    base += side * side;
                }
                staging.put_i32_slice(buffer_name, 0, &first);
            }
            "vision_downsample2_indices" => {
                let LayoutExtra::Step { local } = self.extra else {
                    unreachable!()
                };
                let mut second = Vec::with_capacity(self.patches / 16 * 9);
                let mut base = 0;
                for view in 0..=local {
                    let side = if view == local { 52 } else { 36 };
                    second.extend(convolution_indices(side / 2, base / 4));
                    base += side * side;
                }
                staging.put_i32_slice(buffer_name, 0, &second);
            }
            _ => unreachable!(),
        }
    }

    #[cfg(test)]
    fn write_all(&self, staging: &mut UploadBatch) {
        let names: &[&str] = match self.extra {
            LayoutExtra::Deepseek { .. } => &[
                "vision_pixel_values",
                "vision_position_ids",
                "vision_merge_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_feature_offset",
            ],
            LayoutExtra::Qwen => &[
                "vision_pixel_values",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_position_ids",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_feature_offset",
            ],
            LayoutExtra::Glm => &[
                "vision_pixel_values",
                "vision_position_ids",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_feature_offset",
            ],
            LayoutExtra::SpatialMerge { .. } => &[
                "vision_pixel_values",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_position_ids",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_feature_offset",
                "vision_merge_indices",
                "vision_num_features",
            ],
            LayoutExtra::Step { .. } => &[
                "vision_pixel_values",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_position_ids",
                "vision_num_patches",
                "vision_feature_offset",
                "vision_cu_seqlens",
                "vision_downsample1_indices",
                "vision_downsample2_indices",
                "vision_num_features",
            ],
            LayoutExtra::Mimo { .. } => &[
                "vision_pixel_values",
                "vision_position_ids",
                "vision_column_indices",
                "vision_row_indices",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_feature_offset",
            ],
            LayoutExtra::Bracketed => &[
                "vision_pixel_values",
                "vision_position_ids",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_feature_offset",
            ],
            LayoutExtra::ClassToken => &[
                "vision_pixel_values",
                "vision_position_ids",
                "vision_interpolation_indices",
                "vision_interpolation_weights",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_num_features",
                "vision_feature_offset",
            ],
        };
        for &name in names {
            self.write_tensor_unchecked(name, name, staging);
        }
    }
}

fn column_permutation(height: usize, width: usize) -> (Vec<i32>, Vec<i32>) {
    let columns: Vec<_> = (0..width)
        .flat_map(|x| (0..height).map(move |y| (y * width + x) as i32))
        .collect();
    let mut rows = vec![0; columns.len()];
    for (index, column) in columns.iter().enumerate() {
        rows[*column as usize] = index as i32;
    }
    (columns, rows)
}

fn convolution_indices(side: usize, base: usize) -> Vec<i32> {
    let mut indices = Vec::with_capacity(side * side / 4 * 9);
    for y in (0..side).step_by(2) {
        for x in (0..side).step_by(2) {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (y, x) = (y as isize + dy, x as isize + dx);
                    indices.push(
                        if y < 0 || x < 0 || y >= side as isize || x >= side as isize {
                            -1
                        } else {
                            (base + y as usize * side + x as usize) as i32
                        },
                    );
                }
            }
        }
    }
    indices
}

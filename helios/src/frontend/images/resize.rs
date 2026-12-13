/*
 * From PyTorch:
 *
 * Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
 * Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
 * Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
 * Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
 * Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
 * Copyright (c) 2011-2013 NYU                      (Clement Farabet)
 * Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
 * Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
 * Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)
 *
 * From Caffe2:
 *
 * Copyright (c) 2016-present, Facebook Inc. All rights reserved.
 *
 * All contributions by Facebook:
 * Copyright (c) 2016 Facebook Inc.
 *
 * All contributions by Google:
 * Copyright (c) 2015 Google Inc.
 * All rights reserved.
 *
 * All contributions by Yangqing Jia:
 * Copyright (c) 2015 Yangqing Jia
 * All rights reserved.
 *
 * All contributions by Kakao Brain:
 * Copyright 2019-2020 Kakao Brain
 *
 * All contributions by Cruise LLC:
 * Copyright (c) 2022 Cruise LLC.
 * All rights reserved.
 *
 * All contributions by Tri Dao:
 * Copyright (c) 2024 Tri Dao.
 * All rights reserved.
 *
 * All contributions by Arm:
 * Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates
 *
 * All contributions from Caffe:
 * Copyright(c) 2013, 2014, 2015, the respective contributors
 * All rights reserved.
 *
 * All other contributions:
 * Copyright(c) 2015, 2016 the respective contributors
 * All rights reserved.
 *
 * Caffe2 uses a copyright model similar to Caffe: each contributor holds
 * copyright over their contributions to Caffe2. The project versioning records
 * all such contribution and copyright details. If a contributor wants to further
 * mark their specific copyright on a particular contribution, they should
 * indicate their copyright solely in the commit message of the change when it is
 * committed.
 *
 * All rights reserved.
 *
 * PyTorch license terms: helios/licenses/PyTorch.txt.
 */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

// Coefficient generation follows PyTorch's uint8 antialiased bicubic kernel.
// See helios/licenses/PyTorch.txt and helios/README.md for source attribution.

use super::RgbImage;
use rayon::prelude::*;

/// Minimum pixel workload (`rows * output_width`) before fanning rows across Rayon workers.
const PARALLEL_RESAMPLE_MIN_PIXELS: usize = 65_536;
/// Target rows per Rayon chunk so each worker amortizes scheduling and keeps `row_acc` warm in L1.
const PARALLEL_RESAMPLE_BAND_ROWS: usize = 32;

struct Axis {
    /// `(src_start, weight_offset, tap_count)` per output coordinate.
    spans: Vec<(usize, usize, usize)>,
    /// Flat contiguous fixed-point tap weights across all output coordinates.
    weights: Vec<i32>,
    precision: u32,
    /// True when `round + 255 * sum(|w|)` fits in `i32` for every span, proving every
    /// intermediate partial sum is overflow-free in `i32` and bit-identical to `i64`.
    fits_i32: bool,
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

fn axis_fits_i32(spans: &[(usize, usize, usize)], weights: &[i32], precision: u32) -> bool {
    precision >= 1 && {
        let round = 1u64 << (precision - 1);
        spans.iter().all(|&(_, w_off, count)| {
            let abs_sum = weights[w_off..w_off + count]
                .iter()
                .fold(0u64, |acc, &w| acc.saturating_add(u64::from(w.unsigned_abs())));
            abs_sum
                .checked_mul(255)
                .and_then(|v| v.checked_add(round))
                .is_some_and(|bound| bound <= i32::MAX as u64)
        })
    }
}

fn axis(input: usize, output: usize, pillow: bool, linear: bool) -> Axis {
    let scale = input as f64 / output as f64;
    let support = (if linear { 1.0 } else { 2.0 }) * scale.max(1.0);
    let inverse_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let max_taps = support.ceil() as usize * 2 + 1;
    let mut maximum = 0.0f64;
    let mut spans = Vec::with_capacity(output);
    let mut floating = Vec::with_capacity(output.saturating_mul(max_taps));
    for i in 0..output {
        let center = scale * (i as f64 + 0.5);
        let start = ((center - support + 0.5) as i64).max(0) as usize;
        let end = ((center + support + 0.5) as usize).min(input);
        let count = end.saturating_sub(start).min(max_taps);
        let offset = floating.len();
        let mut sum = 0.0f64;
        for j in 0..count {
            let x = (j as f64 + start as f64 - center + 0.5) * inverse_scale;
            let w = if linear {
                (1.0 - x.abs()).max(0.0)
            } else {
                cubic(x)
            };
            floating.push(w);
            sum += w;
        }
        if sum != 0.0 {
            for weight in &mut floating[offset..offset + count] {
                *weight /= sum;
                maximum = maximum.max(*weight);
            }
        }
        spans.push((start, offset, count));
    }
    let mut precision = 0;
    while precision < 22 {
        let next = (0.5 + maximum * f64::from(1 << (precision + 1))) as i32;
        if next >= 1 << 15 {
            break;
        }
        precision += 1;
    }
    if pillow {
        precision = 22;
    }
    let multiplier = f64::from(1 << precision);
    let weights: Vec<i32> = floating
        .into_iter()
        .map(|weight| {
            let scaled = weight * multiplier;
            if scaled < 0.0 {
                (scaled - 0.5) as i32
            } else {
                (scaled + 0.5) as i32
            }
        })
        .collect();
    let fits_i32 = axis_fits_i32(&spans, &weights, precision);
    Axis {
        spans,
        weights,
        precision,
        fits_i32,
    }
}

pub(super) fn resize(input: &RgbImage, width: usize, height: usize) -> Vec<u8> {
    resample(input, width, height, false, false)
}

pub(super) fn pillow(input: &RgbImage, width: usize, height: usize) -> Vec<u8> {
    // Pillow resizes vertically first only when shrinking an image taller than
    // 100 times its width. Each pass rounds to uint8, so the order affects RGB.
    if input.height > height && input.height > input.width * 100 {
        let pixels = resample(input, input.width, height, true, false);
        let intermediate = RgbImage::new(input.width, height, pixels).unwrap();
        return resample(&intermediate, width, height, true, false);
    }
    resample(input, width, height, true, false)
}

pub(super) fn bilinear(input: &RgbImage, width: usize, height: usize) -> Vec<u8> {
    resample(input, width, height, false, true)
}

#[inline]
fn horizontal_row_i32(src_row: &[u8], dst_row: &mut [u8], axis: &Axis) {
    let round = 1i32 << (axis.precision - 1);
    let precision = axis.precision;
    for (&(start, w_off, count), dst_px) in axis.spans.iter().zip(dst_row.chunks_exact_mut(3)) {
        let mut r = round;
        let mut g = round;
        let mut b = round;
        let src_taps = &src_row[start * 3..(start + count) * 3];
        let taps = &axis.weights[w_off..w_off + count];
        for (px, &w) in src_taps.chunks_exact(3).zip(taps) {
            r += i32::from(px[0]) * w;
            g += i32::from(px[1]) * w;
            b += i32::from(px[2]) * w;
        }
        dst_px[0] = (r >> precision).clamp(0, 255) as u8;
        dst_px[1] = (g >> precision).clamp(0, 255) as u8;
        dst_px[2] = (b >> precision).clamp(0, 255) as u8;
    }
}

#[inline]
fn horizontal_row_i64(src_row: &[u8], dst_row: &mut [u8], axis: &Axis) {
    let round = 1i64 << (axis.precision - 1);
    let precision = axis.precision;
    for (&(start, w_off, count), dst_px) in axis.spans.iter().zip(dst_row.chunks_exact_mut(3)) {
        let mut r = round;
        let mut g = round;
        let mut b = round;
        let src_taps = &src_row[start * 3..(start + count) * 3];
        let taps = &axis.weights[w_off..w_off + count];
        for (px, &weight) in src_taps.chunks_exact(3).zip(taps) {
            let w = i64::from(weight);
            r += i64::from(px[0]) * w;
            g += i64::from(px[1]) * w;
            b += i64::from(px[2]) * w;
        }
        dst_px[0] = (r >> precision).clamp(0, 255) as u8;
        dst_px[1] = (g >> precision).clamp(0, 255) as u8;
        dst_px[2] = (b >> precision).clamp(0, 255) as u8;
    }
}

#[inline]
fn vertical_row_i32(
    source: &[u8],
    row_bytes: usize,
    span: (usize, usize, usize),
    weights: &[i32],
    precision: u32,
    row_acc: &mut [i32],
    dst_row: &mut [u8],
) {
    let (start, w_off, count) = span;
    let round = 1i32 << (precision - 1);
    row_acc.fill(round);
    let taps = &weights[w_off..w_off + count];
    let src_band = &source[start * row_bytes..(start + count) * row_bytes];
    for (&w, src_row) in taps.iter().zip(src_band.chunks_exact(row_bytes)) {
        for (acc, &px) in row_acc.iter_mut().zip(src_row) {
            *acc += i32::from(px) * w;
        }
    }
    for (dst, &acc) in dst_row.iter_mut().zip(row_acc.iter()) {
        *dst = (acc >> precision).clamp(0, 255) as u8;
    }
}

#[inline]
fn vertical_row_i64(
    source: &[u8],
    row_bytes: usize,
    span: (usize, usize, usize),
    weights: &[i32],
    precision: u32,
    row_acc: &mut [i64],
    dst_row: &mut [u8],
) {
    let (start, w_off, count) = span;
    let round = 1i64 << (precision - 1);
    row_acc.fill(round);
    let taps = &weights[w_off..w_off + count];
    let src_band = &source[start * row_bytes..(start + count) * row_bytes];
    for (&weight, src_row) in taps.iter().zip(src_band.chunks_exact(row_bytes)) {
        let w = i64::from(weight);
        for (acc, &px) in row_acc.iter_mut().zip(src_row) {
            *acc += i64::from(px) * w;
        }
    }
    for (dst, &acc) in dst_row.iter_mut().zip(row_acc.iter()) {
        *dst = (acc >> precision).clamp(0, 255) as u8;
    }
}

fn resample_horizontal(
    source: &[u8],
    src_width: usize,
    height: usize,
    dst_width: usize,
    axis: &Axis,
) -> Vec<u8> {
    let src_row_bytes = src_width * 3;
    let dst_row_bytes = dst_width * 3;
    let mut pixels = vec![0u8; height * dst_row_bytes];
    let parallel = height.saturating_mul(dst_width) >= PARALLEL_RESAMPLE_MIN_PIXELS
        && height >= PARALLEL_RESAMPLE_BAND_ROWS * 2
        && rayon::current_num_threads() > 1;
    if parallel {
        let src_band = PARALLEL_RESAMPLE_BAND_ROWS * src_row_bytes;
        let dst_band = PARALLEL_RESAMPLE_BAND_ROWS * dst_row_bytes;
        source
            .par_chunks(src_band)
            .zip(pixels.par_chunks_mut(dst_band))
            .for_each(|(src_rows, dst_rows)| {
                if axis.fits_i32 {
                    for (src_row, dst_row) in src_rows
                        .chunks_exact(src_row_bytes)
                        .zip(dst_rows.chunks_exact_mut(dst_row_bytes))
                    {
                        horizontal_row_i32(src_row, dst_row, axis);
                    }
                } else {
                    for (src_row, dst_row) in src_rows
                        .chunks_exact(src_row_bytes)
                        .zip(dst_rows.chunks_exact_mut(dst_row_bytes))
                    {
                        horizontal_row_i64(src_row, dst_row, axis);
                    }
                }
            });
    } else if axis.fits_i32 {
        for (src_row, dst_row) in source
            .chunks_exact(src_row_bytes)
            .zip(pixels.chunks_exact_mut(dst_row_bytes))
        {
            horizontal_row_i32(src_row, dst_row, axis);
        }
    } else {
        for (src_row, dst_row) in source
            .chunks_exact(src_row_bytes)
            .zip(pixels.chunks_exact_mut(dst_row_bytes))
        {
            horizontal_row_i64(src_row, dst_row, axis);
        }
    }
    pixels
}

/// Vertical separable pass over `source` (`width` pixels wide) into `dst_height` output rows.
/// Each Rayon worker reuses one single-row scratch buffer (`width * 3` elements: ~20.5 KiB for
/// `i32` at `width = 1708`), keeping peak transient memory bounded by `pool_threads * row_bytes * 4`.
fn resample_vertical(source: &[u8], width: usize, dst_height: usize, axis: &Axis) -> Vec<u8> {
    let row_bytes = width * 3;
    let mut pixels = vec![0u8; dst_height * row_bytes];
    let parallel = dst_height.saturating_mul(width) >= PARALLEL_RESAMPLE_MIN_PIXELS
        && dst_height >= PARALLEL_RESAMPLE_BAND_ROWS * 2
        && rayon::current_num_threads() > 1;
    if parallel {
        let dst_band = PARALLEL_RESAMPLE_BAND_ROWS * row_bytes;
        if axis.fits_i32 {
            axis.spans
                .par_chunks(PARALLEL_RESAMPLE_BAND_ROWS)
                .zip(pixels.par_chunks_mut(dst_band))
                .for_each_init(
                    || vec![0i32; row_bytes],
                    |row_acc, (spans, dst_rows)| {
                        for (&span, dst_row) in
                            spans.iter().zip(dst_rows.chunks_exact_mut(row_bytes))
                        {
                            vertical_row_i32(
                                source,
                                row_bytes,
                                span,
                                &axis.weights,
                                axis.precision,
                                row_acc,
                                dst_row,
                            );
                        }
                    },
                );
        } else {
            axis.spans
                .par_chunks(PARALLEL_RESAMPLE_BAND_ROWS)
                .zip(pixels.par_chunks_mut(dst_band))
                .for_each_init(
                    || vec![0i64; row_bytes],
                    |row_acc, (spans, dst_rows)| {
                        for (&span, dst_row) in
                            spans.iter().zip(dst_rows.chunks_exact_mut(row_bytes))
                        {
                            vertical_row_i64(
                                source,
                                row_bytes,
                                span,
                                &axis.weights,
                                axis.precision,
                                row_acc,
                                dst_row,
                            );
                        }
                    },
                );
        }
    } else if axis.fits_i32 {
        let mut row_acc = vec![0i32; row_bytes];
        for (&span, dst_row) in axis.spans.iter().zip(pixels.chunks_exact_mut(row_bytes)) {
            vertical_row_i32(
                source,
                row_bytes,
                span,
                &axis.weights,
                axis.precision,
                &mut row_acc,
                dst_row,
            );
        }
    } else {
        let mut row_acc = vec![0i64; row_bytes];
        for (&span, dst_row) in axis.spans.iter().zip(pixels.chunks_exact_mut(row_bytes)) {
            vertical_row_i64(
                source,
                row_bytes,
                span,
                &axis.weights,
                axis.precision,
                &mut row_acc,
                dst_row,
            );
        }
    }
    pixels
}

fn resample(input: &RgbImage, width: usize, height: usize, pillow: bool, linear: bool) -> Vec<u8> {
    let horizontal = if width == input.width {
        None
    } else {
        let axis = axis(input.width, width, pillow, linear);
        Some(resample_horizontal(
            &input.pixels,
            input.width,
            input.height,
            width,
            &axis,
        ))
    };
    if height == input.height {
        return horizontal.unwrap_or_else(|| input.pixels.clone());
    }
    let source = horizontal.as_deref().unwrap_or(&input.pixels);
    let axis = axis(input.height, height, pillow, linear);
    resample_vertical(source, width, height, &axis)
}

/// Float32 antialiased bicubic interpolation without integer rounding or clipping.
pub(super) fn float_bicubic(input: &RgbImage, width: usize, height: usize) -> Vec<f32> {
    fn weights(input: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
        let scale = input as f32 / output as f32;
        let support = 2.0 * scale.max(1.0);
        let inverse = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
        (0..output)
            .map(|i| {
                let center = scale * (i as f32 + 0.5);
                let start = ((center - support + 0.5) as isize).max(0) as usize;
                let end = ((center + support + 0.5) as usize).min(input);
                let mut values: Vec<_> = (start..end)
                    .map(|j| {
                        let x = ((j as f32 - center + 0.5) * inverse).abs();
                        if x < 1.0 {
                            ((1.5 * x - 2.5) * x) * x + 1.0
                        } else if x < 2.0 {
                            ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let sum: f32 = values.iter().sum();
                for value in &mut values {
                    *value /= sum;
                }
                (start, values)
            })
            .collect()
    }
    let mut horizontal = vec![0.0; input.height * width * 3];
    if width == input.width {
        for (out, value) in horizontal.iter_mut().zip(&input.pixels) {
            *out = f32::from(*value);
        }
    } else {
        let axis = weights(input.width, width);
        for y in 0..input.height {
            for (x, (start, taps)) in axis.iter().enumerate() {
                for c in 0..3 {
                    let mut value = 0.0;
                    for (i, weight) in taps.iter().enumerate() {
                        value +=
                            f32::from(input.pixels[(y * input.width + start + i) * 3 + c]) * weight;
                    }
                    horizontal[(y * width + x) * 3 + c] = value;
                }
            }
        }
    }
    if height == input.height {
        return horizontal;
    }
    let mut output = vec![0.0; height * width * 3];
    let axis = weights(input.height, height);
    for (y, (start, taps)) in axis.iter().enumerate() {
        for x in 0..width * 3 {
            let mut value = 0.0;
            for (i, weight) in taps.iter().enumerate() {
                value += horizontal[(start + i) * width * 3 + x] * weight;
            }
            output[y * width * 3 + x] = value;
        }
    }
    output
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Verbatim pre-change `resample` reference for bit-exact parity and A/B benchmarking.
    pub(super) fn reference_resample(
        input: &RgbImage,
        width: usize,
        height: usize,
        pillow: bool,
        linear: bool,
    ) -> Vec<u8> {
        let build_axis = |inp: usize, out: usize| -> (Vec<(usize, Vec<i32>)>, u32) {
            let scale = inp as f64 / out as f64;
            let support = (if linear { 1.0 } else { 2.0 }) * scale.max(1.0);
            let inverse_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
            let max_taps = support.ceil() as usize * 2 + 1;
            let mut maximum = 0.0f64;
            let floating: Vec<_> = (0..out)
                .map(|i| {
                    let center = scale * (i as f64 + 0.5);
                    let start = ((center - support + 0.5) as i64).max(0) as usize;
                    let end = ((center + support + 0.5) as usize).min(inp);
                    let count = (end - start).min(max_taps);
                    let mut weights: Vec<_> = (0..count)
                        .map(|j| {
                            let x = (j as f64 + start as f64 - center + 0.5) * inverse_scale;
                            if linear {
                                (1.0 - x.abs()).max(0.0)
                            } else {
                                cubic(x)
                            }
                        })
                        .collect();
                    let sum: f64 = weights.iter().sum();
                    if sum != 0.0 {
                        for weight in &mut weights {
                            *weight /= sum;
                            maximum = maximum.max(*weight);
                        }
                    }
                    (start, weights)
                })
                .collect();
            let mut precision = 0;
            while precision < 22 {
                let next = (0.5 + maximum * f64::from(1 << (precision + 1))) as i32;
                if next >= 1 << 15 {
                    break;
                }
                precision += 1;
            }
            if pillow {
                precision = 22;
            }
            let multiplier = f64::from(1 << precision);
            let taps = floating
                .into_iter()
                .map(|(start, weights)| {
                    (
                        start,
                        weights
                            .into_iter()
                            .map(|weight| {
                                let scaled = weight * multiplier;
                                if scaled < 0.0 {
                                    (scaled - 0.5) as i32
                                } else {
                                    (scaled + 0.5) as i32
                                }
                            })
                            .collect(),
                    )
                })
                .collect();
            (taps, precision)
        };
        let source = &input.pixels;
        let horizontal = if width == input.width {
            None
        } else {
            let (taps, precision) = build_axis(input.width, width);
            let mut pixels = vec![0; input.height * width * 3];
            for y in 0..input.height {
                for (x, (start, weights)) in taps.iter().enumerate() {
                    for channel in 0..3 {
                        let mut value = 1i64 << (precision - 1);
                        for (tap, weight) in weights.iter().enumerate() {
                            value +=
                                i64::from(source[(y * input.width + start + tap) * 3 + channel])
                                    * i64::from(*weight);
                        }
                        pixels[(y * width + x) * 3 + channel] =
                            (value >> precision).clamp(0, 255) as u8;
                    }
                }
            }
            Some(pixels)
        };
        let source = horizontal.as_ref().unwrap_or(source);
        if height == input.height {
            return source.clone();
        }
        let (taps, precision) = build_axis(input.height, height);
        let mut pixels = vec![0; height * width * 3];
        for (y, (start, weights)) in taps.iter().enumerate() {
            for x in 0..width * 3 {
                let mut value = 1i64 << (precision - 1);
                for (tap, weight) in weights.iter().enumerate() {
                    value += i64::from(source[(start + tap) * width * 3 + x]) * i64::from(*weight);
                }
                pixels[y * width * 3 + x] = (value >> precision).clamp(0, 255) as u8;
            }
        }
        pixels
    }

    pub(in super::super) fn reference_pillow(input: &RgbImage, width: usize, height: usize) -> Vec<u8> {
        if input.height > height && input.height > input.width * 100 {
            let pixels = reference_resample(input, input.width, height, true, false);
            let intermediate = RgbImage::new(input.width, height, pixels).unwrap();
            return reference_resample(&intermediate, width, height, true, false);
        }
        reference_resample(input, width, height, true, false)
    }

    fn pattern(width: usize, height: usize) -> RgbImage {
        let pixels = (0..width * height * 3)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 3).wrapping_mul(29)) & 0xff) as u8)
            .collect();
        RgbImage::new(width, height, pixels).unwrap()
    }

    #[test]
    fn resample_fast_paths_match_reference_bit_for_bit() {
        let cases = [
            (256, 192, 126, 98),
            (64, 48, 196, 140),
            (160, 48, 84, 48),
            (84, 160, 84, 56),
            (84, 56, 84, 56),
            (10, 1200, 14, 196),
            (1, 1, 14, 14),
            (37, 29, 13, 41),
            // Exceeds PARALLEL_RESAMPLE_MIN_PIXELS to exercise parallel band workers.
            (640, 480, 336, 252),
        ];
        for (sw, sh, dw, dh) in cases {
            let img = pattern(sw, sh);
            assert_eq!(
                pillow(&img, dw, dh),
                reference_pillow(&img, dw, dh),
                "pillow mismatch on {sw}x{sh} -> {dw}x{dh}"
            );
            assert_eq!(
                resize(&img, dw, dh),
                reference_resample(&img, dw, dh, false, false),
                "resize mismatch on {sw}x{sh} -> {dw}x{dh}"
            );
            assert_eq!(
                bilinear(&img, dw, dh),
                reference_resample(&img, dw, dh, false, true),
                "bilinear mismatch on {sw}x{sh} -> {dw}x{dh}"
            );
        }

        // Verify i32 fast path and i64 fallback produce bit-identical rows.
        let img = pattern(128, 96);
        let h_axis = axis(128, 70, true, false);
        assert!(h_axis.fits_i32);
        let mut h32 = vec![0u8; 70 * 3];
        let mut h64 = vec![0u8; 70 * 3];
        horizontal_row_i32(&img.pixels[..128 * 3], &mut h32, &h_axis);
        horizontal_row_i64(&img.pixels[..128 * 3], &mut h64, &h_axis);
        assert_eq!(h32, h64);

        let v_axis = axis(96, 56, true, false);
        assert!(v_axis.fits_i32);
        let mut v32 = vec![0u8; 128 * 3];
        let mut v64 = vec![0u8; 128 * 3];
        let mut acc32 = vec![0i32; 128 * 3];
        let mut acc64 = vec![0i64; 128 * 3];
        for &span in &v_axis.spans {
            vertical_row_i32(
                &img.pixels,
                128 * 3,
                span,
                &v_axis.weights,
                v_axis.precision,
                &mut acc32,
                &mut v32,
            );
            vertical_row_i64(
                &img.pixels,
                128 * 3,
                span,
                &v_axis.weights,
                v_axis.precision,
                &mut acc64,
                &mut v64,
            );
            assert_eq!(v32, v64);
        }
    }

    #[test]
    fn i64_fallback_dispatch_matches_i32_for_serial_and_parallel_paths() {
        // Confirm `axis_fits_i32` rejects a span whose `round + 255 * sum(|w|)` exceeds i32::MAX,
        // and accepts a bounded span.
        assert!(!axis_fits_i32(&[(0, 0, 2)], &[5_000_000, -5_000_000], 22));
        assert!(!axis_fits_i32(&[(0, 0, 1)], &[1], 0));
        assert!(axis_fits_i32(&[(0, 0, 2)], &[1 << 21, 1 << 21], 22));

        // Cover both serial (< PARALLEL_RESAMPLE_MIN_PIXELS) and parallel (>= threshold)
        // `fits_i32 == false` dispatch branches in `resample_horizontal` and `resample_vertical`.
        for (sw, sh, dw, dh) in [(64, 48, 42, 28), (640, 480, 336, 252)] {
            let img = pattern(sw, sh);
            let h_i32 = axis(sw, dw, true, false);
            assert!(h_i32.fits_i32);
            let h_i64 = Axis {
                spans: h_i32.spans.clone(),
                weights: h_i32.weights.clone(),
                precision: h_i32.precision,
                fits_i32: false,
            };
            let h_fast = resample_horizontal(&img.pixels, sw, sh, dw, &h_i32);
            let h_fallback = resample_horizontal(&img.pixels, sw, sh, dw, &h_i64);
            assert_eq!(
                h_fast, h_fallback,
                "horizontal i64 fallback mismatch on {sw}x{sh} -> {dw}x{dh}"
            );

            let v_i32 = axis(sh, dh, true, false);
            assert!(v_i32.fits_i32);
            let v_i64 = Axis {
                spans: v_i32.spans.clone(),
                weights: v_i32.weights.clone(),
                precision: v_i32.precision,
                fits_i32: false,
            };
            let v_fast = resample_vertical(&h_fast, dw, dh, &v_i32);
            let v_fallback = resample_vertical(&h_fallback, dw, dh, &v_i64);
            assert_eq!(
                v_fast, v_fallback,
                "vertical i64 fallback mismatch on {sw}x{sh} -> {dw}x{dh}"
            );
            assert_eq!(v_fallback, reference_pillow(&img, dw, dh));
        }
    }
}

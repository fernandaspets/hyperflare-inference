/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use rayon::prelude::*;

const PATCH: usize = 14;
const MERGE: usize = 3;
const FEATURES: usize = 3 * PATCH * PATCH;
const PARALLEL_PACK_MIN_PATCHES: usize = 512;

fn grid_tokens(height: usize, width: usize) -> usize {
    let rows = (height / PATCH).div_ceil(MERGE).next_multiple_of(2);
    let columns = (width / PATCH).div_ceil(MERGE) + 1;
    rows * columns + 2 + (rows / 2 * columns % 2) * 2
}

pub(super) fn geometry(limits: ImageLimits, width: usize, height: usize) -> Result<ImageGeometry> {
    check_input_extent(limits, width, height)?;
    let mut width = width.min(height * 8);
    let mut height = height;
    if width * height < 147456 {
        let ratio = (147456. / (width * height) as f64).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    let (mut h, mut w) = (
        height.next_multiple_of(PATCH),
        width.next_multiple_of(PATCH),
    );
    let mut budget = 381usize;
    while grid_tokens(h, w) > 381 {
        let ratio = height as f64 / width as f64;
        let max_w = ((budget - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        if max_w < 1. {
            w = PATCH * MERGE;
            h = ((budget - 2) / 2) / 2 * 2 * PATCH * MERGE;
        } else if max_h < 2. {
            h = 2 * PATCH * MERGE;
            w = ((budget - 2) / 2 - 1) * PATCH * MERGE;
        } else {
            let scale = ((max_w.floor() as usize * PATCH * MERGE) as f64 / width as f64)
                .min(((max_h.floor() as usize / 2 * 2) * PATCH * MERGE) as f64 / height as f64);
            w = (width as f64 * scale / PATCH as f64).floor() as usize * PATCH;
            h = (height as f64 * scale / PATCH as f64).floor() as usize * PATCH;
        }
        budget = budget.checked_sub(1).ok_or("invalid image resize budget")?;
    }
    if h == 0 || w == 0 {
        return Err("invalid image resize budget".into());
    }
    let tokens = (h / PATCH).div_ceil(MERGE) * (w / PATCH).div_ceil(MERGE);
    let patches = tokens * MERGE * MERGE;
    check_image_patches(limits, patches)?;
    Ok(ImageGeometry {
        height: h,
        width: w,
        grid_thw: [1, (h / PATCH) as i64, (w / PATCH) as i64],
        patches,
        tokens,
    })
}

pub(super) fn resized_rgb(
    limits: ImageLimits,
    image: &RgbImage,
) -> Result<(ImageGeometry, Vec<u8>)> {
    let g = geometry(limits, image.width, image.height)?;
    if image.width >= 8 * image.height || image.width * g.height == image.height * g.width {
        return Ok((g, resize::pillow(image, g.width, g.height)));
    }
    pad(image, g)
}

/// Pillow ImageOps.pad after RGB conversion, including ties-to-even centering.
pub(super) fn pad(image: &RgbImage, g: ImageGeometry) -> Result<(ImageGeometry, Vec<u8>)> {
    // Match Pillow ImageOps.contain, then center its RGB result on a gray canvas.
    let source_ratio = image.width as f64 / image.height as f64;
    let target_ratio = g.width as f64 / g.height as f64;
    let (width, height) = if source_ratio > target_ratio {
        (
            g.width,
            ((g.width as f64 / source_ratio).round_ties_even() as usize).max(1),
        )
    } else {
        (
            ((g.height as f64 * source_ratio).round_ties_even() as usize).max(1),
            g.height,
        )
    };
    let resized = resize::pillow(image, width, height);
    if width == g.width && height == g.height {
        return Ok((g, resized));
    }
    let mut pixels = vec![127; g.width * g.height * 3];
    let x = ((g.width - width) as f64 / 2.).round_ties_even() as usize;
    let y = ((g.height - height) as f64 / 2.).round_ties_even() as usize;
    for row in 0..height {
        let start = ((y + row) * g.width + x) * 3;
        pixels[start..start + width * 3]
            .copy_from_slice(&resized[row * width * 3..(row + 1) * width * 3]);
    }
    Ok((g, pixels))
}

pub(super) fn process(limits: ImageLimits, images: &[RgbImage]) -> Result<ProcessedImages> {
    pack(
        limits,
        images,
        |image| geometry(limits, image.width, image.height),
        |image| resized_rgb(limits, image),
    )
}

/// Packs every image's patches after checking the whole batch against the request budget,
/// so a rejection reports the complete total rather than the images packed so far.
pub(super) fn pack(
    limits: ImageLimits, images: &[RgbImage],
    geometry: impl Fn(&RgbImage) -> Result<ImageGeometry>,
    resize: impl Fn(&RgbImage) -> Result<(ImageGeometry, Vec<u8>)>,
) -> Result<ProcessedImages> {
    const PATCH_AREA: usize = PATCH * PATCH;
    limits.check_batch(images.len(), 0)?;
    let total = images
        .iter()
        .map(|image| geometry(image).map(|g| g.patches))
        .try_fold(0usize, |sum, patches| patches.map(|p| sum.saturating_add(p)))?;
    limits.check_batch(images.len(), total)?;
    let mut output = ProcessedImages {
        pixel_values: Vec::new(),
        geometry: Vec::new(),
        position_ids: Vec::new(),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        cu_seqlens: vec![0],
    };
    output.reserve_outputs(total, FEATURES, false, images.len(), images.len() + 1)?;
    let lut: [f32; 256] = std::array::from_fn(|byte| (byte as f32 / 255. - 0.5) / 0.5);
    for image in images {
        let (g, pixels) = resize(image)?;
        let h = g.height / PATCH;
        let w = g.width / PATCH;
        let active_patches = h * w;
        if active_patches == 0 {
            return Err("invalid image geometry: zero active patches".into());
        }
        let base_patch = output.position_ids.len();
        output.position_ids.reserve(g.patches);
        for row in 0..h {
            for column in 0..w {
                output.position_ids.push([row as i64, column as i64]);
            }
        }
        output
            .position_ids
            .extend(std::iter::repeat_n([0, 0], g.patches - active_patches));
        output
            .pixel_values
            .resize((base_patch + g.patches) * FEATURES, 0.);
        let active_dst =
            &mut output.pixel_values[base_patch * FEATURES..(base_patch + active_patches) * FEATURES];
        let row_stride = g.width * 3;
        let pack_patch_row = |row: usize, patch_row_dst: &mut [f32]| {
            for (column, patch_dst) in patch_row_dst.chunks_exact_mut(FEATURES).enumerate() {
                let (ch0, rest) = patch_dst.split_at_mut(PATCH_AREA);
                let (ch1, ch2) = rest.split_at_mut(PATCH_AREA);
                let col_px = column * PATCH * 3;
                for y in 0..PATCH {
                    let src_start = (row * PATCH + y) * row_stride + col_px;
                    let src_strip = &pixels[src_start..src_start + PATCH * 3];
                    let dst_off = y * PATCH;
                    let r_row = &mut ch0[dst_off..dst_off + PATCH];
                    let g_row = &mut ch1[dst_off..dst_off + PATCH];
                    let b_row = &mut ch2[dst_off..dst_off + PATCH];
                    for (((px, r), g_out), b) in src_strip
                        .chunks_exact(3)
                        .zip(r_row)
                        .zip(g_row)
                        .zip(b_row)
                    {
                        *r = lut[usize::from(px[0])];
                        *g_out = lut[usize::from(px[1])];
                        *b = lut[usize::from(px[2])];
                    }
                }
            }
        };
        if active_patches >= PARALLEL_PACK_MIN_PATCHES
            && h >= 4
            && rayon::current_num_threads() > 1
        {
            active_dst
                .par_chunks_exact_mut(w * FEATURES)
                .enumerate()
                .for_each(|(row, patch_row_dst)| pack_patch_row(row, patch_row_dst));
        } else {
            for (row, patch_row_dst) in active_dst.chunks_exact_mut(w * FEATURES).enumerate() {
                pack_patch_row(row, patch_row_dst);
            }
        }
        output
            .cu_seqlens
            .push(output.cu_seqlens.last().unwrap() + active_patches as i32);
        output.geometry.push(g);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verbatim pre-change `pack` loop for bit-exact `f32::to_bits()` parity and A/B benchmarking.
    fn reference_pack(
        limits: ImageLimits,
        images: &[RgbImage],
        geometry: impl Fn(&RgbImage) -> Result<ImageGeometry>,
        resize: impl Fn(&RgbImage) -> Result<(ImageGeometry, Vec<u8>)>,
    ) -> Result<ProcessedImages> {
        limits.check_batch(images.len(), 0)?;
        let total = images
            .iter()
            .map(|image| geometry(image).map(|g| g.patches))
            .try_fold(0usize, |sum, patches| patches.map(|p| sum.saturating_add(p)))?;
        limits.check_batch(images.len(), total)?;
        let mut output = ProcessedImages {
            pixel_values: Vec::new(),
            geometry: Vec::new(),
            position_ids: Vec::new(),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0],
        };
        output.reserve_outputs(total, FEATURES, false, images.len(), images.len() + 1)?;
        for image in images {
            let (g, pixels) = resize(image)?;
            let h = g.height / PATCH;
            let w = g.width / PATCH;
            for row in 0..h {
                for column in 0..w {
                    output.position_ids.push([row as i64, column as i64]);
                    for channel in 0..3 {
                        for y in 0..PATCH {
                            for x in 0..PATCH {
                                let byte = pixels[((row * PATCH + y) * g.width
                                    + column * PATCH
                                    + x)
                                    * 3
                                    + channel];
                                output.pixel_values.push((byte as f32 / 255. - 0.5) / 0.5);
                            }
                        }
                    }
                }
            }
            output
                .position_ids
                .extend(std::iter::repeat_n([0, 0], g.patches - h * w));
            output
                .pixel_values
                .resize(output.position_ids.len() * FEATURES, 0.);
            output
                .cu_seqlens
                .push(output.cu_seqlens.last().unwrap() + (h * w) as i32);
            output.geometry.push(g);
        }
        Ok(output)
    }

    fn test_rgb(width: usize, height: usize) -> RgbImage {
        let pixels = (0..width * height * 3)
            .map(|i| ((i.wrapping_mul(131) + (i >> 5).wrapping_mul(17)) & 0xff) as u8)
            .collect();
        RgbImage::new(width, height, pixels).unwrap()
    }

    #[test]
    fn pad_preserves_narrow_tall_image_pixels() {
        let image = RgbImage::new(1, 20_000, vec![255; 20_000 * 3]).unwrap();
        let target = ImageGeometry {
            width: 42,
            height: 7896,
            grid_thw: [1, 188, 1],
            patches: 188,
            tokens: 188,
        };
        let (_, pixels) = pad(&image, target).unwrap();
        assert!(
            pixels.iter().any(|&byte| byte != 127),
            "narrow image pixels must not be silently replaced with solid gray padding"
        );
    }

    #[test]
    fn pack_lut_matches_reference_f32_bits_and_handles_padding() {
        let limits = ImageLimits {
            max_input_pixels: 16_777_216,
            max_encoded_bytes: 64 << 20,
            max_images: 4,
            max_patches_per_image: 9216,
            max_total_patches: 9216,
            patches_per_feature: 9,
        };
        let settings = DeepseekRowMajorImageSettings {
            min_pixels: 295_936,
            max_tokens: 1024,
            max_width_height_ratio: Some(8),
        };
        // Mix exact-aspect, non-3-divisible padded-patch, and multi-image batch shapes.
        let images = vec![test_rgb(640, 480), test_rgb(700, 350)];
        let actual = pack(
            limits,
            &images,
            |img| deepseek_row_major::geometry(&settings, limits, img.width, img.height),
            |img| deepseek_row_major::resized_rgb(&settings, limits, img),
        )
        .unwrap();
        let expected = reference_pack(
            limits,
            &images,
            |img| deepseek_row_major::geometry(&settings, limits, img.width, img.height),
            |img| {
                let g = deepseek_row_major::geometry(&settings, limits, img.width, img.height)?;
                let px = resize::tests::reference_pillow(img, g.width, g.height);
                if settings
                    .max_width_height_ratio
                    .is_some_and(|ratio| img.width >= img.height.saturating_mul(ratio))
                    || img.width * g.height == img.height * g.width
                {
                    Ok((g, px))
                } else {
                    // Use exact reference_pillow inside pad geometry.
                    let source_ratio = img.width as f64 / img.height as f64;
                    let target_ratio = g.width as f64 / g.height as f64;
                    let (rw, rh) = if source_ratio > target_ratio {
                        (
                            g.width,
                            ((g.width as f64 / source_ratio).round_ties_even() as usize).max(1),
                        )
                    } else {
                        (
                            ((g.height as f64 * source_ratio).round_ties_even() as usize).max(1),
                            g.height,
                        )
                    };
                    let resized = resize::tests::reference_pillow(img, rw, rh);
                    let mut canvas = vec![127u8; g.width * g.height * 3];
                    let x = ((g.width - rw) as f64 / 2.).round_ties_even() as usize;
                    let y = ((g.height - rh) as f64 / 2.).round_ties_even() as usize;
                    for row in 0..rh {
                        let start = ((y + row) * g.width + x) * 3;
                        canvas[start..start + rw * 3]
                            .copy_from_slice(&resized[row * rw * 3..(row + 1) * rw * 3]);
                    }
                    Ok((g, canvas))
                }
            },
        )
        .unwrap();
        assert_eq!(actual.geometry, expected.geometry);
        assert_eq!(actual.position_ids, expected.position_ids);
        assert_eq!(actual.cu_seqlens, expected.cu_seqlens);
        assert_eq!(actual.pixel_values.len(), expected.pixel_values.len());
        assert!(
            actual
                .pixel_values
                .iter()
                .zip(&expected.pixel_values)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "LUT patch packing must match reference f32 bit patterns identically"
        );
        // Verify padded image actually exercised non-zero padding tail (`g.patches > h * w`).
        assert!(
            actual
                .geometry
                .iter()
                .any(|g| g.patches > (g.height / PATCH) * (g.width / PATCH)),
            "test must cover padded patch tails"
        );
    }

    #[test]
    fn pad_exact_fit_early_return_matches_canvas_copy_and_pack_rejects_zero_grid() {
        // Choose an image whose aspect ratio differs slightly from the target geometry so
        // `resized_rgb` enters `pad()`, while Pillow `ImageOps.contain` rounds `(width, height)`
        // onto `(g.width, g.height)`, exercising the zero-copy early return at `pad()`.
        let limits = ImageLimits {
            max_input_pixels: 16_777_216,
            max_encoded_bytes: 64 << 20,
            max_images: 4,
            max_patches_per_image: 9216,
            max_total_patches: 9216,
            patches_per_feature: 9,
        };
        let image = test_rgb(1000, 964);
        let g = geometry(limits, image.width, image.height).unwrap();
        assert!(
            image.width < 8 * image.height && image.width * g.height != image.height * g.width,
            "test image must take the `pad()` branch rather than the exact-aspect fast path"
        );
        let source_ratio = image.width as f64 / image.height as f64;
        let target_ratio = g.width as f64 / g.height as f64;
        let (rw, rh) = if source_ratio > target_ratio {
            (
                g.width,
                ((g.width as f64 / source_ratio).round_ties_even() as usize).max(1),
            )
        } else {
            (
                ((g.height as f64 * source_ratio).round_ties_even() as usize).max(1),
                g.height,
            )
        };
        assert_eq!((rw, rh), (g.width, g.height), "contain rounding must hit pad() early return");

        let (actual_g, actual_px) = resized_rgb(limits, &image).unwrap();
        assert_eq!(actual_g, g);
        // Compare against explicit canvas copy + verbatim reference Pillow resize.
        let expected_resized = resize::tests::reference_pillow(&image, rw, rh);
        let mut expected_canvas = vec![127u8; g.width * g.height * 3];
        let x = ((g.width - rw) as f64 / 2.).round_ties_even() as usize;
        let y = ((g.height - rh) as f64 / 2.).round_ties_even() as usize;
        for row in 0..rh {
            let start = ((y + row) * g.width + x) * 3;
            expected_canvas[start..start + rw * 3]
                .copy_from_slice(&expected_resized[row * rw * 3..(row + 1) * rw * 3]);
        }
        assert_eq!(actual_px, expected_canvas);

        // `pack()` must return a typed error rather than panicking inside `chunks_exact_mut(0)`
        // if a geometry/resize callback supplies zero patch rows or columns.
        let tiny = [test_rgb(14, 14)];
        let zero_w = ImageGeometry {
            height: PATCH,
            width: 0,
            grid_thw: [1, 1, 0],
            patches: 0,
            tokens: 0,
        };
        let err = pack(limits, &tiny, |_| Ok(zero_w), |_| Ok((zero_w, Vec::new())))
            .unwrap_err()
            .to_string();
        assert!(err.contains("zero active patches"), "{err}");
    }

    /// Manual release A/B microbenchmark for DeepSeek-V4.1 `deepseek_row_major` image resize
    /// (`resize::pillow`) and patch packing (`deepseek4::pack`) on 1080p, 4K, and 1024x1024 images,
    /// plus a 4-thread concurrent multi-request burst sharing the global Rayon pool.
    /// Run 3 times: `cargo test --locked --release --manifest-path helios/Cargo.toml --lib --no-default-features --features "server runtime-core frontend" -- frontend::images::deepseek4::tests::bench_deepseek_vision_resize_and_pack --exact --ignored --test-threads=1 --nocapture`
    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_deepseek_vision_resize_and_pack() {
        use std::hint::black_box;
        use std::sync::{Arc, Barrier};
        use std::time::Instant;

        let limits = ImageLimits {
            max_input_pixels: 16_777_216,
            max_encoded_bytes: 64 << 20,
            max_images: 4,
            max_patches_per_image: 9216,
            max_total_patches: 9216,
            patches_per_feature: 9,
        };
        let settings = DeepseekRowMajorImageSettings {
            min_pixels: 295_936,
            max_tokens: 1024,
            max_width_height_ratio: Some(8),
        };
        let cases = [
            ("1080p", 1920usize, 1080usize, 10usize),
            ("4k_3840x2160", 3840usize, 2160usize, 5usize),
            ("square_1024", 1024usize, 1024usize, 15usize),
        ];
        let run_reference = |batch: &[RgbImage]| {
            reference_pack(
                limits,
                black_box(batch),
                |im| deepseek_row_major::geometry(&settings, limits, im.width, im.height),
                |im| {
                    let g = deepseek_row_major::geometry(&settings, limits, im.width, im.height)?;
                    if settings
                        .max_width_height_ratio
                        .is_some_and(|ratio| im.width >= im.height.saturating_mul(ratio))
                        || im.width * g.height == im.height * g.width
                    {
                        Ok((g, resize::tests::reference_pillow(im, g.width, g.height)))
                    } else {
                        let source_ratio = im.width as f64 / im.height as f64;
                        let target_ratio = g.width as f64 / g.height as f64;
                        let (rw, rh) = if source_ratio > target_ratio {
                            (
                                g.width,
                                ((g.width as f64 / source_ratio).round_ties_even() as usize).max(1),
                            )
                        } else {
                            (
                                ((g.height as f64 * source_ratio).round_ties_even() as usize)
                                    .max(1),
                                g.height,
                            )
                        };
                        let resized = resize::tests::reference_pillow(im, rw, rh);
                        let mut canvas = vec![127u8; g.width * g.height * 3];
                        let x = ((g.width - rw) as f64 / 2.).round_ties_even() as usize;
                        let y = ((g.height - rh) as f64 / 2.).round_ties_even() as usize;
                        for row in 0..rh {
                            let start = ((y + row) * g.width + x) * 3;
                            canvas[start..start + rw * 3]
                                .copy_from_slice(&resized[row * rw * 3..(row + 1) * rw * 3]);
                        }
                        Ok((g, canvas))
                    }
                },
            )
            .unwrap()
        };
        let run_fast = |batch: &[RgbImage]| {
            pack(
                limits,
                black_box(batch),
                |im| deepseek_row_major::geometry(&settings, limits, im.width, im.height),
                |im| deepseek_row_major::resized_rgb(&settings, limits, im),
            )
            .unwrap()
        };

        let mut parts = Vec::new();
        for (label, sw, sh, iters) in cases {
            let img = test_rgb(sw, sh);
            let g = deepseek_row_major::geometry(&settings, limits, sw, sh).unwrap();
            let batch = [img];

            // End-to-end resize + pack A/B (with exact bit-level verification).
            let t0 = Instant::now();
            let mut ref_out = None;
            for _ in 0..iters {
                ref_out = Some(black_box(run_reference(&batch)));
            }
            let base_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = Instant::now();
            let mut new_out = None;
            for _ in 0..iters {
                new_out = Some(black_box(run_fast(&batch)));
            }
            let new_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let r = ref_out.unwrap();
            let n = new_out.unwrap();
            assert_eq!(r.pixel_values.len(), n.pixel_values.len());
            assert!(
                r.pixel_values
                    .iter()
                    .zip(&n.pixel_values)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            parts.push(format!(
                "{label}({}x{}->{}x{},{}p): {base_ms:.2}->{new_ms:.2}ms ({:.2}x)",
                sw,
                sh,
                g.width,
                g.height,
                g.patches,
                base_ms / new_ms
            ));
        }
        eprintln!("BENCH deepseek_vision_resize_pack: {}", parts.join(" | "));

        // Multi-request concurrent burst: 4 independent request threads preprocessing 1080p / 4K
        // images simultaneously while sharing the global Rayon pool.
        let mut burst_parts = Vec::new();
        for (label, sw, sh, iters_per_thread) in [("1080p", 1920usize, 1080usize, 4usize), ("4k", 3840usize, 2160usize, 2usize)] {
            let batches: Vec<[RgbImage; 1]> = (0..4).map(|_| [test_rgb(sw, sh)]).collect();
            let measure_burst = |use_fast: bool| -> f64 {
                let barrier = Arc::new(Barrier::new(4));
                let t0 = Instant::now();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(4);
                    for batch in &batches {
                        let barrier = barrier.clone();
                        handles.push(scope.spawn(move || {
                            barrier.wait();
                            for _ in 0..iters_per_thread {
                                let out = if use_fast {
                                    run_fast(batch)
                                } else {
                                    run_reference(batch)
                                };
                                black_box(out.pixel_values.len());
                            }
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
                t0.elapsed().as_secs_f64() * 1e3 / (4 * iters_per_thread) as f64
            };
            let base_ms = measure_burst(false);
            let fast_ms = measure_burst(true);
            burst_parts.push(format!(
                "{label}_4req: {base_ms:.2}->{fast_ms:.2}ms/img ({:.2}x)",
                base_ms / fast_ms
            ));
        }
        eprintln!("BENCH deepseek_vision_concurrent_burst: {}", burst_parts.join(" | "));
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact little-endian CPU tensor records for bounded prepared-input storage.

use super::{ImageGeometry, ProcessedImages};
use crate::Result;

impl ProcessedImages {
    /// Concatenates CPU image batches while preserving view sequence boundaries.
    pub fn append(&mut self, mut images: Self) {
        if self.cu_seqlens.is_empty() {
            self.cu_seqlens.push(0);
        }
        let offset = *self.cu_seqlens.last().unwrap();
        self.cu_seqlens
            .extend(images.cu_seqlens.into_iter().skip(1).map(|n| n + offset));
        self.geometry.append(&mut images.geometry);
        self.pixel_values.append(&mut images.pixel_values);
        self.position_ids.append(&mut images.position_ids);
        self.interpolation_indices
            .append(&mut images.interpolation_indices);
        self.interpolation_weights
            .append(&mut images.interpolation_weights);
    }

    pub fn encoded_len(&self) -> Result<usize> {
        [
            (self.geometry.len(), 56usize),
            (self.pixel_values.len(), 4),
            (self.position_ids.len(), 16),
            (self.interpolation_indices.len(), 32),
            (self.interpolation_weights.len(), 16),
            (self.cu_seqlens.len(), 4),
        ]
        .into_iter()
        .try_fold(9usize + 6 * 8, |total, (count, width)| {
            count
                .checked_mul(width)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| "prepared image serialized extent overflows".into())
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.encoded_len()?];
        let mut writer = Writer(&mut out);
        writer.bytes(b"FLAREIMG\x01")?;
        writer.u64(self.geometry.len() as u64)?;
        for g in &self.geometry {
            writer.u64(g.height as u64)?;
            writer.u64(g.width as u64)?;
            writer.u64(g.patches as u64)?;
            writer.u64(g.tokens as u64)?;
            for n in g.grid_thw {
                writer.i64(n)?;
            }
        }
        writer.u64(self.pixel_values.len() as u64)?;
        writer.f32_slice(&self.pixel_values)?;
        writer.u64(self.position_ids.len() as u64)?;
        writer.i64_slice(self.position_ids.as_flattened())?;
        writer.u64(self.interpolation_indices.len() as u64)?;
        writer.i64_slice(self.interpolation_indices.as_flattened())?;
        writer.u64(self.interpolation_weights.len() as u64)?;
        writer.f32_slice(self.interpolation_weights.as_flattened())?;
        writer.u64(self.cu_seqlens.len() as u64)?;
        writer.i32_slice(&self.cu_seqlens)?;
        if !writer.0.is_empty() {
            return Err("prepared image record length mismatch".into());
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = Reader(bytes);
        if reader.take(9)? != b"FLAREIMG\x01" {
            return Err("invalid prepared image record version".into());
        }
        let count = reader.count(56)?;
        let mut geometry = Vec::with_capacity(count);
        for _ in 0..count {
            let [height, width, patches, tokens] = [
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
            ];
            let grid_thw = [reader.i64()?, reader.i64()?, reader.i64()?];
            geometry.push(ImageGeometry {
                height,
                width,
                patches,
                tokens,
                grid_thw,
            });
        }
        let pixel_values = reader.f32_vec()?;
        let position_ids = reader.i64_array_vec::<2>()?;
        let interpolation_indices = reader.i64_array_vec::<4>()?;
        let interpolation_weights = reader.f32_array_vec::<4>()?;
        let cu_seqlens = reader.i32_vec()?;
        if !reader.0.is_empty() {
            return Err("trailing prepared image record bytes".into());
        }
        Ok(Self {
            geometry,
            pixel_values,
            position_ids,
            interpolation_indices,
            interpolation_weights,
            cu_seqlens,
        })
    }
}

struct Writer<'a>(&'a mut [u8]);
impl<'a> Writer<'a> {
    #[inline]
    fn take(&mut self, n: usize) -> Result<&mut [u8]> {
        if n > self.0.len() {
            return Err("prepared image record writer overflow".into());
        }
        let buf = std::mem::take(&mut self.0);
        let (head, tail) = buf.split_at_mut(n);
        self.0 = tail;
        Ok(head)
    }

    #[inline]
    fn bytes(&mut self, src: &[u8]) -> Result<()> {
        self.take(src.len())?.copy_from_slice(src);
        Ok(())
    }

    #[inline]
    fn u64(&mut self, v: u64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    #[inline]
    fn i64(&mut self, v: i64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }

    fn f32_slice(&mut self, values: &[f32]) -> Result<()> {
        let byte_len = values
            .len()
            .checked_mul(4)
            .ok_or("prepared image serialized extent overflows")?;
        let dst = self.take(byte_len)?;
        let (chunks, _) = dst.as_chunks_mut::<4>();
        for (d, &v) in chunks.iter_mut().zip(values) {
            *d = v.to_le_bytes();
        }
        Ok(())
    }

    fn i32_slice(&mut self, values: &[i32]) -> Result<()> {
        let byte_len = values
            .len()
            .checked_mul(4)
            .ok_or("prepared image serialized extent overflows")?;
        let dst = self.take(byte_len)?;
        let (chunks, _) = dst.as_chunks_mut::<4>();
        for (d, &v) in chunks.iter_mut().zip(values) {
            *d = v.to_le_bytes();
        }
        Ok(())
    }

    fn i64_slice(&mut self, values: &[i64]) -> Result<()> {
        let byte_len = values
            .len()
            .checked_mul(8)
            .ok_or("prepared image serialized extent overflows")?;
        let dst = self.take(byte_len)?;
        let (chunks, _) = dst.as_chunks_mut::<8>();
        for (d, &v) in chunks.iter_mut().zip(values) {
            *d = v.to_le_bytes();
        }
        Ok(())
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let result = self.0.get(..n).ok_or("truncated prepared image record")?;
        self.0 = &self.0[n..];
        Ok(result)
    }

    #[inline]
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| "prepared image extent exceeds address space".into())
    }

    #[inline]
    fn count(&mut self, width: usize) -> Result<usize> {
        let n = self.usize()?;
        if n > self.0.len() / width {
            return Err("truncated prepared image extent".into());
        }
        Ok(n)
    }

    #[inline]
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        let count = self.count(4)?;
        let raw = self.take(count * 4)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }

    fn i32_vec(&mut self) -> Result<Vec<i32>> {
        let count = self.count(4)?;
        let raw = self.take(count * 4)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().map(|&b| i32::from_le_bytes(b)).collect())
    }

    fn i64_array_vec<const K: usize>(&mut self) -> Result<Vec<[i64; K]>> {
        let count = self.count(K * 8)?;
        let raw = self.take(count * K * 8)?;
        let (chunks, _) = raw.as_chunks::<8>();
        let mut out = vec![[0i64; K]; count];
        for (dst, &b) in out.as_flattened_mut().iter_mut().zip(chunks) {
            *dst = i64::from_le_bytes(b);
        }
        Ok(out)
    }

    fn f32_array_vec<const K: usize>(&mut self) -> Result<Vec<[f32; K]>> {
        let count = self.count(K * 4)?;
        let raw = self.take(count * K * 4)?;
        let (chunks, _) = raw.as_chunks::<4>();
        let mut out = vec![[0.0f32; K]; count];
        for (dst, &b) in out.as_flattened_mut().iter_mut().zip(chunks) {
            *dst = f32::from_le_bytes(b);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_encode(images: &ProcessedImages) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(images.encoded_len()?);
        out.extend_from_slice(b"FLAREIMG\x01");
        out.extend_from_slice(&(images.geometry.len() as u64).to_le_bytes());
        for g in &images.geometry {
            for n in [g.height, g.width, g.patches, g.tokens] {
                out.extend_from_slice(&(n as u64).to_le_bytes());
            }
            for n in g.grid_thw {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        out.extend_from_slice(&(images.pixel_values.len() as u64).to_le_bytes());
        for n in &images.pixel_values {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.position_ids.len() as u64).to_le_bytes());
        for n in images.position_ids.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.interpolation_indices.len() as u64).to_le_bytes());
        for n in images.interpolation_indices.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.interpolation_weights.len() as u64).to_le_bytes());
        for n in images.interpolation_weights.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.cu_seqlens.len() as u64).to_le_bytes());
        for n in &images.cu_seqlens {
            out.extend_from_slice(&n.to_le_bytes());
        }
        Ok(out)
    }

    fn reference_decode(bytes: &[u8]) -> Result<ProcessedImages> {
        let mut reader = Reader(bytes);
        if reader.take(9)? != b"FLAREIMG\x01" {
            return Err("invalid prepared image record version".into());
        }
        let count = reader.count(56)?;
        let mut geometry = Vec::with_capacity(count);
        for _ in 0..count {
            let [height, width, patches, tokens] = [
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
            ];
            let grid_thw = [reader.i64()?, reader.i64()?, reader.i64()?];
            geometry.push(ImageGeometry {
                height,
                width,
                patches,
                tokens,
                grid_thw,
            });
        }
        let count = reader.count(4)?;
        let mut pixel_values = Vec::with_capacity(count);
        for _ in 0..count {
            pixel_values.push(f32::from_le_bytes(reader.take(4)?.try_into().unwrap()));
        }
        let count = reader.count(16)?;
        let mut position_ids = Vec::with_capacity(count);
        for _ in 0..count {
            position_ids.push([reader.i64()?, reader.i64()?]);
        }
        let count = reader.count(32)?;
        let mut interpolation_indices = Vec::with_capacity(count);
        for _ in 0..count {
            interpolation_indices.push([
                reader.i64()?,
                reader.i64()?,
                reader.i64()?,
                reader.i64()?,
            ]);
        }
        let count = reader.count(16)?;
        let mut interpolation_weights = Vec::with_capacity(count);
        for _ in 0..count {
            interpolation_weights.push([
                f32::from_le_bytes(reader.take(4)?.try_into().unwrap()),
                f32::from_le_bytes(reader.take(4)?.try_into().unwrap()),
                f32::from_le_bytes(reader.take(4)?.try_into().unwrap()),
                f32::from_le_bytes(reader.take(4)?.try_into().unwrap()),
            ]);
        }
        let count = reader.count(4)?;
        let mut cu_seqlens = Vec::with_capacity(count);
        for _ in 0..count {
            cu_seqlens.push(i32::from_le_bytes(reader.take(4)?.try_into().unwrap()));
        }
        if !reader.0.is_empty() {
            return Err("trailing prepared image record bytes".into());
        }
        Ok(ProcessedImages {
            geometry,
            pixel_values,
            position_ids,
            interpolation_indices,
            interpolation_weights,
            cu_seqlens,
        })
    }

    fn synthetic_processed(patches: usize, with_interpolation: bool) -> ProcessedImages {
        ProcessedImages {
            geometry: vec![ImageGeometry {
                height: 1344,
                width: 1344,
                grid_thw: [1, 96, 96],
                patches,
                tokens: patches / 9,
            }],
            pixel_values: (0..patches * 588)
                .map(|i| ((i % 256) as f32) * (1.0 / 255.0) - 0.5)
                .collect(),
            position_ids: (0..patches)
                .map(|i| [(i / 96) as i64, (i % 96) as i64])
                .collect(),
            interpolation_indices: if with_interpolation {
                (0..patches)
                    .map(|i| [i as i64, i as i64 + 1, i as i64 + 2, i as i64 + 3])
                    .collect()
            } else {
                Vec::new()
            },
            interpolation_weights: if with_interpolation {
                (0..patches).map(|_| [0.25, 0.25, 0.25, 0.25]).collect()
            } else {
                Vec::new()
            },
            cu_seqlens: vec![0, patches as i32],
        }
    }

    #[test]
    fn bulk_encode_decode_matches_reference_bit_for_bit() {
        for with_interp in [false, true] {
            let mut sample = synthetic_processed(63, with_interp);
            sample.pixel_values[0] = -0.0;
            sample.pixel_values[1] = f32::MIN_POSITIVE;
            sample.pixel_values[2] = f32::from_bits(0x7fc0_1234);
            let fast_enc = sample.encode().unwrap();
            let ref_enc = reference_encode(&sample).unwrap();
            assert_eq!(fast_enc, ref_enc);
            assert_eq!(fast_enc.capacity(), fast_enc.len());

            let fast_dec = ProcessedImages::decode(&fast_enc).unwrap();
            let ref_dec = reference_decode(&fast_enc).unwrap();
            assert_eq!(fast_dec.geometry, ref_dec.geometry);
            assert_eq!(
                fast_dec.pixel_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_dec.pixel_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(fast_dec.position_ids, ref_dec.position_ids);
            assert_eq!(fast_dec.interpolation_indices, ref_dec.interpolation_indices);
            assert_eq!(fast_dec.interpolation_weights, ref_dec.interpolation_weights);
            assert_eq!(fast_dec.cu_seqlens, ref_dec.cu_seqlens);
            assert_eq!(fast_dec.pixel_values.capacity(), fast_dec.pixel_values.len());
            assert_eq!(fast_dec.position_ids.capacity(), fast_dec.position_ids.len());
            assert_eq!(fast_dec.cu_seqlens.capacity(), fast_dec.cu_seqlens.len());
        }
    }

    #[test]
    fn writer_take_rejects_short_buffer_without_panicking() {
        let mut small = [0u8; 7];
        let mut writer = Writer(&mut small);
        assert!(writer.u64(42).is_err());
        assert!(writer.bytes(&[1, 2, 3, 4]).is_ok());
        assert!(writer.i32_slice(&[1, 2]).is_err());
    }

    #[test]
    #[ignore = "microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_vision_record_encode_decode() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1080p (2,691 patches = 6.08 MiB) and 4K (9,216 patches = 20.81 MiB) DeepSeek-V4.1 shapes.
        for &(label, patches) in &[("1080p_2691p", 2_691usize), ("4k_9216p", 9_216usize)] {
            let sample = synthetic_processed(patches, false);
            let encoded = sample.encode().unwrap();
            assert_eq!(encoded, reference_encode(&sample).unwrap());

            for _ in 0..2 {
                black_box(reference_encode(black_box(&sample)).unwrap());
                black_box(black_box(&sample).encode().unwrap());
                black_box(reference_decode(black_box(&encoded)).unwrap());
                black_box(ProcessedImages::decode(black_box(&encoded)).unwrap());
            }

            let rounds = 8;
            let (mut enc_base_ns, mut enc_new_ns) = (0u128, 0u128);
            let (mut dec_base_ns, mut dec_new_ns) = (0u128, 0u128);
            for r in 0..rounds {
                if r % 2 == 0 {
                    let t0 = Instant::now();
                    black_box(reference_encode(black_box(&sample)).unwrap());
                    enc_base_ns += t0.elapsed().as_nanos();
                    let t1 = Instant::now();
                    black_box(black_box(&sample).encode().unwrap());
                    enc_new_ns += t1.elapsed().as_nanos();

                    let t2 = Instant::now();
                    black_box(reference_decode(black_box(&encoded)).unwrap());
                    dec_base_ns += t2.elapsed().as_nanos();
                    let t3 = Instant::now();
                    black_box(ProcessedImages::decode(black_box(&encoded)).unwrap());
                    dec_new_ns += t3.elapsed().as_nanos();
                } else {
                    let t1 = Instant::now();
                    black_box(black_box(&sample).encode().unwrap());
                    enc_new_ns += t1.elapsed().as_nanos();
                    let t0 = Instant::now();
                    black_box(reference_encode(black_box(&sample)).unwrap());
                    enc_base_ns += t0.elapsed().as_nanos();

                    let t3 = Instant::now();
                    black_box(ProcessedImages::decode(black_box(&encoded)).unwrap());
                    dec_new_ns += t3.elapsed().as_nanos();
                    let t2 = Instant::now();
                    black_box(reference_decode(black_box(&encoded)).unwrap());
                    dec_base_ns += t2.elapsed().as_nanos();
                }
            }
            let eb = enc_base_ns as f64 / rounds as f64 / 1e6;
            let en = enc_new_ns as f64 / rounds as f64 / 1e6;
            let db = dec_base_ns as f64 / rounds as f64 / 1e6;
            let dn = dec_new_ns as f64 / rounds as f64 / 1e6;
            let mib = encoded.len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "BENCH record_encode_{label} ({mib:.2} MiB): base={eb:.3} ms new={en:.3} ms speedup={:.2}x",
                eb / en
            );
            eprintln!(
                "BENCH record_decode_{label} ({mib:.2} MiB): base={db:.3} ms new={dn:.3} ms speedup={:.2}x",
                db / dn
            );
        }
    }
}

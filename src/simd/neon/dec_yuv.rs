//! NEON decoder kernel: upsampling and YUV to RGB of 16 pixels a step.

use super::mem::*;
use crate::simd::dec_yuv::PairsFn;
use std::arch::aarch64::*;

pub(in crate::simd) fn detect() -> Option<PairsFn> {
    std::arch::is_aarch64_feature_detected!("neon").then_some(pairs as PairsFn)
}

/// Dispatch: the kernel is a safe `#[target_feature(enable = "neon")]` fn, so calling it from
/// here needs `unsafe`. Only reachable through `detect`, which checked NEON.
#[allow(unsafe_code)]
fn pairs(dst: &mut [u8], y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], step: usize) -> usize {
    // SAFETY: `detect` returned this fn only after `is_aarch64_feature_detected!("neon")`.
    unsafe { pairs_kernel(dst, y, near, far, step) }
}

/// The 16 upsampled chroma bytes of pixels 2k..2k + 16 (`vp8dec::yuv::pairs`' `l` and `rr`).
#[target_feature(enable = "neon")]
#[inline]
fn upsample(near: &[u8], far: &[u8]) -> uint8x16_t {
    let wide = |a: &[u8], i: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&a[i..i + 8]);
        vmovl_u8(load64(&b))
    };
    let (n0, n1, f0, f1) = (wide(near, 0), wide(near, 1), wide(far, 0), wide(far, 1));
    let sum = vaddq_u16(
        vaddq_u16(n0, n1),
        vaddq_u16(vaddq_u16(f0, f1), vdupq_n_u16(8)),
    );
    let mix = |d: uint16x8_t, own: uint16x8_t| {
        let t = vaddq_u16(sum, vaddq_u16(d, d));
        vshrq_n_u16::<1>(vaddq_u16(vshrq_n_u16::<3>(t), own))
    };
    let l = mix(vaddq_u16(n1, f0), n0);
    let r = mix(vaddq_u16(n0, f1), n1);
    vreinterpretq_u8_u16(vorrq_u16(l, vshlq_n_u16::<8>(r)))
}

/// R, G and B bytes of 8 pixels.
#[target_feature(enable = "neon")]
#[inline]
fn rgb(y: uint8x8_t, u: uint8x8_t, v: uint8x8_t) -> [uint8x8_t; 3] {
    // `mult_hi`: x * c >> 8.
    let hi = |x: uint8x8_t, c: u16| {
        let x = vmovl_u8(x);
        vcombine_u16(
            vshrn_n_u32::<8>(vmull_n_u16(vget_low_u16(x), c)),
            vshrn_n_u32::<8>(vmull_n_u16(vget_high_u16(x), c)),
        )
    };
    let s = vreinterpretq_s16_u16;
    let y1 = hi(y, 19077);
    let r = vaddq_s16(s(y1), vsubq_s16(s(hi(v, 26149)), vdupq_n_s16(14234)));
    let g = vsubq_s16(
        vaddq_s16(s(y1), vdupq_n_s16(8708)),
        s(vaddq_u16(hi(u, 6419), hi(v, 13320))),
    );
    // B reaches past i16: unsigned, saturating at 0, which is the clip.
    let b = vqsubq_u16(vqaddq_u16(y1, hi(u, 33050)), vdupq_n_u16(17685));
    [
        vqshrun_n_s16::<6>(r),
        vqshrun_n_s16::<6>(g),
        vqmovn_u16(vshrq_n_u16::<6>(b)),
    ]
}

#[target_feature(enable = "neon")]
fn pairs_kernel(dst: &mut [u8], y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], step: usize) -> usize {
    let m = y.len() / 2;
    if m < 8 {
        return 0;
    }
    let mut k = 0;
    while k < m {
        // The last block overlaps the one before; it writes the same bytes again.
        let at = k.min(m - 8);
        let mut luma = [0u8; 16];
        luma.copy_from_slice(&y[2 * at..2 * at + 16]);
        let luma = load128(&luma);
        let u = upsample(&near[0][at..at + 9], &far[0][at..at + 9]);
        let v = upsample(&near[1][at..at + 9], &far[1][at..at + 9]);
        let lo = rgb(vget_low_u8(luma), vget_low_u8(u), vget_low_u8(v));
        let hi = rgb(vget_high_u8(luma), vget_high_u8(u), vget_high_u8(v));
        let [r, g, b] = [0, 1, 2].map(|i| vcombine_u8(lo[i], hi[i]));
        let out = &mut dst[2 * at * step..][..16 * step];
        if step == 4 {
            let out = &mut out.as_chunks_mut::<64>().0[0];
            store4x16(out, uint8x16x4_t(r, g, b, vdupq_n_u8(255)));
        } else {
            let out = &mut out.as_chunks_mut::<48>().0[0];
            store3x16(out, uint8x16x3_t(r, g, b));
        }
        k += 8;
    }
    m
}

//! AVX2 decoder kernel: upsampling and YUV to RGB of 32 pixels a step.

use super::mem::*;
use crate::simd::dec_yuv::PairsFn;
use std::arch::x86_64::*;

pub(in crate::simd) fn detect() -> Option<PairsFn> {
    is_x86_feature_detected!("avx2").then_some(pairs as PairsFn)
}

/// Dispatch: the kernel is a safe `#[target_feature(enable = "avx2")]` fn, so calling it from
/// here needs `unsafe`. Only reachable through `detect`, which checked AVX2.
#[allow(unsafe_code)]
fn pairs(dst: &mut [u8], y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], step: usize) -> usize {
    // SAFETY: `detect` returned this fn only after `is_x86_feature_detected!("avx2")`.
    unsafe { pairs_kernel(dst, y, near, far, step) }
}

/// The 32 upsampled chroma bytes of pixels 2k..2k + 32 (`vp8dec::yuv::pairs`' `l` and `rr`).
#[target_feature(enable = "avx2")]
#[inline]
fn upsample(near: &[u8; 17], far: &[u8; 17]) -> __m256i {
    let wide = |a: &[u8; 17], i: usize| {
        let mut b = [0u8; 16];
        b.copy_from_slice(&a[i..i + 16]);
        _mm256_cvtepu8_epi16(load128(&b))
    };
    let (n0, n1, f0, f1) = (wide(near, 0), wide(near, 1), wide(far, 0), wide(far, 1));
    let sum = _mm256_add_epi16(
        _mm256_add_epi16(n0, n1),
        _mm256_add_epi16(_mm256_add_epi16(f0, f1), _mm256_set1_epi16(8)),
    );
    let mix = |d: __m256i, own: __m256i| {
        let t = _mm256_add_epi16(sum, _mm256_add_epi16(d, d));
        _mm256_srli_epi16::<1>(_mm256_add_epi16(_mm256_srli_epi16::<3>(t), own))
    };
    let l = mix(_mm256_add_epi16(n1, f0), n0);
    let r = mix(_mm256_add_epi16(n0, f1), n1);
    _mm256_or_si256(l, _mm256_slli_epi16::<8>(r))
}

/// R, G and B of 16 pixels whose samples are in the high bytes of the u16 lanes, as i16 before
/// the clip to a byte.
#[target_feature(enable = "avx2")]
#[inline]
fn rgb(y: __m256i, u: __m256i, v: __m256i) -> [__m256i; 3] {
    // (x << 8) * c >> 16 is `mult_hi`.
    let hi = |x, c: u16| _mm256_mulhi_epu16(x, _mm256_set1_epi16(c as i16));
    let y1 = hi(y, 19077);
    let r = _mm256_add_epi16(y1, _mm256_sub_epi16(hi(v, 26149), _mm256_set1_epi16(14234)));
    let g = _mm256_sub_epi16(
        _mm256_add_epi16(y1, _mm256_set1_epi16(8708)),
        _mm256_add_epi16(hi(u, 6419), hi(v, 13320)),
    );
    // B reaches past i16: unsigned, saturating at 0, which is the clip.
    let b = _mm256_subs_epu16(
        _mm256_adds_epu16(y1, hi(u, 33050)),
        _mm256_set1_epi16(17685),
    );
    [
        _mm256_srai_epi16::<6>(r),
        _mm256_srai_epi16::<6>(g),
        _mm256_srli_epi16::<6>(b),
    ]
}

/// Writes four vectors of RGBA pixels as 96 bytes of RGB, one 128-bit lane of each.
#[target_feature(enable = "avx2")]
#[inline]
fn store_rgb(dst: &mut [u8; 48], p: [__m128i; 4]) {
    let drop = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    let [a, b, c, d] = p.map(|v| _mm_shuffle_epi8(v, drop));
    let out = [
        _mm_or_si128(a, _mm_slli_si128::<12>(b)),
        _mm_or_si128(_mm_srli_si128::<4>(b), _mm_slli_si128::<8>(c)),
        _mm_or_si128(_mm_srli_si128::<8>(c), _mm_slli_si128::<4>(d)),
    ];
    for (o, v) in dst.as_chunks_mut::<16>().0.iter_mut().zip(out) {
        store128(o, v);
    }
}

#[target_feature(enable = "avx2")]
fn pairs_kernel(dst: &mut [u8], y: &[u8], near: [&[u8]; 2], far: [&[u8]; 2], step: usize) -> usize {
    let m = y.len() / 2;
    if m < 16 {
        return 0;
    }
    let mut k = 0;
    while k < m {
        // The last block overlaps the one before; it writes the same bytes again.
        let at = k.min(m - 16);
        let chroma = |p: &[u8]| {
            let mut a = [0u8; 17];
            a.copy_from_slice(&p[at..at + 17]);
            a
        };
        let mut luma = [0u8; 32];
        luma.copy_from_slice(&y[2 * at..2 * at + 32]);
        let luma = load256(&luma);
        let u = upsample(&chroma(near[0]), &chroma(far[0]));
        let v = upsample(&chroma(near[1]), &chroma(far[1]));
        let zero = _mm256_setzero_si256();
        let lo = rgb(
            _mm256_unpacklo_epi8(zero, luma),
            _mm256_unpacklo_epi8(zero, u),
            _mm256_unpacklo_epi8(zero, v),
        );
        let hi = rgb(
            _mm256_unpackhi_epi8(zero, luma),
            _mm256_unpackhi_epi8(zero, u),
            _mm256_unpackhi_epi8(zero, v),
        );
        let [r, g, b] = [0, 1, 2].map(|i| _mm256_packus_epi16(lo[i], hi[i]));
        let a = _mm256_set1_epi8(-1);
        let (rg0, rg1) = (_mm256_unpacklo_epi8(r, g), _mm256_unpackhi_epi8(r, g));
        let (ba0, ba1) = (_mm256_unpacklo_epi8(b, a), _mm256_unpackhi_epi8(b, a));
        // Pixels 0-3 | 16-19, 4-7 | 20-23, 8-11 | 24-27 and 12-15 | 28-31.
        let p = [
            _mm256_unpacklo_epi16(rg0, ba0),
            _mm256_unpackhi_epi16(rg0, ba0),
            _mm256_unpacklo_epi16(rg1, ba1),
            _mm256_unpackhi_epi16(rg1, ba1),
        ];
        let out = &mut dst[2 * at * step..][..32 * step];
        if step == 4 {
            let q = [
                _mm256_permute2x128_si256::<0x20>(p[0], p[1]),
                _mm256_permute2x128_si256::<0x20>(p[2], p[3]),
                _mm256_permute2x128_si256::<0x31>(p[0], p[1]),
                _mm256_permute2x128_si256::<0x31>(p[2], p[3]),
            ];
            for (o, v) in out.as_chunks_mut::<32>().0.iter_mut().zip(q) {
                store256(o, v);
            }
        } else {
            let halves = out.as_chunks_mut::<48>().0;
            store_rgb(&mut halves[0], p.map(|v| _mm256_castsi256_si128(v)));
            store_rgb(&mut halves[1], p.map(|v| _mm256_extracti128_si256::<1>(v)));
        }
        k += 16;
    }
    m
}

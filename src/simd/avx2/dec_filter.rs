//! AVX2 decoder kernel: the loop filter on 16 lanes (libwebp's dec_sse2.c, in 128-bit VEX code).

use super::mem::*;
use crate::simd::dec_filter::{Edge, EdgeFn, Kind};
use std::arch::x86_64::*;

pub(in crate::simd) fn detect() -> Option<EdgeFn> {
    is_x86_feature_detected!("avx2").then_some(edge as EdgeFn)
}

/// Dispatch: the kernel is a safe `#[target_feature(enable = "avx2")]` fn, so calling it from
/// here needs `unsafe`. Only reachable through `detect`, which checked AVX2.
#[allow(unsafe_code)]
fn edge(a: &mut [u8], b: Option<&mut [u8]>, p: usize, stride: usize, vertical: bool, e: Edge) {
    // SAFETY: `detect` returned this fn only after `is_x86_feature_detected!("avx2")`.
    unsafe { edge_kernel(a, b, p, stride, vertical, e) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn row8(b: &[u8], at: usize) -> __m128i {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    loadl64(&a)
}

#[target_feature(enable = "avx2")]
#[inline]
fn put8(b: &mut [u8], at: usize, v: __m128i) {
    let mut a = [0u8; 8];
    storel64(&mut a, v);
    b[at..at + 8].copy_from_slice(&a);
}

/// 16 rows of 8 bytes to 8 columns of 16.
#[target_feature(enable = "avx2")]
#[inline]
fn columns(r: [__m128i; 16]) -> [__m128i; 8] {
    let t: [__m128i; 8] = std::array::from_fn(|i| _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]));
    // Columns 0-3 and 4-7 of rows 4i..4i + 4.
    let u: [__m128i; 4] = std::array::from_fn(|i| _mm_unpacklo_epi16(t[2 * i], t[2 * i + 1]));
    let w: [__m128i; 4] = std::array::from_fn(|i| _mm_unpackhi_epi16(t[2 * i], t[2 * i + 1]));
    let pairs = [
        (
            _mm_unpacklo_epi32(u[0], u[1]),
            _mm_unpacklo_epi32(u[2], u[3]),
        ),
        (
            _mm_unpackhi_epi32(u[0], u[1]),
            _mm_unpackhi_epi32(u[2], u[3]),
        ),
        (
            _mm_unpacklo_epi32(w[0], w[1]),
            _mm_unpacklo_epi32(w[2], w[3]),
        ),
        (
            _mm_unpackhi_epi32(w[0], w[1]),
            _mm_unpackhi_epi32(w[2], w[3]),
        ),
    ];
    std::array::from_fn(|i| {
        let (lo, hi) = pairs[i / 2];
        if i % 2 == 0 {
            _mm_unpacklo_epi64(lo, hi)
        } else {
            _mm_unpackhi_epi64(lo, hi)
        }
    })
}

/// 8 columns of 16 bytes to 16 rows of 8, two a vector: rows 2i and 2i + 1 in `out[i]`.
#[target_feature(enable = "avx2")]
#[inline]
fn rows(c: [__m128i; 8]) -> [__m128i; 8] {
    let mut out = [_mm_setzero_si128(); 8];
    for (half, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let a: [__m128i; 4] = std::array::from_fn(|i| {
            if half == 0 {
                _mm_unpacklo_epi8(c[2 * i], c[2 * i + 1])
            } else {
                _mm_unpackhi_epi8(c[2 * i], c[2 * i + 1])
            }
        });
        let (b0, b1) = (
            _mm_unpacklo_epi16(a[0], a[1]),
            _mm_unpackhi_epi16(a[0], a[1]),
        );
        let (b2, b3) = (
            _mm_unpacklo_epi16(a[2], a[3]),
            _mm_unpackhi_epi16(a[2], a[3]),
        );
        *out = [
            _mm_unpacklo_epi32(b0, b2),
            _mm_unpackhi_epi32(b0, b2),
            _mm_unpacklo_epi32(b1, b3),
            _mm_unpackhi_epi32(b1, b3),
        ];
    }
    out
}

#[target_feature(enable = "avx2")]
#[inline]
fn abd(a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
}

/// All ones in the lanes with `v <= t`.
#[target_feature(enable = "avx2")]
#[inline]
fn le(v: __m128i, t: u8) -> __m128i {
    _mm_cmpeq_epi8(
        _mm_subs_epu8(v, _mm_set1_epi8(t as i8)),
        _mm_setzero_si128(),
    )
}

/// `v >> 3` of signed bytes.
#[target_feature(enable = "avx2")]
#[inline]
fn sra3(v: __m128i) -> __m128i {
    let lo = _mm_srai_epi16::<11>(_mm_unpacklo_epi8(v, v));
    let hi = _mm_srai_epi16::<11>(_mm_unpackhi_epi8(v, v));
    _mm_packs_epi16(lo, hi)
}

/// Filters p2..q2 in place; `c` is p3 p2 p1 p0 q0 q1 q2 q3.
#[target_feature(enable = "avx2")]
#[inline]
fn filter(c: &mut [__m128i; 8], e: Edge) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *c;
    // 4 |p0 - q0| + |p1 - q1| <= 2 thresh + 1, as 2 |p0 - q0| + |p1 - q1| / 2 <= thresh.
    let d0 = abd(p0, q0);
    let half = _mm_and_si128(_mm_srli_epi16::<1>(abd(p1, q1)), _mm_set1_epi8(0x7f));
    let mut mask = le(_mm_adds_epu8(_mm_adds_epu8(d0, d0), half), e.thresh);
    let near = _mm_max_epu8(abd(p1, p0), abd(q1, q0));
    if !matches!(e.kind, Kind::Simple) {
        let far = _mm_max_epu8(
            _mm_max_epu8(abd(p3, p2), abd(p2, p1)),
            _mm_max_epu8(abd(q3, q2), abd(q2, q1)),
        );
        mask = _mm_and_si128(mask, le(_mm_max_epu8(near, far), e.ithresh));
    }
    // Signed from here, so that saturation is the clip.
    let sign = _mm_set1_epi8(-128);
    let [p2, p1, p0, q0, q1, q2] = [p2, p1, p0, q0, q1, q2].map(|v| _mm_xor_si128(v, sign));
    let outer = _mm_subs_epi8(p1, q1);
    let step = _mm_subs_epi8(q0, p0);
    let base = |start: __m128i| {
        let a = _mm_adds_epi8(start, step);
        _mm_adds_epi8(_mm_adds_epi8(a, step), step)
    };
    // filter2's two steps from `a`, added to p0 and taken from q0.
    let two = |a: __m128i| {
        (
            sra3(_mm_adds_epi8(a, _mm_set1_epi8(4))),
            sra3(_mm_adds_epi8(a, _mm_set1_epi8(3))),
        )
    };
    // All ones where there is no high edge variance.
    let smooth = le(near, e.hev);
    let out = match e.kind {
        Kind::Simple => {
            let (a1, a2) = two(_mm_and_si128(base(outer), mask));
            [p2, p1, _mm_adds_epi8(p0, a2), _mm_subs_epi8(q0, a1), q1, q2]
        }
        Kind::Inner => {
            // p1 - q1 counts only with high variance, and then p1 and q1 stay.
            let a = _mm_and_si128(base(_mm_andnot_si128(smooth, outer)), mask);
            let (a1, a2) = two(a);
            // (a1 + 1) >> 1, signed, through the unsigned average.
            let a3 = _mm_sub_epi8(
                _mm_avg_epu8(_mm_add_epi8(a1, sign), _mm_setzero_si128()),
                _mm_set1_epi8(64),
            );
            let a3 = _mm_and_si128(a3, smooth);
            [
                p2,
                _mm_adds_epi8(p1, a3),
                _mm_adds_epi8(p0, a2),
                _mm_subs_epi8(q0, a1),
                _mm_subs_epi8(q1, a3),
                q2,
            ]
        }
        Kind::Mb => {
            let a = _mm_and_si128(base(outer), mask);
            let (a1, a2) = two(_mm_andnot_si128(smooth, a));
            let (p0, q0) = (_mm_adds_epi8(p0, a2), _mm_subs_epi8(q0, a1));
            let a = _mm_and_si128(a, smooth);
            // a << 8 in the high byte, times k << 8, >> 16 is k a.
            let zero = _mm_setzero_si128();
            let lo = _mm_mulhi_epi16(_mm_unpacklo_epi8(zero, a), _mm_set1_epi16(9 << 8));
            let hi = _mm_mulhi_epi16(_mm_unpackhi_epi8(zero, a), _mm_set1_epi16(9 << 8));
            // (k 9a + 63) >> 7 for k = 3, 2 and 1.
            let tap = |k: i16| {
                let f = |v| {
                    let v = _mm_mullo_epi16(v, _mm_set1_epi16(k));
                    _mm_srai_epi16::<7>(_mm_add_epi16(v, _mm_set1_epi16(63)))
                };
                _mm_packs_epi16(f(lo), f(hi))
            };
            let (w1, w2, w3) = (tap(3), tap(2), tap(1));
            [
                _mm_adds_epi8(p2, w3),
                _mm_adds_epi8(p1, w2),
                _mm_adds_epi8(p0, w1),
                _mm_subs_epi8(q0, w1),
                _mm_subs_epi8(q1, w2),
                _mm_subs_epi8(q2, w3),
            ]
        }
    };
    for (c, v) in c[1..7].iter_mut().zip(out) {
        *c = _mm_xor_si128(v, sign);
    }
}

#[target_feature(enable = "avx2")]
fn edge_kernel(
    a: &mut [u8],
    b: Option<&mut [u8]>,
    p: usize,
    stride: usize,
    vertical: bool,
    e: Edge,
) {
    if vertical {
        let at = p - 4;
        let mut r = [_mm_setzero_si128(); 16];
        match &b {
            None => {
                for (i, r) in r.iter_mut().enumerate() {
                    *r = row8(a, at + i * stride);
                }
            }
            Some(b) => {
                for i in 0..8 {
                    r[i] = row8(a, at + i * stride);
                    r[8 + i] = row8(b, at + i * stride);
                }
            }
        }
        let mut c = columns(r);
        filter(&mut c, e);
        let out = rows(c);
        let out: [__m128i; 16] = std::array::from_fn(|i| {
            let v = out[i / 2];
            if i % 2 == 0 {
                v
            } else {
                _mm_unpackhi_epi64(v, v)
            }
        });
        match b {
            None => {
                for (i, v) in out.into_iter().enumerate() {
                    put8(a, at + i * stride, v);
                }
            }
            Some(b) => {
                for i in 0..8 {
                    put8(a, at + i * stride, out[i]);
                    put8(b, at + i * stride, out[8 + i]);
                }
            }
        }
        return;
    }
    let at = p - 4 * stride;
    match b {
        None => {
            let mut c: [__m128i; 8] = std::array::from_fn(|i| {
                let mut v = [0u8; 16];
                v.copy_from_slice(&a[at + i * stride..at + i * stride + 16]);
                load128(&v)
            });
            filter(&mut c, e);
            for (i, v) in c.iter().enumerate().take(7).skip(1) {
                let mut o = [0u8; 16];
                store128(&mut o, *v);
                a[at + i * stride..at + i * stride + 16].copy_from_slice(&o);
            }
        }
        Some(b) => {
            let mut c: [__m128i; 8] = std::array::from_fn(|i| {
                _mm_unpacklo_epi64(row8(a, at + i * stride), row8(b, at + i * stride))
            });
            filter(&mut c, e);
            for (i, v) in c.iter().enumerate().take(7).skip(1) {
                put8(a, at + i * stride, *v);
                put8(b, at + i * stride, _mm_unpackhi_epi64(*v, *v));
            }
        }
    }
}

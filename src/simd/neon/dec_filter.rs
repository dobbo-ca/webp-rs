//! NEON decoder kernel: the loop filter on 16 lanes (libwebp's dec_neon.c).

use super::mem::*;
use crate::simd::dec_filter::{Edge, EdgeFn, Kind};
use std::arch::aarch64::*;

pub(in crate::simd) fn detect() -> Option<EdgeFn> {
    std::arch::is_aarch64_feature_detected!("neon").then_some(edge as EdgeFn)
}

/// Dispatch: the kernel is a safe `#[target_feature(enable = "neon")]` fn, so calling it from
/// here needs `unsafe`. Only reachable through `detect`, which checked NEON.
#[allow(unsafe_code)]
fn edge(a: &mut [u8], b: Option<&mut [u8]>, p: usize, stride: usize, vertical: bool, e: Edge) {
    // SAFETY: `detect` returned this fn only after `is_aarch64_feature_detected!("neon")`.
    unsafe { edge_kernel(a, b, p, stride, vertical, e) }
}

#[target_feature(enable = "neon")]
#[inline]
fn row8(b: &[u8], at: usize) -> uint8x8_t {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    load64(&a)
}

#[target_feature(enable = "neon")]
#[inline]
fn put8(b: &mut [u8], at: usize, v: uint8x8_t) {
    let mut a = [0u8; 8];
    store64(&mut a, v);
    b[at..at + 8].copy_from_slice(&a);
}

/// Transposes the 8x8 in the low halves and the 8x8 in the high halves. Its own inverse.
#[target_feature(enable = "neon")]
#[inline]
fn transpose(r: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let a: [uint8x16x2_t; 4] = std::array::from_fn(|i| vtrnq_u8(r[2 * i], r[2 * i + 1]));
    let b =
        |x: uint8x16_t, y: uint8x16_t| vtrnq_u16(vreinterpretq_u16_u8(x), vreinterpretq_u16_u8(y));
    let (b0, b1) = (b(a[0].0, a[1].0), b(a[0].1, a[1].1));
    let (b2, b3) = (b(a[2].0, a[3].0), b(a[2].1, a[3].1));
    let c = |x: uint16x8_t, y: uint16x8_t| {
        let t = vtrnq_u32(vreinterpretq_u32_u16(x), vreinterpretq_u32_u16(y));
        (vreinterpretq_u8_u32(t.0), vreinterpretq_u8_u32(t.1))
    };
    let (c0, c4) = c(b0.0, b2.0);
    let (c1, c5) = c(b1.0, b3.0);
    let (c2, c6) = c(b0.1, b2.1);
    let (c3, c7) = c(b1.1, b3.1);
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// Filters p2..q2 in place; `c` is p3 p2 p1 p0 q0 q1 q2 q3.
#[target_feature(enable = "neon")]
#[inline]
fn filter(c: &mut [uint8x16_t; 8], e: Edge) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *c;
    // 4 |p0 - q0| + |p1 - q1| <= 2 thresh + 1, as 2 |p0 - q0| + |p1 - q1| / 2 <= thresh.
    let d0 = vabdq_u8(p0, q0);
    let half = vshrq_n_u8::<1>(vabdq_u8(p1, q1));
    let mut mask = vcleq_u8(vqaddq_u8(vqaddq_u8(d0, d0), half), vdupq_n_u8(e.thresh));
    let near = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q1, q0));
    if !matches!(e.kind, Kind::Simple) {
        let far = vmaxq_u8(
            vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(p2, p1)),
            vmaxq_u8(vabdq_u8(q3, q2), vabdq_u8(q2, q1)),
        );
        mask = vandq_u8(mask, vcleq_u8(vmaxq_u8(near, far), vdupq_n_u8(e.ithresh)));
    }
    // Signed from here, so that saturation is the clip.
    let flip = |v: uint8x16_t| vreinterpretq_s8_u8(veorq_u8(v, vdupq_n_u8(0x80)));
    let [p2, p1, p0, q0, q1, q2] = [p2, p1, p0, q0, q1, q2].map(flip);
    let and = |v: int8x16_t, m: uint8x16_t| vandq_s8(v, vreinterpretq_s8_u8(m));
    let outer = vqsubq_s8(p1, q1);
    let step = vqsubq_s8(q0, p0);
    let base = |start: int8x16_t| vqaddq_s8(vqaddq_s8(vqaddq_s8(start, step), step), step);
    // filter2's two steps from `a`, added to p0 and taken from q0.
    let two = |a: int8x16_t| {
        (
            vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(4))),
            vshrq_n_s8::<3>(vqaddq_s8(a, vdupq_n_s8(3))),
        )
    };
    // All ones where there is no high edge variance.
    let smooth = vcleq_u8(near, vdupq_n_u8(e.hev));
    let not_smooth = vmvnq_u8(smooth);
    let out = match e.kind {
        Kind::Simple => {
            let (a1, a2) = two(and(base(outer), mask));
            [p2, p1, vqaddq_s8(p0, a2), vqsubq_s8(q0, a1), q1, q2]
        }
        Kind::Inner => {
            // p1 - q1 counts only with high variance, and then p1 and q1 stay.
            let (a1, a2) = two(and(base(and(outer, not_smooth)), mask));
            // (a1 + 1) >> 1.
            let a3 = and(vrshrq_n_s8::<1>(a1), smooth);
            [
                p2,
                vqaddq_s8(p1, a3),
                vqaddq_s8(p0, a2),
                vqsubq_s8(q0, a1),
                vqsubq_s8(q1, a3),
                q2,
            ]
        }
        Kind::Mb => {
            let a = and(base(outer), mask);
            let (a1, a2) = two(and(a, not_smooth));
            let (p0, q0) = (vqaddq_s8(p0, a2), vqsubq_s8(q0, a1));
            let a = and(a, smooth);
            // (k a + 63) >> 7.
            let tap = |k: i16| {
                let f = |v: int8x8_t| {
                    let v = vaddq_s16(vmulq_n_s16(vmovl_s8(v), k), vdupq_n_s16(63));
                    vqmovn_s16(vshrq_n_s16::<7>(v))
                };
                vcombine_s8(f(vget_low_s8(a)), f(vget_high_s8(a)))
            };
            let (w1, w2, w3) = (tap(27), tap(18), tap(9));
            [
                vqaddq_s8(p2, w3),
                vqaddq_s8(p1, w2),
                vqaddq_s8(p0, w1),
                vqsubq_s8(q0, w1),
                vqsubq_s8(q1, w2),
                vqsubq_s8(q2, w3),
            ]
        }
    };
    for (c, v) in c[1..7].iter_mut().zip(out) {
        *c = veorq_u8(vreinterpretq_u8_s8(v), vdupq_n_u8(0x80));
    }
}

#[target_feature(enable = "neon")]
fn edge_kernel(
    a: &mut [u8],
    b: Option<&mut [u8]>,
    p: usize,
    stride: usize,
    vertical: bool,
    e: Edge,
) {
    let zero = vdupq_n_u8(0);
    if vertical {
        let at = p - 4;
        // Row i in the low half of r[i], row 8 + i in the high half.
        let mut r = [zero; 8];
        for (i, r) in r.iter_mut().enumerate() {
            let hi = match &b {
                None => row8(a, at + (8 + i) * stride),
                Some(b) => row8(b, at + i * stride),
            };
            *r = vcombine_u8(row8(a, at + i * stride), hi);
        }
        let mut c = transpose(r);
        filter(&mut c, e);
        let out = transpose(c);
        match b {
            None => {
                for (i, v) in out.into_iter().enumerate() {
                    put8(a, at + i * stride, vget_low_u8(v));
                    put8(a, at + (8 + i) * stride, vget_high_u8(v));
                }
            }
            Some(b) => {
                for (i, v) in out.into_iter().enumerate() {
                    put8(a, at + i * stride, vget_low_u8(v));
                    put8(b, at + i * stride, vget_high_u8(v));
                }
            }
        }
        return;
    }
    let at = p - 4 * stride;
    match b {
        None => {
            let mut c: [uint8x16_t; 8] = std::array::from_fn(|i| {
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
            let mut c: [uint8x16_t; 8] = std::array::from_fn(|i| {
                vcombine_u8(row8(a, at + i * stride), row8(b, at + i * stride))
            });
            filter(&mut c, e);
            for (i, v) in c.iter().enumerate().take(7).skip(1) {
                put8(a, at + i * stride, vget_low_u8(*v));
                put8(b, at + i * stride, vget_high_u8(*v));
            }
        }
    }
}

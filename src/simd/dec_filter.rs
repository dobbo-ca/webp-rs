//! Decoder kernel: the loop filter of one 16-pixel edge (`vp8dec::filter`): tier dispatch and
//! cross-tier tests. The scalar reference is `vp8dec::filter::edge`.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// The simple filter.
    Simple,
    /// An edge inside a macroblock, normal filter.
    Inner,
    /// A macroblock edge, normal filter.
    Mb,
}

/// The edge's kind and strengths. `ithresh` and `hev` are unused by `Simple`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edge {
    pub(crate) kind: Kind,
    pub(crate) thresh: u8,
    pub(crate) ithresh: u8,
    pub(crate) hev: u8,
}

/// Filters the 16 positions of an edge: of one plane, or the first 8 of `a` and then 8 of `b`
/// (U and V). `p` is the offset of the first q0. A `vertical` edge is crossed by pixel steps of 1
/// and walked in steps of `stride`; else the other way round.
pub(crate) type EdgeFn = fn(&mut [u8], Option<&mut [u8]>, usize, usize, bool, Edge);

#[cfg(target_arch = "x86_64")]
use super::avx2::dec_filter::detect;
#[cfg(target_arch = "aarch64")]
use super::neon::dec_filter::detect;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> Option<EdgeFn> {
    None
}

pub(crate) fn selected() -> EdgeFn {
    static K: OnceLock<EdgeFn> = OnceLock::new();
    *K.get_or_init(|| {
        detect()
            .filter(|_| !super::scalar_forced())
            .unwrap_or(crate::vp8dec::filter::edge)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8dec::filter;

    #[test]
    fn edge_matches_scalar() {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(detect().is_some());
        let Some(k) = detect() else { return };
        let mut st = 0x9e37_79b9u32;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            st
        };
        const STRIDE: usize = 24;
        for i in 0..200_000u32 {
            // Smooth planes pass the thresholds; steps and extremes reach every clip.
            let mut plane = || {
                let base = rnd() as u8;
                let spread = 1 << (rnd() % 9);
                let edge = (rnd() % 256) as u8;
                (0..STRIDE * 24)
                    .map(|j| {
                        let step = if i % 2 == 0 && (j % STRIDE >= 8) ^ (j / STRIDE >= 8) {
                            edge >> (i % 5)
                        } else {
                            0
                        };
                        match i % 7 {
                            0 => [0, 255][(rnd() >> 31) as usize],
                            _ => base.wrapping_add(step).wrapping_add((rnd() % spread) as u8),
                        }
                    })
                    .collect::<Vec<u8>>()
            };
            let (a, b) = (plane(), plane());
            let e = Edge {
                kind: [Kind::Simple, Kind::Inner, Kind::Mb][rnd() as usize % 3],
                thresh: (rnd() % 194) as u8,
                ithresh: (rnd() % 64) as u8,
                hev: (rnd() % 3) as u8,
            };
            let vertical = rnd() % 2 == 0;
            let two = !matches!(e.kind, Kind::Simple) && rnd() % 2 == 0;
            let p = 8 * STRIDE + 8;
            let (mut wa, mut wb, mut ga, mut gb) = (a.clone(), b.clone(), a, b);
            filter::edge(&mut wa, two.then_some(&mut wb[..]), p, STRIDE, vertical, e);
            k(&mut ga, two.then_some(&mut gb[..]), p, STRIDE, vertical, e);
            assert_eq!((ga, gb), (wa, wb), "{e:?} vertical {vertical} two {two}");
        }
    }
}

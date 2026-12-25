//! Decoder kernel: the fancy-upsampled pixel pairs of one output row (`vp8dec::yuv`): tier
//! dispatch and cross-tier tests. The scalar reference is `vp8dec::yuv::pairs`.

use std::sync::OnceLock;

/// Converts pixel pairs of a row from its second pixel on: with `m = y.len() / 2`, pair k is the
/// pixels `y[2k..2k + 2]`, written to `dst[2k * step..]`, from the chroma samples k and k + 1 of
/// the near and far rows of U and V (`m + 1` bytes each). `step` is 3 (RGB) or 4 (RGBA). Returns
/// the pairs done: all m, or 0 if the row is too short for the kernel.
pub(crate) type PairsFn = fn(&mut [u8], &[u8], [&[u8]; 2], [&[u8]; 2], usize) -> usize;

#[cfg(target_arch = "x86_64")]
use super::avx2::dec_yuv::detect;
#[cfg(target_arch = "aarch64")]
use super::neon::dec_yuv::detect;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> Option<PairsFn> {
    None
}

/// The kernel to use; `None` leaves the whole row to the scalar loop.
pub(crate) fn selected() -> Option<PairsFn> {
    static K: OnceLock<Option<PairsFn>> = OnceLock::new();
    *K.get_or_init(|| detect().filter(|_| !super::scalar_forced()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vp8dec::yuv;

    #[test]
    fn pairs_match_scalar() {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(detect().is_some());
        let Some(k) = detect() else { return };
        let mut st = 0x9e37_79b9u32;
        let mut byte = move |kind: usize| {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            // Random bytes, or only the extremes, which reach every clip.
            match kind {
                0 => (st >> 24) as u8,
                _ => [0, 255][(st >> 31) as usize],
            }
        };
        for kind in 0..2 {
            for len in (0..200).chain([767, 768, 1023]) {
                for step in [3, 4] {
                    for _ in 0..20 {
                        let m = len / 2;
                        let mut v = |n: usize| (0..n).map(|_| byte(kind)).collect::<Vec<u8>>();
                        let y = v(len);
                        let c = [v(m + 1), v(m + 1), v(m + 1), v(m + 1)];
                        let near = [&c[0][..], &c[1][..]];
                        let far = [&c[2][..], &c[3][..]];
                        let mut got = vec![7u8; step * len];
                        let done = k(&mut got, &y, near, far, step);
                        assert!(done == 0 || done == m, "len {len}");
                        let mut want = vec![7u8; step * len];
                        yuv::pairs(&mut want, &y, near, far, step, 0..done);
                        assert_eq!(got, want, "len {len} step {step}");
                    }
                }
            }
        }
    }
}

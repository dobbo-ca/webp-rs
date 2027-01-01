//! A call made on a worker of the caller's own rayon pool must not start the caller's other queued
//! jobs while it waits for its stages: they would nest on one stack until it overflows, and enter
//! any lock or `RefCell` borrow held across the call again.

#![cfg(feature = "rayon")]

mod common;

use common::read;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use webp::{Limits, Options, Source, ThreadPool};

static NO: AtomicBool = AtomicBool::new(false);

thread_local!(static DEPTH: Cell<usize> = const { Cell::new(0) });

/// The most calls of `f` live on one stack when 200 jobs of a one-thread pool each make one.
fn nesting(f: impl Fn() + Sync) -> usize {
    let deepest = AtomicUsize::new(0);
    let callers = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        // Room for every job on one stack, so that a failure is a count and not an abort.
        .stack_size(256 << 20)
        .build()
        .unwrap();
    callers.scope(|s| {
        for _ in 0..200 {
            s.spawn(|_| {
                let d = DEPTH.get() + 1;
                DEPTH.set(d);
                deepest.fetch_max(d, Relaxed);
                f();
                DEPTH.set(d - 1);
            });
        }
    });
    deepest.into_inner()
}

#[test]
fn a_call_on_a_rayon_worker_does_not_run_other_jobs() {
    let serial = Limits {
        max_threads: 1,
        ..Limits::default()
    };
    let own = Limits {
        max_threads: 2,
        pool: Some(ThreadPool::new(1).unwrap()),
        ..Limits::default()
    };
    let shared = Limits {
        max_threads: 2,
        ..Limits::default()
    };
    // Enough macroblocks for the wavefront, enough pixels for the ALPH join and, at 3 bytes a
    // pixel, enough output for two bands of RGB.
    let (w, h) = (256, 256);
    let pix: Vec<u8> = (0..4 * w * h).map(|i| (i * 31 / 7) as u8).collect();
    let opaque: Vec<u8> = (pix.iter().enumerate())
        .map(|(i, &v)| if i % 4 == 3 { 255 } else { v })
        .collect();
    let encode = |pix: &[u8], l: &Limits| {
        let src = Source::Nrgba { pix, stride: 4 * w };
        webp::encode(w, h, &src, &Options::default(), l, &NO).unwrap()
    };
    let (enc_opaque, enc_alpha) = (encode(&opaque, &serial), encode(&pix, &serial));
    let alpha = read("lossy_alpha_photoa_raw.webp");
    let image = webp::decode(&enc_opaque, &serial, &NO).unwrap();
    let image_alpha = webp::decode(&alpha, &serial, &NO).unwrap();
    let planar = webp::decode_planar(&enc_opaque, &serial, &NO).unwrap();
    let to_rgb = |l: &Limits| {
        let mut rgb = vec![0; 3 * w * h];
        planar.rgb(&mut rgb, 0, h, l, &NO).unwrap();
        rgb
    };
    let rgb = to_rgb(&serial);
    let mut bad = Vec::new();
    for (pool, l) in [("caller's", &own), ("shared", &shared)] {
        let depths = [
            (
                "encode",
                nesting(|| assert!(encode(&opaque, l) == enc_opaque)),
            ),
            (
                "encode, alpha",
                nesting(|| assert!(encode(&pix, l) == enc_alpha)),
            ),
            (
                "decode",
                nesting(|| assert!(webp::decode(&enc_opaque, l, &NO).unwrap() == image)),
            ),
            (
                "decode, alpha",
                nesting(|| assert!(webp::decode(&alpha, l, &NO).unwrap() == image_alpha)),
            ),
            (
                "decode_planar, alpha",
                nesting(|| drop(webp::decode_planar(&alpha, l, &NO).unwrap())),
            ),
            ("Planar::rgb", nesting(|| assert!(to_rgb(l) == rgb))),
        ];
        for (op, d) in depths {
            if d > 1 {
                bad.push(format!("{op}, {pool} pool: {d} calls on one stack"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

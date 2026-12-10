# filtfilt

A Rust implementation of zero-phase forward-backward IIR filtering.

Useful in signal processing, biosignal analysis, and time-series smoothing where phase distortion must be avoided.

It follows SciPy's `filtfilt` and `sosfiltfilt`: odd or even edge extension to suppress boundary transients, steady-state initial conditions, and the same default padding length. All arithmetic is done in `f64`, also when filtering `f32` signals.

## Features

- Zero-phase filtering via forward + backward pass, as second-order sections (`sosfiltfilt`) or `(b, a)` polynomials (`filtfilt`)
- Odd (anti-symmetric) and even (symmetric) edge extension
- `f32` and `f64` signals, always computed in `f64`
- Starts each pass from steady-state initial conditions (`zi`), so a constant offset causes no transient
- A reusable filter (`SosFiltFilt`) that writes into your buffer, filters in place, and filters several channels per SIMD vector (NEON, AVX2, SSE2)
- One-direction filtering with carried state for chunked signals (`SosFilt`, `sosfilt`, `lfilter_with_zi`)
- Optional `impiir` feature: takes filters designed with the [impiir](https://crates.io/crates/impiir) crate as they are

## Usage

Second-order sections are the form to use for anything above second order. A row of SciPy's `sos` array is `[b0, b1, b2, a0, a1, a2]`.

```rust
use filtfilt::{sosfiltfilt, FilterPadding, SosFilter};

// two sections, for example rows of scipy.signal.butter(..., output="sos")
let sos = [
    SosFilter::from([0.0046, 0.0092, 0.0046, 1.0, -1.3229, 0.5000]),
    SosFilter::from([1.0, -2.0, 1.0, 1.0, -1.6455, 0.7405]),
];
let signal: Vec<f64> = (0..256).map(|i| (i as f64 * 0.5).sin()).collect();

let y = sosfiltfilt(&sos, &signal, FilterPadding::Odd).unwrap();
assert_eq!(y.len(), signal.len());
```

Filtering many signals with the same filter: build it once.

```rust
use filtfilt::{FilterPadding, SosFilter, SosFiltFilt};

let sos = [SosFilter::from([0.0201, 0.0402, 0.0201, 1.0, -1.5610, 0.6414])];
let filter = SosFiltFilt::new(&sos, FilterPadding::Odd).unwrap();

// f32 samples, f64 coefficients and arithmetic
let channels: Vec<Vec<f32>> = (0..4)
    .map(|c| (0..512).map(|i| (i as f32 * 0.01 * (c + 1) as f32).sin()).collect())
    .collect();
let refs: Vec<&[f32]> = channels.iter().map(|c| c.as_slice()).collect();
let filtered = filter.filter_many_f32(&refs).unwrap();
assert_eq!(filtered.len(), 4);

// or one at a time, into a buffer you keep
let mut out = vec![0.0f32; 512];
let mut scratch = Vec::new();
filter.filter_f32_into(&channels[0], &mut out, &mut scratch).unwrap();
assert_eq!(out, filtered[0]);
```

With `(b, a)` coefficients:

```rust
use filtfilt::{filtfilt, FilterOptions, FilterPadding};
use std::borrow::Cow;

let signal: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();

let y = filtfilt(&signal, FilterOptions {
    b: Cow::Borrowed(&[0.2, 0.5, 0.2]),
    a: Cow::Borrowed(&[1.0, -0.3, 0.05]),
    pad_type: FilterPadding::Odd,
}).unwrap();
assert_eq!(y.len(), signal.len());
```

## Designing the filter

This crate applies filters; [impiir](https://crates.io/crates/impiir) designs them (Butterworth, Chebyshev, elliptic). With the `impiir` feature its results go straight in:

```toml
filtfilt = { version = "0.3", features = ["impiir"] }
impiir = "0.2"
```

```rust,ignore
use filtfilt::{FilterPadding, SosFiltFilt};
use impiir::ButterworthFilter;

// 0.7 to 4 Hz band-pass for a signal sampled at 30 Hz
let sections = ButterworthFilter::new(3).bandpass(0.7, 4.0).sample_rate(30.0).sos().unwrap();
let filter = SosFiltFilt::from_impiir(&sections, FilterPadding::Odd).unwrap();

let signal: Vec<f32> = (0..300).map(|i| 128.0 + (i as f32 * 0.3).sin()).collect();
let filtered = filter.filter_f32(&signal).unwrap();
```

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](https://github.com/awxkee/filtfilt/blob/master/LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](https://github.com/awxkee/filtfilt/blob/master/LICENSE-APACHE.md))

at your option.

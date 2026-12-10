/*
 * // Copyright (c) Radzivon Bartoshyk 3/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(test, allow(clippy::excessive_precision, clippy::useless_vec))]

mod filtfilt;
mod filtfilt_error;
#[cfg(feature = "impiir")]
mod impiir_bridge;
mod kernel;
mod mla;
mod pad;
mod plan;
mod sos;
mod traits;

use crate::filtfilt::{filtfilt_impl, lfilter_with_zi_impl, lfilter_zi_impl};
pub use crate::filtfilt_error::FiltfiltError;
pub use crate::pad::FilterPadding;
use crate::sos::{sosfilt_impl, sosfilt_zi_impl};
pub use filtfilt::{LFilterBuilder, LFilterState};
pub use plan::SosFiltFilt;
pub use sos::{SosFilt, SosFilter, SosFilterBuilder, SosFilterState};
pub use traits::Filtering;

/// Configuration for a zero-phase digital filter applied via [`filtfilt`] or [`filtfilt_f32`].
///
/// Holds the IIR filter coefficients and edge-padding strategy.
/// Coefficients can be owned (`Vec`) or borrowed (`&[f64]`) via [`Cow`](std::borrow::Cow).
///
/// # Fields
/// - `a` — denominator (feedback) coefficients. `a[0]` must not be zero; everything is
///   divided by it, so it does not have to be `1.0`. `a` and `b` may differ in length.
/// - `b` — numerator (feedforward) coefficients.
/// - `pad_type` — edge extension strategy used before filtering to reduce
///   boundary transients. See [`FilterPadding`].
#[derive(Debug, Clone)]
pub struct FilterOptions<'a, T>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    /// Denominator
    pub a: std::borrow::Cow<'a, [T]>,
    /// Numerator
    pub b: std::borrow::Cow<'a, [T]>,
    pub pad_type: FilterPadding,
}

/// Applies a zero-phase forward-backward IIR filter to `x`, matching
/// `scipy.signal.filtfilt(b, a, x)` with its default padding length.
///
/// The signal is extended by `3 * max(a.len(), b.len())` samples on each side, filtered
/// forwards and backwards starting from steady-state initial conditions, and the extension
/// is dropped again.
///
/// Prefer [`sosfiltfilt`] for anything above second order: `(b, a)` polynomials lose
/// accuracy quickly as the order grows, second-order sections do not.
///
/// # Errors
/// - [`EmptyNumerator`](FiltfiltError::EmptyNumerator),
///   [`EmptyDenominator`](FiltfiltError::EmptyDenominator),
///   [`DenominatorLeadingZero`](FiltfiltError::DenominatorLeadingZero),
///   [`NonFiniteCoefficients`](FiltfiltError::NonFiniteCoefficients) for unusable coefficients.
/// - [`UnstableAtDc`](FiltfiltError::UnstableAtDc) when `sum(a) == 0` (a pole at `z = 1`).
/// - [`EmptySignal`](FiltfiltError::EmptySignal), or
///   [`SignalTooShort`](FiltfiltError::SignalTooShort) unless `x` is longer than the padding.
pub fn filtfilt(
    x: &[f64],
    filtfilt_options: FilterOptions<'_, f64>,
) -> Result<Vec<f64>, FiltfiltError> {
    filtfilt_impl(
        filtfilt_options.b.as_ref(),
        filtfilt_options.a.as_ref(),
        x,
        filtfilt_options.pad_type,
    )
}

/// [`filtfilt`] for an `f32` signal with `f32` coefficients.
///
/// Signal and coefficients are widened to `f64`, all filtering is done in `f64`, and only
/// the result is rounded to `f32`.
pub fn filtfilt_f32(
    x: &[f32],
    filtfilt_options: FilterOptions<'_, f32>,
) -> Result<Vec<f32>, FiltfiltError> {
    filtfilt_impl(
        filtfilt_options.b.as_ref(),
        filtfilt_options.a.as_ref(),
        x,
        filtfilt_options.pad_type,
    )
}

/// Compute the initial conditions for [`lfilter_with_zi`] that correspond to
/// the steady state of the step response, matching `scipy.signal.lfilter_zi`.
///
/// The returned vector `zi` has length `max(b.len(), a.len()) - 1`.  When the
/// filter order is zero (both `b` and `a` have length 1) there are no delay
/// elements and an empty vector is returned.
///
/// # Steady-state meaning
///
/// `zi` satisfies `(I - A) * zi = B` where
///
/// ```text
/// A = companion(a).T          (the state-transition matrix)
/// B = b[1:] - a[1:] * b[0]   (the input vector, after normalising a[0] = 1)
/// ```
///
/// # Errors
/// As [`filtfilt`], without the ones about the signal.
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Result<Vec<f64>, FiltfiltError> {
    lfilter_zi_impl(b, a)
}

/// [`lfilter_zi`] for `f32` coefficients, computed in `f64`.
pub fn lfilter_zi_f32(b: &[f32], a: &[f32]) -> Result<Vec<f32>, FiltfiltError> {
    lfilter_zi_impl(b, a)
}

/// Apply an IIR filter to a signal in one direction, returning the filtered output and the
/// final filter state, matching `scipy.signal.lfilter(b, a, x, zi=zi)`.
///
/// Implements the Direct Form II transposed difference equation:
///
/// ```text
/// y[n] = b[0]*x[n] + z[0][n]
/// z[k][n+1] = b[k+1]*x[n] - a[k+1]*y[n] + z[k+1][n]   for k in 0..m-1
/// z[m-1][n+1] = b[m]*x[n] - a[m]*y[n]
/// ```
///
/// where `m = max(b.len(), a.len()) - 1` is the filter order.
///
/// Coefficients and the optional initial state come from the [`LFilterBuilder`]:
///
/// - `b` — numerator coefficients, length ≥ 1.
/// - `a` — denominator coefficients, length ≥ 1.  `a[0]` is the leading
///   term; all coefficients are normalised by `a[0]` internally so you do
///   not need to normalise beforehand.
/// - `zi` — initial filter state, length `m`; all zeros when not set.
///   For a start without transient take [`lfilter_zi`] scaled by `x[0]`.
///
/// `x` may be empty: the output is empty and the returned state is the initial one.
/// The returned state has length `m` and continues the filter on the next chunk.
///
/// ```
/// use filtfilt::{lfilter_with_zi, lfilter_zi, LFilterBuilder};
///
/// let (b, a) = ([0.2, 0.2], [1.0, -0.6]);
/// let x = [3.0, 3.0, 3.0, 3.0];
/// let zi: Vec<f64> = lfilter_zi(&b, &a)?.iter().map(|z| z * x[0]).collect();
/// let out = lfilter_with_zi(&x, LFilterBuilder::new(&b, &a).zi(&zi))?;
/// // started in steady state: a constant stays a constant
/// assert!(out.y.iter().all(|y| (y - 3.0).abs() < 1e-12));
/// # Ok::<(), filtfilt::FiltfiltError>(())
/// ```
///
/// # Errors
/// As [`lfilter_zi`], except that a pole at `z = 1` is not an error here, and
/// [`ZiLengthMismatch`](FiltfiltError::ZiLengthMismatch) when `zi` has the wrong length.
pub fn lfilter_with_zi(
    x: &[f64],
    options: LFilterBuilder<'_, f64>,
) -> Result<LFilterState<f64>, FiltfiltError> {
    lfilter_with_zi_impl(x, options)
}

/// [`lfilter_with_zi`] for `f32` signals and coefficients, computed in `f64`.
///
/// The state is returned in `f32`, so filtering in chunks rounds it once per chunk.
pub fn lfilter_with_zi_f32(
    x: &[f32],
    options: LFilterBuilder<'_, f32>,
) -> Result<LFilterState<f32>, FiltfiltError> {
    lfilter_with_zi_impl(x, options)
}

/// Steady-state initial conditions of a cascade of second-order sections for a unit step,
/// matching `scipy.signal.sosfilt_zi`. Returns one `[z0, z1]` per section.
///
/// For a single section normalized to `a[0] == 1`:
///
/// ```text
/// zi[0] = (b[1] + b[2] - (a[1] + a[2])*b[0]) / (1 + a[1] + a[2])
/// zi[1] = a[2]*zi[0] - (b[2] - a[2]*b[0])
/// ```
///
/// and every section's state is scaled by the DC gain of the sections in front of it.
///
/// # Errors
/// [`EmptySections`](FiltfiltError::EmptySections),
/// [`DenominatorLeadingZero`](FiltfiltError::DenominatorLeadingZero),
/// [`NonFiniteCoefficients`](FiltfiltError::NonFiniteCoefficients), or
/// [`UnstableAtDc`](FiltfiltError::UnstableAtDc) when a section has a pole at `z = 1`.
pub fn sosfilt_zi(sos: &[SosFilter<f64>]) -> Result<Vec<[f64; 2]>, FiltfiltError> {
    sosfilt_zi_impl(sos)
}

/// [`sosfilt_zi`] for `f32` coefficients, computed in `f64`.
pub fn sosfilt_zi_f32(sos: &[SosFilter<f32>]) -> Result<Vec<[f32; 2]>, FiltfiltError> {
    sosfilt_zi_impl(sos)
}

/// Apply a cascade of second-order sections to a signal in one direction, matching
/// `scipy.signal.sosfilt`.
///
/// Each section is a Direct Form II transposed biquad:
///
/// ```text
/// y[n]     = b0*x[n] + z[0][n]
/// z[0][n+1] = b1*x[n] - a1*y[n] + z[1][n]
/// z[1][n+1] = b2*x[n] - a2*y[n]
/// ```
///
/// Sections are applied in order; the output of section `k` is the input
/// to section `k+1`.
///
/// The sections and the optional initial state come from the [`SosFilterBuilder`]: `zi` is
/// one `[z0, z1]` per section and all zeros when not set; use [`sosfilt_zi`] scaled by `x[0]`
/// to start from steady state. `x` may be empty.
///
/// The returned `zf` continues the filter on the next chunk:
///
/// ```
/// use filtfilt::{sosfilt, SosFilter, SosFilterBuilder};
///
/// let sos = [SosFilter::new([0.2, 0.3, 0.1], [1.0, -0.5, 0.1])];
/// let x: Vec<f64> = (0..32).map(|i| (i as f64 * 0.3).sin()).collect();
///
/// let whole = sosfilt(&x, SosFilterBuilder::new(&sos))?;
/// let first = sosfilt(&x[..10], SosFilterBuilder::new(&sos))?;
/// let second = sosfilt(&x[10..], SosFilterBuilder::new(&sos).zi(&first.zf))?;
/// assert_eq!(whole.y[10..], second.y[..]);
/// # Ok::<(), filtfilt::FiltfiltError>(())
/// ```
///
/// # Errors
/// As [`sosfilt_zi`], except that a pole at `z = 1` is not an error here, and
/// [`ZiLengthMismatch`](FiltfiltError::ZiLengthMismatch) when `zi` has the wrong length.
pub fn sosfilt(
    x: &[f64],
    options: SosFilterBuilder<'_, f64>,
) -> Result<SosFilterState<f64>, FiltfiltError> {
    sosfilt_impl(x, options)
}

/// [`sosfilt`] for `f32` signals and coefficients, computed in `f64`.
///
/// The state is returned in `f32`, so filtering in chunks rounds it once per chunk and the
/// result can differ from a single call in the last digit. [`SosFilt`] keeps the state in
/// `f64` and has no such difference.
pub fn sosfilt_f32(
    x: &[f32],
    options: SosFilterBuilder<'_, f32>,
) -> Result<SosFilterState<f32>, FiltfiltError> {
    sosfilt_impl(x, options)
}

/// Apply a digital filter forward and backward over a signal using
/// second-order sections (SOS), matching `scipy.signal.sosfiltfilt` with its default
/// padding length.
///
/// The signal is extended on both sides by `3 * ntaps` samples, where
/// `ntaps = 2 * sos.len() + 1 - min(#(b2 == 0), #(a2 == 0))`, the whole cascade is run
/// forwards and then backwards from steady-state initial conditions, and the extension is
/// dropped again. The result has zero phase shift and the squared magnitude response.
///
/// To filter many signals with the same sections, build a [`SosFiltFilt`] once: it also
/// offers output into your own buffer, in-place filtering and several channels at a time.
///
/// # Errors
/// - [`EmptySections`](FiltfiltError::EmptySections),
///   [`DenominatorLeadingZero`](FiltfiltError::DenominatorLeadingZero),
///   [`NonFiniteCoefficients`](FiltfiltError::NonFiniteCoefficients),
///   [`UnstableAtDc`](FiltfiltError::UnstableAtDc) for unusable sections.
/// - [`EmptySignal`](FiltfiltError::EmptySignal), or
///   [`SignalTooShort`](FiltfiltError::SignalTooShort) unless `x` is longer than the padding.
pub fn sosfiltfilt(
    sos: &[SosFilter<f64>],
    x: &[f64],
    padding: FilterPadding,
) -> Result<Vec<f64>, FiltfiltError> {
    f64::sosfiltfilt(sos, x, padding)
}

/// [`sosfiltfilt`] for an `f32` signal with `f32` sections.
///
/// Signal and coefficients are widened to `f64`, all filtering is done in `f64`, and only
/// the result is rounded to `f32`. Coefficients that were designed in `f64` are better passed
/// as they are, through [`SosFiltFilt::filter_f32`]: rounding them to `f32` moves the poles.
pub fn sosfiltfilt_f32(
    sos: &[SosFilter<f32>],
    x: &[f32],
    padding: FilterPadding,
) -> Result<Vec<f32>, FiltfiltError> {
    f32::sosfiltfilt(sos, x, padding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    fn options<'a, T: Clone>(b: &'a [T], a: &'a [T]) -> FilterOptions<'a, T> {
        FilterOptions {
            b: Cow::Borrowed(b),
            a: Cow::Borrowed(a),
            pad_type: FilterPadding::Odd,
        }
    }

    // butter(2, 0.1)
    const B2: [f64; 3] = [
        0.020083365564211232,
        0.040166731128422464,
        0.020083365564211232,
    ];
    const A2: [f64; 3] = [1.0, -1.5610180758007182, 0.6413515380575631];

    /// A small ripple on a large offset, as raw sensor data often is.
    fn offset_signal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 128.0 + 0.05 * (i as f64 * 0.02).sin())
            .collect()
    }

    #[test]
    fn filtfilt_rejects_signals_not_longer_than_the_padding() {
        // SciPy: "The length of the input vector x must be greater than padlen", 9 here.
        let x = offset_signal(10);
        assert_eq!(
            filtfilt(&x[..9], options(&B2, &A2)),
            Err(FiltfiltError::SignalTooShort {
                signal_len: 9,
                required: 9
            })
        );
        assert_eq!(filtfilt(&x, options(&B2, &A2)).unwrap().len(), 10);
        // order 4: padding 15
        let b = [0.1, 0.2, 0.3, 0.2, 0.1];
        let a = [1.0, -0.2, 0.1, 0.0, 0.05];
        let x = offset_signal(16);
        assert!(matches!(
            filtfilt(&x[..15], options(&b, &a)),
            Err(FiltfiltError::SignalTooShort { .. })
        ));
        assert_eq!(filtfilt(&x, options(&b, &a)).unwrap().len(), 16);
        assert_eq!(
            filtfilt(&[], options(&B2, &A2)),
            Err(FiltfiltError::EmptySignal)
        );
    }

    #[test]
    fn filtfilt_agrees_with_sosfiltfilt_for_one_section() {
        // Same filter, same padding length (9), two entry points.
        let x = offset_signal(300);
        let by_ba = filtfilt(&x, options(&B2, &A2)).unwrap();
        let by_sos = sosfiltfilt(&[SosFilter::new(B2, A2)], &x, FilterPadding::Odd).unwrap();
        assert_eq!(by_ba, by_sos);
    }

    #[test]
    fn higher_order_ba_path_agrees_with_cascaded_sections() {
        // (b, a) = the product of two sections. Both entry points pad 15 samples here and start
        // from the same steady state, so they agree over the whole signal.
        let s1 = SosFilter::new([0.2, 0.3, 0.1], [1.0, -0.5, 0.1]);
        let s2 = SosFilter::new([0.5, 0.1, 0.2], [1.0, 0.3, 0.2]);
        let conv = |p: [f64; 3], q: [f64; 3]| {
            let mut r = [0.0; 5];
            for i in 0..3 {
                for j in 0..3 {
                    r[i + j] += p[i] * q[j];
                }
            }
            r
        };
        let (b, a) = (conv(s1.b, s2.b), conv(s1.a, s2.a));
        let x = offset_signal(400);
        let by_ba = filtfilt(&x, options(&b, &a)).unwrap();
        let by_sos = sosfiltfilt(&[s1, s2], &x, FilterPadding::Odd).unwrap();
        for (p, q) in by_ba.iter().zip(by_sos.iter()) {
            assert!((p - q).abs() < 1e-9, "{p} vs {q}");
        }
    }

    #[test]
    fn f32_entry_points_compute_in_f64() {
        let x64 = offset_signal(600);
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let widened: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let b32 = B2.map(|v| v as f32);
        let a32 = A2.map(|v| v as f32);
        let bw = b32.map(|v| v as f64);
        let aw = a32.map(|v| v as f64);

        // The f32 call must be the f64 call on the widened inputs, rounded once at the end.
        let want = filtfilt(&widened, options(&bw, &aw)).unwrap();
        let got = filtfilt_f32(&x32, options(&b32, &a32)).unwrap();
        assert_eq!(got, want.iter().map(|&v| v as f32).collect::<Vec<_>>());

        let sos32 = [SosFilter::new(b32, a32)];
        let sosw = [SosFilter::new(bw, aw)];
        let want = sosfiltfilt(&sosw, &widened, FilterPadding::Even).unwrap();
        let got = sosfiltfilt_f32(&sos32, &x32, FilterPadding::Even).unwrap();
        assert_eq!(got, want.iter().map(|&v| v as f32).collect::<Vec<_>>());

        let want = sosfilt(&widened, SosFilterBuilder::new(&sosw)).unwrap();
        let got = sosfilt_f32(&x32, SosFilterBuilder::new(&sos32)).unwrap();
        assert_eq!(got.y, want.y.iter().map(|&v| v as f32).collect::<Vec<_>>());

        let want = lfilter_with_zi(&widened, LFilterBuilder::new(&bw, &aw)).unwrap();
        let got = lfilter_with_zi_f32(&x32, LFilterBuilder::new(&b32, &a32)).unwrap();
        assert_eq!(got.y, want.y.iter().map(|&v| v as f32).collect::<Vec<_>>());
        assert_eq!(got.zi.len(), 2);

        let zi = sosfilt_zi_f32(&sos32).unwrap();
        let ziw = sosfilt_zi(&sosw).unwrap();
        assert_eq!(zi[0], ziw[0].map(|v| v as f32));
        let zi = lfilter_zi_f32(&b32, &a32).unwrap();
        let ziw = lfilter_zi(&bw, &aw).unwrap();
        assert_eq!(zi, ziw.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn f32_keeps_a_small_ripple_on_a_large_offset() {
        // 0.05 of ripple on an offset of 128 is 6,500 f32 steps: little room for rounding.
        // The ripple is deep in the pass band (gain 1 - 2e-5), so the output must be the input.
        let n = 1800;
        let ideal: Vec<f64> = (0..n)
            .map(|i| 128.0 + 0.05 * (i as f64 * 0.02).sin())
            .collect();
        let x32: Vec<f32> = ideal.iter().map(|&v| v as f32).collect();
        let filter = SosFiltFilt::new(&[SosFilter::new(B2, A2)], FilterPadding::Odd).unwrap();
        let got = filter.filter_f32(&x32).unwrap();
        // Away from the ends: within two f32 steps (1.5e-5 each) of the ideal ripple.
        let worst = got[100..n - 100]
            .iter()
            .zip(ideal[100..n - 100].iter())
            .map(|(g, w)| (*g as f64 - w).abs())
            .fold(0.0, f64::max);
        assert!(worst < 3.1e-5, "{worst:e}");

        // And it is exactly the f64 result rounded once.
        let widened: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let want = filter.filter(&widened).unwrap();
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(*g, *w as f32);
        }

        // f32 coefficients cost more than f32 samples: their rounding shifts the DC gain by
        // about 1e-6, which is 1.3e-4 on this offset. That is why `SosFiltFilt` takes f64.
        let sos32 = [SosFilter::new(B2.map(|v| v as f32), A2.map(|v| v as f32))];
        let rounded = sosfiltfilt_f32(&sos32, &x32, FilterPadding::Odd).unwrap();
        let worst_rounded = rounded[100..n - 100]
            .iter()
            .zip(ideal[100..n - 100].iter())
            .map(|(g, w)| (*g as f64 - w).abs())
            .fold(0.0, f64::max);
        assert!(
            worst_rounded < 1e-3 && worst_rounded > worst,
            "{worst_rounded:e}"
        );
    }

    #[test]
    fn order_zero_filter_has_no_state() {
        let out = lfilter_with_zi(&[1.0, 2.0, 3.0], LFilterBuilder::new(&[4.0], &[2.0])).unwrap();
        assert_eq!(out.y, vec![2.0, 4.0, 6.0]);
        assert!(out.zi.is_empty());
        assert_eq!(lfilter_zi(&[4.0], &[2.0]).unwrap(), Vec::<f64>::new());
        assert_eq!(
            lfilter_with_zi(&[1.0], LFilterBuilder::new(&[4.0], &[2.0]).zi(&[0.0])),
            Err(FiltfiltError::ZiLengthMismatch {
                expected: 0,
                got: 1
            })
        );
        // a pure gain, forwards and backwards: gain squared
        let x: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let y = filtfilt(&x, options(&[4.0], &[2.0])).unwrap();
        assert_eq!(y, x.iter().map(|v| v * 4.0).collect::<Vec<_>>());
    }

    #[test]
    fn empty_chunks_are_allowed_in_one_direction_filters() {
        let sos = [SosFilter::new(B2, A2)];
        let zi = [[0.25, -0.5]];
        let out = sosfilt(&[], SosFilterBuilder::new(&sos).zi(&zi)).unwrap();
        assert!(out.y.is_empty());
        assert_eq!(out.zf, zi.to_vec());
        let out = lfilter_with_zi(&[], LFilterBuilder::new(&B2, &A2).zi(&[0.25, -0.5])).unwrap();
        assert!(out.y.is_empty());
        assert_eq!(out.zi, vec![0.25, -0.5]);
    }

    #[test]
    fn chunked_filtering_continues_exactly() {
        let x = offset_signal(100);
        let whole = lfilter_with_zi(&x, LFilterBuilder::new(&B2, &A2)).unwrap();
        let first = lfilter_with_zi(&x[..37], LFilterBuilder::new(&B2, &A2)).unwrap();
        let second =
            lfilter_with_zi(&x[37..], LFilterBuilder::new(&B2, &A2).zi(&first.zi)).unwrap();
        assert_eq!(whole.y[..37], first.y[..]);
        assert_eq!(whole.y[37..], second.y[..]);
        assert_eq!(whole.zi, second.zi);
    }

    #[test]
    fn coefficients_that_overflow_when_normalized_are_rejected() {
        // 1 / 5e-324 is infinite: an error, not NaN.
        let a = [5e-324, 0.5];
        assert_eq!(
            lfilter_zi(&[1.0, 1.0], &a),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        assert_eq!(
            lfilter_with_zi(&[1.0], LFilterBuilder::new(&[1.0, 1.0], &a)),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        assert_eq!(
            filtfilt(&offset_signal(50), options(&[1.0, 1.0], &a)),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        // a tiny but usable a0 still works
        let zi = lfilter_zi(&[1e-300, 1e-300], &[1e-300, 0.5e-300]).unwrap();
        assert!((zi[0] - (1.0 - 0.5 * (2.0 / 1.5))).abs() < 1e-15);
    }

    #[test]
    fn pole_at_dc_is_reported_by_every_zero_phase_entry_point() {
        let x = offset_signal(64);
        // 1 + a1 + a2 == 0
        let a = [1.0, -1.5, 0.5];
        assert_eq!(lfilter_zi(&B2, &a), Err(FiltfiltError::UnstableAtDc));
        assert_eq!(
            filtfilt(&x, options(&B2, &a)),
            Err(FiltfiltError::UnstableAtDc)
        );
        let sos = [SosFilter::new(B2, a)];
        assert_eq!(sosfilt_zi(&sos), Err(FiltfiltError::UnstableAtDc));
        assert_eq!(
            sosfiltfilt(&sos, &x, FilterPadding::Odd),
            Err(FiltfiltError::UnstableAtDc)
        );
        // order 4 goes through the general path
        let a4 = [1.0, -1.0, 0.5, -1.0, 0.5];
        assert_eq!(
            filtfilt(&x, options(&[0.1, 0.1, 0.1, 0.1, 0.1], &a4)),
            Err(FiltfiltError::UnstableAtDc)
        );
    }

    #[test]
    fn coefficients_whose_sums_overflow_are_rejected() {
        let x = offset_signal(64);
        let huge_a = [1.0, 1e308, 1e308];
        assert_eq!(
            lfilter_zi(&[1.0, 1.0, 1.0], &huge_a),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        assert_eq!(
            filtfilt(&x, options(&[1.0, 1.0, 1.0], &huge_a)),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        assert_eq!(
            filtfilt(&x, options(&[1e308; 3], &A2)),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        // order 4 takes the general path
        assert_eq!(
            filtfilt(&x, options(&[1e308; 5], &[1.0, 0.0, 0.0, 0.0, 0.5])),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        let sos = [SosFilter::new([1e308; 3], A2)];
        assert_eq!(
            sosfiltfilt(&sos, &x, FilterPadding::Odd),
            Err(FiltfiltError::NonFiniteCoefficients)
        );
        assert_eq!(sosfilt_zi(&sos), Err(FiltfiltError::NonFiniteCoefficients));
    }

    #[test]
    fn a_pole_next_to_dc_is_judged_the_same_everywhere() {
        // 1 + (a1 + a2) is 2^-53 here, while (1 + a1) + a2 rounds to 0: every entry point
        // must use the same sum, or one accepts what the next divides by.
        let sos = [
            SosFilter::new([1.0, 0.0, 0.0], [1.0, 2f64.powi(-53), -1.0]),
            SosFilter::new([0.5, 0.5, 0.0], [1.0, -0.5, 0.0]),
        ];
        let zi = sosfilt_zi(&sos).unwrap();
        assert!(zi.iter().flatten().all(|v| v.is_finite()));
        let y = sosfiltfilt(&sos, &offset_signal(64), FilterPadding::Odd).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
    }

    // Generated with SciPy 1.16.2:
    //   i = np.arange(40); x = 2.0 + np.sin(0.3*i) + 0.25*np.cos(1.9*i) + 0.01*i
    //   b4, a4 = signal.butter(4, 0.3)
    //   bu, au = [0.1, 0.25, 0.3, 0.25, 0.1], [2.0, -0.6]
    //   signal.filtfilt(b, a, x, padtype='odd' | 'even')
    const GOLDEN_B4: [f64; 5] = [
        0.018563010626897174,
        0.0742520425075887,
        0.11137806376138304,
        0.0742520425075887,
        0.018563010626897174,
    ];
    const GOLDEN_A4: [f64; 5] = [
        1.0,
        -1.570398851228172,
        1.27561332498328,
        -0.4844033683350857,
        0.07619706461033242,
    ];
    const GOLDEN_BUTTER4_ODD: [f64; 40] = [
        2.2501663619815644,
        2.3949673301569416,
        2.568247793452371,
        2.763651756628011,
        2.939050051687881,
        3.0442834643126164,
        3.0481966244526535,
        2.9475374835437043,
        2.76052869639518,
        2.514395687163171,
        2.235808868944328,
        1.9489531773387043,
        1.677349401960588,
        1.4439729993396215,
        1.2699875957201847,
        1.1729361626442256,
        1.1635873352436004,
        1.2437542063128402,
        1.4069477425601735,
        1.6393934948009758,
        1.920789108936352,
        2.226728394535581,
        2.531314711167455,
        2.808455345951801,
        3.0339848062581445,
        3.1885388607897793,
        3.2589141711640806,
        3.2392044165029827,
        3.1326011163234604,
        2.9510319736560775,
        2.712482267101648,
        2.438558106624399,
        2.1521306854662305,
        1.875696532747778,
        1.633220873308286,
        1.4527511594041802,
        1.3630946600295561,
        1.3829698870107983,
        1.5067097871059172,
        1.6951017615539599,
    ];
    const GOLDEN_BUTTER4_EVEN: [f64; 40] = [
        2.2079010483934973,
        2.291878444841334,
        2.5064898950711703,
        2.763521087528789,
        2.9709072051863057,
        3.072417627756093,
        3.056384434781138,
        2.9399510352995137,
        2.7493731668106873,
        2.5083760989642294,
        2.2362822299950986,
        1.952542766355706,
        1.680314486925072,
        1.4447472892433293,
        1.269143431907621,
        1.1718018579791376,
        1.1630228129412203,
        1.2438001904829274,
        1.4071931410256306,
        1.6395161982372275,
        1.9208223411306375,
        2.226921970796171,
        2.5317604124042643,
        2.808812938432096,
        3.0336231634426514,
        3.1871504029143973,
        3.2572170181271307,
        3.2389806499711695,
        3.135477861696905,
        2.9563726993654553,
        2.7161206605369967,
        2.4346372934508684,
        2.1386334048416598,
        1.8603742491142798,
        1.6331578530062971,
        1.4821174898488274,
        1.4121954164541854,
        1.4033030972962357,
        1.4200504811658476,
        1.4303435738851646,
    ];
    const GOLDEN_UNEQUAL_ODD: [f64; 40] = [
        1.1479591872919592,
        1.2257815292252974,
        1.3063271337210285,
        1.3840526918857414,
        1.4449973592922012,
        1.4757923517951361,
        1.4700269096723468,
        1.4273506105578253,
        1.3516383249965984,
        1.2500753729089549,
        1.1321218944769396,
        1.0087027755018594,
        0.8913664273954501,
        0.791060205319065,
        0.7171213480755487,
        0.6766496723087848,
        0.6737689288488965,
        0.7091186312354465,
        0.7799915932880058,
        0.8805896460584671,
        1.002337909742463,
        1.1347685485420975,
        1.266583332898717,
        1.386462649991344,
        1.4840786116995077,
        1.5512165730915302,
        1.5823783189900344,
        1.5751586901629238,
        1.5306650762967302,
        1.4534006963491173,
        1.3506692272415834,
        1.2320651372681386,
        1.1087177443596627,
        0.9920899132773373,
        0.8929901718591987,
        0.8208017955979536,
        0.7825185566541482,
        0.7812091274232165,
        0.8130578327895573,
        0.864958624090953,
    ];
    const GOLDEN_UNEQUAL_EVEN: [f64; 40] = [
        1.2350085555783155,
        1.2576333184881523,
        1.315896665323022,
        1.3867970404410668,
        1.445820663858799,
        1.4760393431651153,
        1.4701010070833405,
        1.4273728397811234,
        1.351644993763588,
        1.2500773735390516,
        1.1321224946659683,
        1.008702955558567,
        0.891366481412459,
        0.7910602215241557,
        0.7171213529370363,
        0.6766496737670992,
        0.6737689292859508,
        0.7091186313650961,
        0.7799915933220118,
        0.8805896460523728,
        1.0023379096863143,
        1.1347685483441854,
        1.2665833322357853,
        1.3864626477806052,
        1.4840786043300889,
        1.5512165485267133,
        1.5823782371072845,
        1.5751584172204167,
        1.5306641664883724,
        1.4533976636545907,
        1.3506591182598282,
        1.2320314406622872,
        1.1086054223401582,
        0.991715506545656,
        0.8917421494202608,
        0.816641720801494,
        0.7686516406659494,
        0.7430568518209651,
        0.7324218416931576,
        0.7299409898799122,
    ];

    fn assert_matches_scipy(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!((g - w).abs() <= 1e-11 * w.abs().max(1.0), "{i}: {g} vs {w}");
        }
    }

    fn golden_signal() -> Vec<f64> {
        (0..40)
            .map(|i| {
                let t = i as f64;
                2.0 + (0.3 * t).sin() + 0.25 * (1.9 * t).cos() + 0.01 * t
            })
            .collect()
    }

    #[test]
    fn fourth_order_ba_matches_scipy_for_both_paddings() {
        let x = golden_signal();
        for (pad_type, want) in [
            (FilterPadding::Odd, &GOLDEN_BUTTER4_ODD),
            (FilterPadding::Even, &GOLDEN_BUTTER4_EVEN),
        ] {
            let got = filtfilt(
                &x,
                FilterOptions {
                    b: Cow::Borrowed(&GOLDEN_B4),
                    a: Cow::Borrowed(&GOLDEN_A4),
                    pad_type,
                },
            )
            .unwrap();
            assert_matches_scipy(&got, want);
        }
    }

    #[test]
    fn unequal_coefficient_lengths_and_a0_match_scipy() {
        let x = golden_signal();
        let (b, a) = ([0.1, 0.25, 0.3, 0.25, 0.1], [2.0, -0.6]);
        for (pad_type, want) in [
            (FilterPadding::Odd, &GOLDEN_UNEQUAL_ODD),
            (FilterPadding::Even, &GOLDEN_UNEQUAL_EVEN),
        ] {
            let got = filtfilt(
                &x,
                FilterOptions {
                    b: Cow::Borrowed(&b),
                    a: Cow::Borrowed(&a),
                    pad_type,
                },
            )
            .unwrap();
            assert_matches_scipy(&got, want);
        }
    }

    #[test]
    fn errors_are_displayable_and_comparable() {
        let e = sosfiltfilt(&[], &[1.0], FilterPadding::Odd).unwrap_err();
        assert_eq!(e, FiltfiltError::EmptySections);
        assert!(!e.to_string().is_empty());
        let boxed: Box<dyn std::error::Error> = Box::new(e.clone());
        assert_eq!(boxed.to_string(), e.to_string());
    }
}

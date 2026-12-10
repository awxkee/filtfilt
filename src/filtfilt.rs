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
use crate::filtfilt_error::FiltfiltError;
use crate::mla::fmla;
use crate::pad::FilterPadding;
use crate::plan::SosFiltFilt;
use crate::traits::{FilterSample, Filtering};

/// Checks `b` and `a` and returns them divided by `a[0]`, both zero-padded to the same
/// length `max(b.len(), a.len())`.
fn normalize<T: FilterSample>(b: &[T], a: &[T]) -> Result<(Vec<f64>, Vec<f64>), FiltfiltError> {
    if b.is_empty() {
        return Err(FiltfiltError::EmptyNumerator);
    }
    if a.is_empty() {
        return Err(FiltfiltError::EmptyDenominator);
    }
    let a0 = a[0].to_f64();
    if a0 == 0.0 || !a0.is_finite() {
        return Err(FiltfiltError::DenominatorLeadingZero);
    }
    let n = b.len().max(a.len());
    let mut b_full = vec![0.0f64; n];
    let mut a_full = vec![0.0f64; n];
    // Dividing (not multiplying by 1 / a0) keeps `a[0]` exactly 1 and does not overflow
    // early for a tiny `a0`; what still overflows is reported below.
    for (dst, &v) in b_full.iter_mut().zip(b.iter()) {
        *dst = v.to_f64() / a0;
    }
    for (dst, &v) in a_full.iter_mut().zip(a.iter()) {
        *dst = v.to_f64() / a0;
    }
    let finite = |v: &[f64]| v.iter().all(|v| v.is_finite());
    let finite_in = |v: &[T]| v.iter().all(|v| v.to_f64().is_finite());
    if !finite_in(b) || !finite_in(a) || !finite(&b_full) || !finite(&a_full) {
        return Err(FiltfiltError::NonFiniteCoefficients);
    }
    Ok((b_full, a_full))
}

/// `lfilter_zi` for coefficients already normalized and padded by [`normalize`].
fn zi_normalized(b: &[f64], a: &[f64]) -> Result<Vec<f64>, FiltfiltError> {
    let m = b.len() - 1;
    if m == 0 {
        return Ok(vec![]);
    }

    // B = b[1:] - a[1:] * b[0]
    // zi[0] = B.sum() / (1 + a[1] + a[2] + ... + a[m])
    // zi[k] = asum * zi[0] - csum   for k in 1..m
    //
    // This is the explicit solution to (I - companion(a).T) * zi = B
    // from scipy's lfilter_zi, avoiding a full matrix solve.

    let b0 = b[0];
    let b_sum: f64 = b[1..].iter().sum();
    let a_tail_sum: f64 = a[1..].iter().sum();

    // B.sum() = sum(b[1:]) - b[0] * sum(a[1:])
    let b_rhs_sum = fmla(-b0, a_tail_sum, b_sum);
    // IminusA[:,0].sum() = 1 + sum(a[1:])
    let denom = 1.0 + a_tail_sum;

    // denom = 1 + sum(a[1:]) == 0 means a pole sits exactly at z=1.
    // zi[0] would be NaN or inf — catch it before the divide.
    if denom == 0.0 {
        return Err(FiltfiltError::UnstableAtDc);
    }

    let mut zi = vec![0.0f64; m];
    let z0 = b_rhs_sum / denom;
    zi[0] = z0;

    let mut asum = 1.0f64;
    let mut csum = 0.0f64;

    for ((&a, &b), zi) in a[1..].iter().zip(b[1..].iter()).zip(zi[1..].iter_mut()) {
        asum += a;
        csum = fmla(-a, b0, csum + b);
        *zi = fmla(asum, z0, -csum);
    }

    // Finite coefficients can still be too large to add up.
    if !zi.iter().all(|v| v.is_finite()) {
        return Err(FiltfiltError::NonFiniteCoefficients);
    }

    Ok(zi)
}

pub(crate) fn lfilter_zi_f64(b: &[f64], a: &[f64]) -> Result<Vec<f64>, FiltfiltError> {
    let (b, a) = normalize(b, a)?;
    zi_normalized(&b, &a)
}

/// Steady-state initial conditions for a unit step; see [`lfilter_zi`](crate::lfilter_zi).
pub(crate) fn lfilter_zi_impl<T: FilterSample>(b: &[T], a: &[T]) -> Result<Vec<T>, FiltfiltError> {
    let (b, a) = normalize(b, a)?;
    Ok(T::from_f64_vec(zi_normalized(&b, &a)?))
}

/// Output of a single-direction filter pass.
#[derive(Debug, Clone, PartialEq)]
pub struct LFilterState<T> {
    /// Filtered signal, same length as the input.
    pub y: Vec<T>,
    /// Final filter state, length `max(b.len(), a.len()) - 1`. Pass it back as `zi` to
    /// continue with the next chunk of the signal.
    pub zi: Vec<T>,
}

/// Builder for a single-direction IIR filter pass, constructed from
/// numerator (`b`) and denominator (`a`) coefficients.
///
/// Obtain via [`LFilterBuilder::new`], optionally set initial conditions
/// with [`.zi()`][LFilterBuilder::zi], then call
/// [`.filter()`][LFilterBuilder::filter] to run the filter.
#[derive(Debug, Copy, Clone)]
pub struct LFilterBuilder<'a, T> {
    /// Numerator (FIR part) coefficients `[b0, b1, …, bP]`.
    pub b: &'a [T],
    /// Denominator (IIR part) coefficients `[a0, a1, …, aQ]`.
    /// `a[0]` is the leading term and must be non-zero; coefficients are
    /// normalised by `a[0]` internally.
    pub a: &'a [T],
    /// Optional initial filter state of length `max(b.len(), a.len()) - 1`.
    /// `None` (the default) starts the filter from all zeros.
    /// Set via [`.zi()`][LFilterBuilder::zi].
    pub zi: Option<&'a [T]>,
}

impl<'a, T: Filtering> LFilterBuilder<'a, T> {
    pub fn new(b: &'a [T], a: &'a [T]) -> Self {
        Self { b, a, zi: None }
    }

    /// Set initial conditions.  Length must equal `max(b.len(), a.len()) - 1`.
    /// If not called, the filter starts from all zeros.
    pub fn zi(mut self, zi: &'a [T]) -> Self {
        self.zi = Some(zi);
        self
    }

    pub fn filter(self, x: &[T]) -> Result<LFilterState<T>, FiltfiltError> {
        T::lfilter_with_zi(x, self)
    }
}

/// One pass of a transposed direct form II filter over `samples`, in place.
///
/// `b` and `a` are normalized and have `z.len() + 1` coefficients; the order is at least 1.
fn df2t_pass<'a>(b: &[f64], a: &[f64], z: &mut [f64], samples: impl Iterator<Item = &'a mut f64>) {
    let m = z.len();
    assert!(m >= 1 && b.len() == m + 1 && a.len() == m + 1);
    let b0 = b[0];
    let (b_mid, a_mid) = (&b[1..m], &a[1..m]);
    let (b_last, a_last) = (b[m], a[m]);
    for v in samples {
        let x = *v;
        let y = fmla(b0, x, z[0]);
        for j in 0..m - 1 {
            // feed-forward first, so that only one multiply-add waits for `y`
            z[j] = fmla(-a_mid[j], y, fmla(b_mid[j], x, z[j + 1]));
        }
        z[m - 1] = fmla(-a_last, y, b_last * x);
        *v = y;
    }
}

/// One-direction filtering with initial conditions; see
/// [`lfilter_with_zi`](crate::lfilter_with_zi).
pub(crate) fn lfilter_with_zi_impl<T: FilterSample>(
    x: &[T],
    options: LFilterBuilder<'_, T>,
) -> Result<LFilterState<T>, FiltfiltError> {
    let (b, a) = normalize(options.b, options.a)?;
    let m = b.len() - 1;
    let mut z: Vec<f64> = match options.zi {
        Some(zi) => {
            if zi.len() != m {
                return Err(FiltfiltError::ZiLengthMismatch {
                    expected: m,
                    got: zi.len(),
                });
            }
            zi.iter().map(|&v| v.to_f64()).collect()
        }
        None => vec![0.0; m],
    };

    let mut y: Vec<f64> = x.iter().map(|&v| v.to_f64()).collect();
    if m == 0 {
        // A pure gain has no state.
        for v in y.iter_mut() {
            *v *= b[0];
        }
    } else {
        df2t_pass(&b, &a, &mut z, y.iter_mut());
    }

    Ok(LFilterState {
        y: T::from_f64_vec(y),
        zi: T::from_f64_vec(z),
    })
}

/// Forward-backward filtering with `(b, a)` coefficients; see [`filtfilt`](crate::filtfilt).
pub(crate) fn filtfilt_impl<T: FilterSample>(
    b: &[T],
    a: &[T],
    x: &[T],
    filter_padding: FilterPadding,
) -> Result<Vec<T>, FiltfiltError> {
    let (b, a) = normalize(b, a)?;
    if x.is_empty() {
        return Err(FiltfiltError::EmptySignal);
    }
    // SciPy: padlen = 3 * max(len(a), len(b)), and len(x) must be greater.
    let pad = 3 * b.len();
    if x.len() <= pad {
        return Err(FiltfiltError::SignalTooShort {
            signal_len: x.len(),
            required: pad,
        });
    }

    let mut body: Vec<f64> = x.iter().map(|&v| v.to_f64()).collect();

    if b.len() <= 3 {
        // Up to second order this is a single section: use the fast section kernel.
        let c = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
        let section = [c(&b, 0), c(&b, 1), c(&b, 2), c(&a, 1), c(&a, 2)];
        let plan = SosFiltFilt::from_normalized(vec![section], pad, filter_padding)?;
        plan.filter_in_place(&mut body)?;
        return Ok(T::from_f64_vec(body));
    }

    // Initial conditions for a unit step, scaled by the first sample of each pass.
    let zi = zi_normalized(&b, &a)?;
    let mut edges = vec![0.0f64; 2 * pad];
    let (head, tail) = edges.split_at_mut(pad);
    filter_padding.edges(x, head, tail, 1);

    // Forward over left padding, signal and right padding.
    let x0 = head[0];
    let mut z: Vec<f64> = zi.iter().map(|&v| v * x0).collect();
    df2t_pass(
        &b,
        &a,
        &mut z,
        head.iter_mut()
            .chain(body.iter_mut())
            .chain(tail.iter_mut()),
    );

    // Backward over right padding and signal; the left padding is not needed any more.
    let y0 = tail[pad - 1];
    for (z, &zi) in z.iter_mut().zip(zi.iter()) {
        *z = zi * y0;
    }
    df2t_pass(
        &b,
        &a,
        &mut z,
        tail.iter_mut().rev().chain(body.iter_mut().rev()),
    );

    Ok(T::from_f64_vec(body))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-6;

    fn assert_vec_approx(actual: &[f64], expected: &[f64], tol: f64, msg: &str) {
        assert_eq!(actual.len(), expected.len(), "{}: length mismatch", msg);
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < tol,
                "{}: index {} — got {}, expected {} (diff {})",
                msg,
                i,
                a,
                e,
                (a - e).abs()
            );
        }
    }

    fn no_nans(v: &[f64], msg: &str) {
        for (i, x) in v.iter().enumerate() {
            assert!(!x.is_nan(), "{}: NaN at index {}", msg, i);
            assert!(!x.is_infinite(), "{}: Inf at index {}", msg, i);
        }
    }

    // ------------------------------------------------------------------
    // lfilter_zi
    // ------------------------------------------------------------------

    #[test]
    fn test_lfilter_zi_identity_filter() {
        // b=[1], a=[1] → no state needed
        let zi = f64::lfilter_zi(&[1.0], &[1.0]).expect("Linear filter state got successfully");
        assert!(zi.is_empty());
    }

    #[test]
    fn test_lfilter_zi_simple_lowpass() {
        // Simple first-order: b=[0.5, 0.5], a=[1.0, -0.0]
        // scipy: lfilter_zi([0.5,0.5],[1.0,0.0]) == [0.5]
        let zi = f64::lfilter_zi(&[0.5, 0.5], &[1.0, 0.0])
            .expect("Linear filter state got successfully");
        assert_eq!(zi.len(), 1);
        assert!((zi[0] - 0.5).abs() < 1e-10, "zi[0] = {}", zi[0]);
    }

    #[test]
    fn test_lfilter_zi_length() {
        // zi length should be max(len(b), len(a)) - 1
        let b = vec![1.0, 2.0, 3.0];
        let a = vec![1.0, 0.5, 0.25];
        let zi = f64::lfilter_zi(&b, &a).expect("Linear filter state got successfully");
        assert_eq!(zi.len(), 2);
    }

    #[test]
    fn test_lfilter_zi_no_nans() {
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.1];
        let zi = f64::lfilter_zi(&b, &a).expect("Linear filter state got successfully");
        no_nans(&zi, "lfilter_zi");
    }

    // ------------------------------------------------------------------
    // lfilter_with_zi
    // ------------------------------------------------------------------

    #[test]
    fn test_lfilter_with_zi_passthrough() {
        // b=[1], a=[1], zi=[] → output == input
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let LFilterState { y, zi: _ } =
            f64::lfilter_with_zi(&x, LFilterBuilder::new(&[1.0], &[1.0]))
                .expect("Linear filter executed successfully");
        assert_vec_approx(&y, &x, TOL, "passthrough");
    }

    #[test]
    fn test_lfilter_with_zi_constant_signal_settled() {
        // With correct zi a constant signal should pass through unchanged
        let b = vec![0.5, 0.5];
        let a = vec![1.0, 0.0];
        let x = vec![3.0; 20];
        let zi_base = f64::lfilter_zi(&b, &a).expect("Linear filter state got successfully");
        let zi: Vec<f64> = zi_base.iter().map(|&z| z * x[0]).collect();
        let LFilterState { y, zi: _ } =
            f64::lfilter_with_zi(&x, LFilterBuilder::new(&b, &a).zi(&zi))
                .expect("Linear filter executed successfully");
        // All outputs should equal 3.0 (settled)
        for (i, &v) in y.iter().enumerate() {
            assert!((v - 3.0).abs() < 1e-10, "index {}: got {}", i, v);
        }
    }

    #[test]
    fn test_lfilter_with_zi_output_length() {
        let x = vec![1.0; 100];
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.1];
        let zi = vec![0.0; 2];
        let LFilterState { y, zi: zf } =
            f64::lfilter_with_zi(&x, LFilterBuilder::new(&b, &a).zi(&zi))
                .expect("Linear filter executed successfully");
        assert_eq!(y.len(), 100);
        assert_eq!(zf.len(), 2);
    }

    #[test]
    fn test_lfilter_with_zi_no_nans() {
        let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin()).collect();
        let b = vec![0.2, 0.5, 0.2];
        let a = vec![1.0, -0.3, 0.1];
        let zi = vec![0.0; 2];
        let LFilterState { y, zi: _ } =
            f64::lfilter_with_zi(&x, LFilterBuilder::new(&b, &a).zi(&zi))
                .expect("Linear filter executed successfully");
        no_nans(&y, "lfilter_with_zi");
    }

    // ------------------------------------------------------------------
    // filtfilt_impl
    // ------------------------------------------------------------------

    #[test]
    fn test_filtfilt_impl_output_length() {
        let x: Vec<f64> = (0..200).map(|i| (i as f64).sin()).collect();
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.1];
        let y = filtfilt_impl(&b, &a, &x, FilterPadding::Odd).unwrap();
        assert_eq!(y.len(), x.len());
    }

    #[test]
    fn test_filtfilt_impl_no_nans() {
        let x: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
        let b = vec![
            4.3909323578773363e-07,
            0.0,
            -1.7563729431509345e-06,
            0.0,
            2.6345594147264016e-06,
            0.0,
            -1.7563729431509345e-06,
            0.0,
            4.3909323578773363e-07,
        ];
        let a = vec![
            1.0,
            -7.852836991432248,
            26.990584149386436,
            -53.03237713543542,
            65.15251936216197,
            -51.248690406703766,
            25.205541117878923,
            -7.086848740900965,
            0.8721086450898761,
        ];
        let y = filtfilt_impl(&b, &a, &x, FilterPadding::Odd).unwrap();
        no_nans(&y, "filtfilt_impl bandpass");
    }

    #[test]
    fn test_filtfilt_impl_zero_phase() {
        // filtfilt_impl must have zero phase: applying to a pure sine at passband
        // frequency should preserve phase (output peak aligns with input peak)
        let fs = 100.0f64;
        let n = 512;
        let freq = 0.3; // Hz — inside [0.15, 0.5] band
        let x: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / fs).sin())
            .collect();
        let b = vec![0.1, 0.2, 0.1];
        let a = vec![1.0, -0.5, 0.1];
        let y = filtfilt_impl(&b, &a, &x, FilterPadding::Odd).unwrap();

        // Find peak index in middle portion (avoid edges)
        let peak_x = x[50..n - 50]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i + 50)
            .unwrap();
        let peak_y = y[50..n - 50]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i + 50)
            .unwrap();
        assert!(
            (peak_x as i64 - peak_y as i64).abs() <= 2,
            "phase shift detected: x peak {}, y peak {}",
            peak_x,
            peak_y
        );
    }

    #[test]
    fn test_filtfilt_impl_constant_signal() {
        // A constant signal through any stable filter should remain constant
        let x = vec![5.0f64; 100];
        let b = vec![0.5, 0.5];
        let a = vec![1.0, 0.0];
        let y = filtfilt_impl(&b, &a, &x, FilterPadding::Odd).unwrap();
        for (i, &v) in y.iter().enumerate() {
            assert!((v - 5.0).abs() < 1e-8, "index {}: got {}", i, v);
        }
    }

    #[test]
    fn test_filtfilt_impl_attenuates_high_freq() {
        // Low-pass filter should reduce high-frequency amplitude
        let fs = 100.0f64;
        let n = 512;
        // High frequency signal (well above cutoff)
        let x_high: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 40.0 * i as f64 / fs).sin())
            .collect();
        // Low-pass like coefficients
        let b = vec![0.5, 0.5];
        let a = vec![1.0, 0.0];
        let y = filtfilt_impl(&b, &a, &x_high, FilterPadding::Odd).unwrap();

        let rms_in: f64 = (x_high.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        let rms_out: f64 = (y.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        assert!(
            rms_out < rms_in * 0.5,
            "expected attenuation, rms_in={} rms_out={}",
            rms_in,
            rms_out
        );
    }

    #[test]
    fn test_filtfilt_impl_matches_scipy_known_output() {
        // Pre-computed with scipy.signal.filtfilt_impl on x = sin(0.2 * arange(10))
        // b = [0.2, 0.5, 0.2], a = [1.0, -0.3, 0.05]
        let x: Vec<f64> = (0..10).map(|i| (i as f64 * 0.2).sin()).collect();
        let b = vec![0.2, 0.5, 0.2];
        let a = vec![1.0, -0.3, 0.05];
        let expected = [
            -0.0, 0.2787264, 0.5463412, 0.7921743, 1.0064125, 1.1804632, 1.3073317, 1.3826565,
            1.4087276, 1.4023399,
        ];
        let y = filtfilt_impl(&b, &a, &x, FilterPadding::Odd).unwrap();
        println!("{:#?}", y);
        for (i, (a, e)) in y.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < 1e-3,
                "index {}: got {}, expected {}",
                i,
                a,
                e
            );
        }
    }
}

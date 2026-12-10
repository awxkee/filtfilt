/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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
use crate::kernel::{Section, pick_lanes, run_lanes, run_scalar};
use crate::pad::FilterPadding;
use crate::sos::SosFilter;
use crate::traits::FilterSample;

/// Padding up to this many samples per side lives on the stack (enough for 10 sections).
const STACK_EDGE: usize = 64;

/// A zero-phase filter prepared once and applied to any number of signals.
///
/// Building the filter validates and normalizes the sections; applying it then does no
/// set-up work, and [`filter_into`](Self::filter_into) /
/// [`filter_in_place`](Self::filter_in_place) do not allocate (for up to 10 sections).
/// The result is the same as [`sosfiltfilt`](crate::sosfiltfilt), which is SciPy's
/// `sosfiltfilt` with its default padding length.
///
/// ```
/// use filtfilt::{FilterPadding, SosFilter, SosFiltFilt};
///
/// // scipy.signal.butter(2, 0.1, output="sos")
/// let sos = [SosFilter::new(
///     [0.020083365564211232, 0.040166731128422464, 0.020083365564211232],
///     [1.0, -1.5610180758007182, 0.6413515380575631],
/// )];
/// let filter = SosFiltFilt::new(&sos, FilterPadding::Odd)?;
///
/// let signal: Vec<f64> = (0..256).map(|i| (i as f64 * 0.05).sin()).collect();
/// let smooth = filter.filter(&signal)?;
/// assert_eq!(smooth.len(), signal.len());
///
/// // Reuse the output buffer for the next signal.
/// let mut out = vec![0.0; signal.len()];
/// filter.filter_into(&signal, &mut out)?;
/// assert_eq!(out, smooth);
/// # Ok::<(), filtfilt::FiltfiltError>(())
/// ```
#[derive(Debug, Clone)]
pub struct SosFiltFilt {
    sections: Vec<Section>,
    /// `gains[k]` is the level of a unit constant in front of section `k`;
    /// one entry more than there are sections.
    gains: Vec<f64>,
    edge: usize,
    padding: FilterPadding,
}

impl SosFiltFilt {
    /// Prepares the cascade `sos` for forward-backward filtering.
    ///
    /// # Errors
    /// - [`EmptySections`](FiltfiltError::EmptySections) when `sos` is empty.
    /// - [`DenominatorLeadingZero`](FiltfiltError::DenominatorLeadingZero) when an `a[0]` is
    ///   zero or not finite.
    /// - [`NonFiniteCoefficients`](FiltfiltError::NonFiniteCoefficients) when a coefficient is
    ///   not finite, also after dividing by `a[0]`, or when the coefficients are so large that
    ///   their sums overflow.
    /// - [`UnstableAtDc`](FiltfiltError::UnstableAtDc) when a section has a pole at `z = 1`.
    pub fn new(sos: &[SosFilter<f64>], padding: FilterPadding) -> Result<Self, FiltfiltError> {
        Self::from_sections(sos, padding)
    }

    pub(crate) fn from_sections<T: FilterSample>(
        sos: &[SosFilter<T>],
        padding: FilterPadding,
    ) -> Result<Self, FiltfiltError> {
        if sos.is_empty() {
            return Err(FiltfiltError::EmptySections);
        }
        let mut sections = Vec::with_capacity(sos.len());
        for s in sos {
            sections.push(normalize_section(s)?);
        }
        // SciPy: ntaps = 2 * n_sections + 1 - min(count(b2 == 0), count(a2 == 0)),
        // counted on the coefficients as given, before dividing by a0.
        let b2_zeros = sos.iter().filter(|s| s.b[2].to_f64() == 0.0).count();
        let a2_zeros = sos.iter().filter(|s| s.a[2].to_f64() == 0.0).count();
        let ntaps = 2 * sections.len() + 1 - b2_zeros.min(a2_zeros);
        Self::from_normalized(sections, 3 * ntaps, padding)
    }

    /// `sections` are `[b0, b1, b2, a1, a2]` with `a0 == 1`; `edge` is the padding length.
    pub(crate) fn from_normalized(
        sections: Vec<Section>,
        edge: usize,
        padding: FilterPadding,
    ) -> Result<Self, FiltfiltError> {
        let mut gains = Vec::with_capacity(sections.len() + 1);
        let mut level = 1.0f64;
        gains.push(level);
        for &[b0, b1, b2, a1, a2] in &sections {
            let den = 1.0 + (a1 + a2);
            if den == 0.0 {
                return Err(FiltfiltError::UnstableAtDc);
            }
            level *= (b0 + b1 + b2) / den;
            // Finite coefficients can still be too large to add up.
            if !den.is_finite() || !level.is_finite() {
                return Err(FiltfiltError::NonFiniteCoefficients);
            }
            gains.push(level);
        }
        Ok(Self {
            sections,
            gains,
            edge,
            padding,
        })
    }

    /// Number of samples the signal is extended by on each side.
    /// A signal must be longer than this to be filtered.
    pub fn padding_len(&self) -> usize {
        self.edge
    }

    /// The edge extension this filter was built with.
    pub fn padding(&self) -> FilterPadding {
        self.padding
    }

    /// Number of second-order sections.
    pub fn sections(&self) -> usize {
        self.sections.len()
    }

    fn check_len(&self, n: usize) -> Result<(), FiltfiltError> {
        if n == 0 {
            return Err(FiltfiltError::EmptySignal);
        }
        if n <= self.edge {
            return Err(FiltfiltError::SignalTooShort {
                signal_len: n,
                required: self.edge,
            });
        }
        Ok(())
    }

    /// Runs `f` with two scratch buffers of `padding_len()` samples.
    fn with_edges<R>(&self, f: impl FnOnce(&mut [f64], &mut [f64]) -> R) -> R {
        let edge = self.edge;
        if edge <= STACK_EDGE {
            let mut head = [0.0f64; STACK_EDGE];
            let mut tail = [0.0f64; STACK_EDGE];
            f(&mut head[..edge], &mut tail[..edge])
        } else {
            let mut both = vec![0.0f64; 2 * edge];
            let (head, tail) = both.split_at_mut(edge);
            f(head, tail)
        }
    }

    /// Filters `x` forward and backward and returns the result.
    ///
    /// # Errors
    /// [`EmptySignal`](FiltfiltError::EmptySignal), or
    /// [`SignalTooShort`](FiltfiltError::SignalTooShort) unless
    /// `x.len() > self.padding_len()`.
    pub fn filter(&self, x: &[f64]) -> Result<Vec<f64>, FiltfiltError> {
        let mut out = vec![0.0; x.len()];
        self.filter_into(x, &mut out)?;
        Ok(out)
    }

    /// Filters `x` into `out` without allocating.
    ///
    /// # Errors
    /// As [`filter`](Self::filter), and
    /// [`LengthMismatch`](FiltfiltError::LengthMismatch) unless `out.len() == x.len()`.
    pub fn filter_into(&self, x: &[f64], out: &mut [f64]) -> Result<(), FiltfiltError> {
        self.check_len(x.len())?;
        if out.len() != x.len() {
            return Err(FiltfiltError::LengthMismatch {
                expected: x.len(),
                got: out.len(),
            });
        }
        self.with_edges(|head, tail| {
            self.padding.edges(x, head, tail, 1);
            run_scalar(&self.sections, &self.gains, head, Some(x), out, tail);
        });
        Ok(())
    }

    /// Filters `x` in place without allocating.
    ///
    /// # Errors
    /// As [`filter`](Self::filter).
    pub fn filter_in_place(&self, x: &mut [f64]) -> Result<(), FiltfiltError> {
        self.check_len(x.len())?;
        self.with_edges(|head, tail| {
            self.padding.edges(x, head, tail, 1);
            run_scalar(&self.sections, &self.gains, head, None, x, tail);
        });
        Ok(())
    }

    /// Filters an `f32` signal. Coefficients, filter state and the signal between the two
    /// passes are `f64`; only the result is rounded to `f32`.
    ///
    /// # Errors
    /// As [`filter`](Self::filter).
    pub fn filter_f32(&self, x: &[f32]) -> Result<Vec<f32>, FiltfiltError> {
        let mut out = vec![0.0f32; x.len()];
        self.filter_f32_into(x, &mut out, &mut Vec::new())?;
        Ok(out)
    }

    /// Filters an `f32` signal into `out`. `scratch` holds the signal in `f64` between the two
    /// passes; it is resized as needed, so keeping it between calls avoids all allocation.
    ///
    /// # Errors
    /// As [`filter_into`](Self::filter_into).
    pub fn filter_f32_into(
        &self,
        x: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f64>,
    ) -> Result<(), FiltfiltError> {
        self.check_len(x.len())?;
        if out.len() != x.len() {
            return Err(FiltfiltError::LengthMismatch {
                expected: x.len(),
                got: out.len(),
            });
        }
        scratch.clear();
        scratch.extend(x.iter().map(|&v| v as f64));
        self.with_edges(|head, tail| {
            self.padding.edges(x, head, tail, 1);
            run_scalar(&self.sections, &self.gains, head, None, scratch, tail);
        });
        for (dst, &v) in out.iter_mut().zip(scratch.iter()) {
            *dst = v as f32;
        }
        Ok(())
    }

    /// Filters several signals, for example the channels of one recording, and returns the
    /// results in the same order.
    ///
    /// Signals of equal length that follow each other are filtered together, several per
    /// SIMD vector (NEON on aarch64, AVX2 or SSE2 on x86_64), which is faster than filtering
    /// them one by one. Every signal gets exactly the result [`filter`](Self::filter) gives.
    ///
    /// # Errors
    /// As [`filter`](Self::filter), for the first signal that is empty or too short.
    pub fn filter_many(&self, signals: &[&[f64]]) -> Result<Vec<Vec<f64>>, FiltfiltError> {
        self.many(signals)
    }

    /// [`filter_many`](Self::filter_many) for `f32` signals, computed in `f64` like
    /// [`filter_f32`](Self::filter_f32).
    ///
    /// # Errors
    /// As [`filter`](Self::filter), for the first signal that is empty or too short.
    pub fn filter_many_f32(&self, signals: &[&[f32]]) -> Result<Vec<Vec<f32>>, FiltfiltError> {
        self.many(signals)
    }

    fn many<T: FilterSample>(&self, signals: &[&[T]]) -> Result<Vec<Vec<T>>, FiltfiltError> {
        for x in signals {
            self.check_len(x.len())?;
        }
        let edge = self.edge;
        let mut outs = Vec::with_capacity(signals.len());
        // head | body | tail of the signals filtered together, interleaved
        let mut buf: Vec<f64> = Vec::new();
        let mut at = 0usize;
        while at < signals.len() {
            let n = signals[at].len();
            let same = signals[at..].iter().take_while(|x| x.len() == n).count();
            let lanes = pick_lanes(same);
            if lanes == 1 {
                let x = signals[at];
                let mut body: Vec<f64> = x.iter().map(|&v| v.to_f64()).collect();
                self.with_edges(|head, tail| {
                    self.padding.edges(x, head, tail, 1);
                    run_scalar(&self.sections, &self.gains, head, None, &mut body, tail);
                });
                outs.push(T::from_f64_vec(body));
                at += 1;
                continue;
            }
            let group = &signals[at..at + same.min(lanes)];
            buf.clear();
            buf.resize((n + 2 * edge) * lanes, 0.0);
            let (head, rest) = buf.split_at_mut(edge * lanes);
            let (body, tail) = rest.split_at_mut(n * lanes);
            for (lane, &x) in group.iter().enumerate() {
                self.padding
                    .edges(x, &mut head[lane..], &mut tail[lane..], lanes);
                for (dst, &v) in body[lane..].iter_mut().step_by(lanes).zip(x.iter()) {
                    *dst = v.to_f64();
                }
            }
            run_lanes(lanes, &self.sections, &self.gains, head, body, tail);
            for lane in 0..group.len() {
                outs.push(
                    body[lane..]
                        .iter()
                        .step_by(lanes)
                        .map(|&v| T::from_f64(v))
                        .collect(),
                );
            }
            at += group.len();
        }
        Ok(outs)
    }
}

/// Validates one section and divides it by `a[0]`.
pub(crate) fn normalize_section<T: FilterSample>(
    s: &SosFilter<T>,
) -> Result<Section, FiltfiltError> {
    let b = s.b.map(|v| v.to_f64());
    let a = s.a.map(|v| v.to_f64());
    if a[0] == 0.0 || !a[0].is_finite() {
        return Err(FiltfiltError::DenominatorLeadingZero);
    }
    let section = [
        b[0] / a[0],
        b[1] / a[0],
        b[2] / a[0],
        a[1] / a[0],
        a[2] / a[0],
    ];
    // The quotients are checked too: a tiny `a[0]` overflows them.
    if !b
        .iter()
        .chain(a.iter())
        .chain(section.iter())
        .all(|v| v.is_finite())
    {
        return Err(FiltfiltError::NonFiniteCoefficients);
    }
    Ok(section)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sos2() -> Vec<SosFilter<f64>> {
        // butter(2, 0.1, output='sos')
        vec![SosFilter::new(
            [
                0.020083365564211232,
                0.040166731128422464,
                0.020083365564211232,
            ],
            [1.0, -1.5610180758007182, 0.6413515380575631],
        )]
    }

    fn sos_n(n: usize) -> Vec<SosFilter<f64>> {
        // Stable, distinct sections; not a designed filter, only a long cascade.
        (0..n)
            .map(|k| {
                let r = 0.80 + 0.01 * k as f64;
                let w = 0.2 + 0.1 * k as f64;
                SosFilter::new(
                    [0.3, 0.2 + 0.01 * k as f64, 0.1],
                    [1.0, -2.0 * r * w.cos(), r * r],
                )
            })
            .collect()
    }

    fn signal(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let noise = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                3.0 + (i as f64 * 0.07).sin() + 0.3 * noise
            })
            .collect()
    }

    /// The textbook way: pad, run each section over the whole signal in transposed direct
    /// form II starting from `sosfilt_zi`, reverse, repeat. This is what SciPy does.
    fn reference(sos: &[SosFilter<f64>], x: &[f64], padding: FilterPadding) -> Vec<f64> {
        let plan = SosFiltFilt::new(sos, padding).unwrap();
        let edge = plan.padding_len();
        let mut ext = padding.extend(x, edge);
        let zi = crate::sosfilt_zi(sos).unwrap();
        for _ in 0..2 {
            let x0 = ext[0];
            for (s, zi) in sos.iter().zip(zi.iter()) {
                let [b0, b1, b2] = s.b.map(|v| v / s.a[0]);
                let [_, a1, a2] = s.a.map(|v| v / s.a[0]);
                let mut z = [zi[0] * x0, zi[1] * x0];
                for v in ext.iter_mut() {
                    let x = *v;
                    let y = b0 * x + z[0];
                    z[0] = b1 * x - a1 * y + z[1];
                    z[1] = b2 * x - a2 * y;
                    *v = y;
                }
            }
            ext.reverse();
        }
        ext[edge..edge + x.len()].to_vec()
    }

    /// Largest difference relative to the largest value of `b`.
    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
        a.iter()
            .zip(b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / scale
    }

    #[test]
    fn matches_the_textbook_form_for_every_cascade_length() {
        // 1..=4 sections use one kernel each; 5..=9 chain groups of four.
        for n in 1..=9 {
            let sos = sos_n(n);
            for padding in [FilterPadding::Odd, FilterPadding::Even] {
                let x = signal(400, n as u64);
                let got = SosFiltFilt::new(&sos, padding).unwrap().filter(&x).unwrap();
                let want = reference(&sos, &x, padding);
                let diff = max_diff(&got, &want);
                assert!(diff < 1e-11, "{n} sections, {padding:?}: {diff:e}");
            }
        }
    }

    #[test]
    fn first_order_sections_and_scaled_a0() {
        // butter(3, 0.2): one first-order and one second-order section, then scaled.
        let sos = [
            SosFilter::new(
                [0.01809893300751445, 0.0361978660150289, 0.01809893300751445],
                [1.0, -0.5095254494944288, 0.0],
            ),
            SosFilter::new(
                [1.0, 1.0, 0.0],
                [1.0, -1.2505164308487296, 0.5457233155094008],
            ),
        ];
        let scaled: Vec<_> = sos
            .iter()
            .map(|s| SosFilter::new(s.b.map(|v| v * 4.0), s.a.map(|v| v * 4.0)))
            .collect();
        let x = signal(300, 7);
        let plan = SosFiltFilt::new(&sos, FilterPadding::Odd).unwrap();
        // ntaps = 2 * 2 + 1 - min(1, 1) = 4
        assert_eq!(plan.padding_len(), 12);
        let got = plan.filter(&x).unwrap();
        assert!(max_diff(&got, &reference(&sos, &x, FilterPadding::Odd)) < 1e-10);
        let got_scaled = SosFiltFilt::new(&scaled, FilterPadding::Odd)
            .unwrap()
            .filter(&x)
            .unwrap();
        assert!(max_diff(&got, &got_scaled) < 1e-12);
    }

    #[test]
    fn into_in_place_and_allocating_agree_exactly() {
        for n in [1, 3, 6] {
            let plan = SosFiltFilt::new(&sos_n(n), FilterPadding::Odd).unwrap();
            let x = signal(257, 3);
            let want = plan.filter(&x).unwrap();
            let mut out = vec![0.0; x.len()];
            plan.filter_into(&x, &mut out).unwrap();
            assert_eq!(out, want);
            let mut in_place = x.clone();
            plan.filter_in_place(&mut in_place).unwrap();
            assert_eq!(in_place, want);
        }
    }

    #[test]
    fn many_equals_one_by_one_exactly() {
        // 12 sections: more than one group, and padding longer than the stack buffers.
        for n_sections in [1, 2, 4, 5, 12] {
            let plan = SosFiltFilt::new(&sos_n(n_sections), FilterPadding::Odd).unwrap();
            // Runs of 1, 2, 3, 4 and 5 equal lengths, then a different length in between.
            let lens = [300, 300, 300, 300, 300, 200, 310, 310, 250, 250, 250, 120];
            let xs: Vec<Vec<f64>> = lens
                .iter()
                .enumerate()
                .map(|(i, &n)| signal(n, i as u64 + 1))
                .collect();
            let refs: Vec<&[f64]> = xs.iter().map(|x| x.as_slice()).collect();
            for take in 0..=refs.len() {
                let got = plan.filter_many(&refs[..take]).unwrap();
                assert_eq!(got.len(), take);
                for (x, y) in refs[..take].iter().zip(got.iter()) {
                    assert_eq!(y, &plan.filter(x).unwrap(), "{n_sections} sections");
                }
            }
        }
    }

    #[test]
    fn many_f32_equals_one_by_one_exactly() {
        let plan = SosFiltFilt::new(&sos_n(2), FilterPadding::Even).unwrap();
        let xs: Vec<Vec<f32>> = (0..7)
            .map(|i| signal(180, i + 1).iter().map(|&v| v as f32).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
        let got = plan.filter_many_f32(&refs).unwrap();
        for (x, y) in refs.iter().zip(got.iter()) {
            assert_eq!(y, &plan.filter_f32(x).unwrap());
        }
    }

    #[test]
    fn f32_signal_is_computed_in_f64() {
        // A small ripple on a large offset: f32 arithmetic would lose the ripple's low bits.
        let plan = SosFiltFilt::new(&sos2(), FilterPadding::Odd).unwrap();
        let x64: Vec<f64> = (0..600)
            .map(|i| 128.0 + 0.05 * (i as f64 * 0.02).sin())
            .collect();
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let widened: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
        let want = plan.filter(&widened).unwrap();
        let got = plan.filter_f32(&x32).unwrap();
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(*g, *w as f32);
        }
        let mut out = vec![0.0f32; x32.len()];
        let mut scratch = Vec::new();
        plan.filter_f32_into(&x32, &mut out, &mut scratch).unwrap();
        assert_eq!(out, got);
    }

    #[test]
    fn constant_signal_stays_constant() {
        for n in [1, 2, 5] {
            let sos = sos_n(n);
            let plan = SosFiltFilt::new(&sos, FilterPadding::Odd).unwrap();
            let dc: f64 = sos
                .iter()
                .map(|s| s.b.iter().sum::<f64>() / s.a.iter().sum::<f64>())
                .product();
            let y = plan.filter(&vec![1000.0; 200]).unwrap();
            for v in y {
                assert!((v - 1000.0 * dc * dc).abs() < 1e-9 * 1000.0 * dc * dc);
            }
        }
    }

    #[test]
    fn length_boundary_matches_scipy() {
        // SciPy requires len(x) > padlen.
        let plan = SosFiltFilt::new(&sos2(), FilterPadding::Odd).unwrap();
        assert_eq!(plan.padding_len(), 9);
        assert_eq!(
            plan.filter(&signal(9, 1)),
            Err(FiltfiltError::SignalTooShort {
                signal_len: 9,
                required: 9
            })
        );
        assert_eq!(plan.filter(&signal(10, 1)).unwrap().len(), 10);
        assert_eq!(plan.filter(&[]), Err(FiltfiltError::EmptySignal));
        let refs: [&[f64]; 2] = [&signal(50, 1), &signal(9, 2)];
        assert!(matches!(
            plan.filter_many(&refs),
            Err(FiltfiltError::SignalTooShort { .. })
        ));
        assert_eq!(plan.filter_many(&[]).unwrap().len(), 0);
    }

    #[test]
    fn long_cascade_uses_heap_edges() {
        // 12 sections: padding of 75 samples does not fit the stack buffers.
        let sos = sos_n(12);
        let plan = SosFiltFilt::new(&sos, FilterPadding::Odd).unwrap();
        assert!(plan.padding_len() > STACK_EDGE);
        let x = signal(500, 5);
        let diff = max_diff(
            &plan.filter(&x).unwrap(),
            &reference(&sos, &x, FilterPadding::Odd),
        );
        assert!(diff < 1e-10, "{diff:e}");
    }

    #[test]
    fn wrong_output_length_is_reported() {
        let plan = SosFiltFilt::new(&sos2(), FilterPadding::Odd).unwrap();
        let x = signal(64, 1);
        let mut out = vec![0.0; 63];
        assert_eq!(
            plan.filter_into(&x, &mut out),
            Err(FiltfiltError::LengthMismatch {
                expected: 64,
                got: 63
            })
        );
    }

    #[test]
    fn construction_errors() {
        let pad = FilterPadding::Odd;
        assert_eq!(
            SosFiltFilt::new(&[], pad).unwrap_err(),
            FiltfiltError::EmptySections
        );
        let s = sos2()[0];
        assert_eq!(
            SosFiltFilt::new(&[SosFilter::new(s.b, [0.0, s.a[1], s.a[2]])], pad).unwrap_err(),
            FiltfiltError::DenominatorLeadingZero
        );
        assert_eq!(
            SosFiltFilt::new(&[SosFilter::new([f64::NAN, 0.0, 0.0], s.a)], pad).unwrap_err(),
            FiltfiltError::NonFiniteCoefficients
        );
        // a0 so small that the normalized coefficients overflow
        assert_eq!(
            SosFiltFilt::new(&[SosFilter::new(s.b, [5e-324, s.a[1], s.a[2]])], pad).unwrap_err(),
            FiltfiltError::NonFiniteCoefficients
        );
        // pole at z = 1: 1 + a1 + a2 == 0
        assert_eq!(
            SosFiltFilt::new(&[SosFilter::new(s.b, [1.0, -1.5, 0.5])], pad).unwrap_err(),
            FiltfiltError::UnstableAtDc
        );
    }

    #[test]
    fn nan_in_the_signal_does_not_panic() {
        let plan = SosFiltFilt::new(&sos2(), FilterPadding::Odd).unwrap();
        let mut x = signal(100, 1);
        x[40] = f64::NAN;
        let y = plan.filter(&x).unwrap();
        assert!(y.iter().all(|v| v.is_nan()));
    }
}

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
//! Glue for filters designed with the [`impiir`] crate (feature `impiir`).
//!
//! `impiir` designs Butterworth, Chebyshev and elliptic filters; this crate applies them.
//! Both describe a filter the same way, so the conversions here only move coefficients.
use crate::FilterOptions;
use crate::filtfilt_error::FiltfiltError;
use crate::pad::FilterPadding;
use crate::plan::SosFiltFilt;
use crate::sos::SosFilter;
use std::borrow::Cow;

impl<T> From<impiir::SosFilter<T>> for SosFilter<T> {
    fn from(section: impiir::SosFilter<T>) -> Self {
        Self {
            b: section.b,
            a: section.a,
        }
    }
}

impl<T: Copy> From<&impiir::SosFilter<T>> for SosFilter<T> {
    fn from(section: &impiir::SosFilter<T>) -> Self {
        Self {
            b: section.b,
            a: section.a,
        }
    }
}

impl SosFiltFilt {
    /// Prepares sections designed with `impiir` for forward-backward filtering.
    ///
    /// The sections stay in `f64`, also for `f32` signals: use
    /// [`filter_f32`](Self::filter_f32) instead of rounding the coefficients.
    ///
    /// ```
    /// use filtfilt::{FilterPadding, SosFiltFilt};
    /// use impiir::ButterworthFilter;
    ///
    /// // 0.7 to 4 Hz band-pass for a signal sampled at 30 Hz
    /// let sections = ButterworthFilter::new(3)
    ///     .bandpass(0.7, 4.0)
    ///     .sample_rate(30.0)
    ///     .sos()
    ///     .expect("valid design");
    /// let filter = SosFiltFilt::from_impiir(&sections, FilterPadding::Odd)?;
    ///
    /// let signal: Vec<f32> = (0..300).map(|i| 128.0 + (i as f32 * 0.3).sin()).collect();
    /// let filtered = filter.filter_f32(&signal)?;
    /// assert_eq!(filtered.len(), signal.len());
    /// // a band-pass removes the offset
    /// assert!(filtered[150].abs() < 2.0);
    /// # Ok::<(), filtfilt::FiltfiltError>(())
    /// ```
    ///
    /// # Errors
    /// As [`SosFiltFilt::new`].
    #[cfg_attr(docsrs, doc(cfg(feature = "impiir")))]
    pub fn from_impiir(
        sections: &[impiir::SosFilter<f64>],
        padding: FilterPadding,
    ) -> Result<Self, FiltfiltError> {
        let sections: Vec<SosFilter<f64>> = sections.iter().map(SosFilter::from).collect();
        Self::new(&sections, padding)
    }
}

/// Borrows the coefficients; the padding is [`FilterPadding::Odd`], SciPy's default.
/// Set `pad_type` on the result for another one.
///
/// ```
/// use filtfilt::{filtfilt, FilterOptions};
/// use impiir::ButterworthFilter;
///
/// let ba = ButterworthFilter::new(2).highpass(0.13).sample_rate(4.0).ba().expect("valid design");
/// let signal: Vec<f64> = (0..64).map(|i| 5.0 + (i as f64 * 0.9).sin()).collect();
/// let filtered = filtfilt(&signal, FilterOptions::from(&ba))?;
/// assert_eq!(filtered.len(), signal.len());
/// # Ok::<(), filtfilt::FiltfiltError>(())
/// ```
#[cfg_attr(docsrs, doc(cfg(feature = "impiir")))]
impl<'a> From<&'a impiir::BaFilter> for FilterOptions<'a, f64> {
    fn from(ba: &'a impiir::BaFilter) -> Self {
        Self {
            a: Cow::Borrowed(&ba.a),
            b: Cow::Borrowed(&ba.b),
            pad_type: FilterPadding::Odd,
        }
    }
}

/// Takes the coefficients; the padding is [`FilterPadding::Odd`], SciPy's default.
#[cfg_attr(docsrs, doc(cfg(feature = "impiir")))]
impl From<impiir::BaFilter> for FilterOptions<'static, f64> {
    fn from(ba: impiir::BaFilter) -> Self {
        Self {
            a: Cow::Owned(ba.a),
            b: Cow::Owned(ba.b),
            pad_type: FilterPadding::Odd,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{filtfilt, sosfiltfilt};
    use impiir::{ButterworthFilter, Chebyshev2Filter};

    fn signal(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                128.0 + (0.21 * t).sin() + 0.3 * (1.3 * t).cos()
            })
            .collect()
    }

    #[test]
    fn sections_convert_without_change() {
        let designed = ButterworthFilter::new(4)
            .bandpass(0.15, 0.4)
            .sample_rate(30.0)
            .sos()
            .unwrap();
        assert_eq!(designed.len(), 4);
        for s in &designed {
            let by_ref = SosFilter::from(s);
            let by_value: SosFilter<f64> = (*s).into();
            assert_eq!(by_ref, by_value);
            assert_eq!((by_ref.b, by_ref.a), (s.b, s.a));
        }
        let narrow: SosFilter<f32> = designed[0].to_f32().into();
        assert_eq!(narrow.a[1], designed[0].a[1] as f32);
    }

    #[test]
    fn from_impiir_is_the_same_filter_as_converting_by_hand() {
        let designed = Chebyshev2Filter::new(4, 40.0)
            .lowpass(3.0)
            .sample_rate(30.0)
            .sos()
            .unwrap();
        let by_hand: Vec<SosFilter<f64>> = designed.iter().map(SosFilter::from).collect();
        let x = signal(400);
        let filter = SosFiltFilt::from_impiir(&designed, FilterPadding::Even).unwrap();
        assert_eq!(
            filter.filter(&x).unwrap(),
            sosfiltfilt(&by_hand, &x, FilterPadding::Even).unwrap()
        );
    }

    #[test]
    fn f64_sections_keep_a_constant_exact_for_f32_signals() {
        let designed = ButterworthFilter::new(2)
            .lowpass(3.0)
            .sample_rate(30.0)
            .sos()
            .unwrap();
        let x: Vec<f32> = vec![128.0; 400];
        let y = SosFiltFilt::from_impiir(&designed, FilterPadding::Odd)
            .unwrap()
            .filter_f32(&x)
            .unwrap();
        // A low-pass has unit gain at DC: a constant must come back unchanged. (With the
        // sections rounded to f32, as callers did before, the gain is off by about 1e-6.)
        assert!(y.iter().all(|&v| v == 128.0));
    }

    #[test]
    fn ba_converts_borrowed_and_owned() {
        let ba = ButterworthFilter::new(2)
            .highpass(0.13)
            .sample_rate(4.0)
            .ba()
            .unwrap();
        let x = signal(200);
        let borrowed = FilterOptions::from(&ba);
        assert_eq!(borrowed.pad_type, FilterPadding::Odd);
        assert_eq!((&borrowed.b[..], &borrowed.a[..]), (&ba.b[..], &ba.a[..]));
        let y_borrowed = filtfilt(&x, borrowed).unwrap();
        let mut owned = FilterOptions::from(ba.clone());
        let y_owned = filtfilt(&x, owned.clone()).unwrap();
        assert_eq!(y_borrowed, y_owned);
        // a high-pass removes the offset
        assert!(y_owned[100].abs() < 2.0);
        owned.pad_type = FilterPadding::Even;
        assert_ne!(filtfilt(&x, owned).unwrap(), y_owned);
        // too short for the padding of 9
        assert!(matches!(
            filtfilt(&x[..9], FilterOptions::from(&ba)),
            Err(FiltfiltError::SignalTooShort { .. })
        ));
    }
}

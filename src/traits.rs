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
use crate::filtfilt::{lfilter_with_zi_impl, lfilter_zi_impl};
use crate::filtfilt_error::FiltfiltError;
use crate::plan::SosFiltFilt;
use crate::sos::{sosfilt_impl, sosfilt_zi_impl};
use crate::{
    FilterPadding, LFilterBuilder, LFilterState, SosFilter, SosFilterBuilder, SosFilterState,
};

/// A sample type of the public API. All arithmetic is done in `f64`; this is only how samples
/// and coefficients get in and out.
pub(crate) trait FilterSample: Copy + 'static {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
    /// Converts a finished buffer; free for `f64`.
    fn from_f64_vec(v: Vec<f64>) -> Vec<Self>;
}

impl FilterSample for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    fn from_f64_vec(v: Vec<f64>) -> Vec<Self> {
        v.iter().map(|&v| v as f32).collect()
    }
}

impl FilterSample for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }

    fn from_f64_vec(v: Vec<f64>) -> Vec<Self> {
        v
    }
}

/// The sample types this crate filters: `f32` and `f64`. Both are computed in `f64`.
pub trait Filtering: Sized {
    fn lfilter_zi(b: &[Self], a: &[Self]) -> Result<Vec<Self>, FiltfiltError>;
    fn lfilter_with_zi(
        x: &[Self],
        options: LFilterBuilder<'_, Self>,
    ) -> Result<LFilterState<Self>, FiltfiltError>;
    fn sosfilt_zi(sos: &[SosFilter<Self>]) -> Result<Vec<[Self; 2]>, FiltfiltError>;
    fn sosfiltfilt(
        sos: &[SosFilter<Self>],
        x: &[Self],
        padding: FilterPadding,
    ) -> Result<Vec<Self>, FiltfiltError>;
    fn sosfilt(
        x: &[Self],
        options: SosFilterBuilder<'_, Self>,
    ) -> Result<SosFilterState<Self>, FiltfiltError>;
}

impl Filtering for f32 {
    fn lfilter_zi(b: &[Self], a: &[Self]) -> Result<Vec<Self>, FiltfiltError> {
        lfilter_zi_impl(b, a)
    }

    fn lfilter_with_zi(
        x: &[Self],
        options: LFilterBuilder<'_, Self>,
    ) -> Result<LFilterState<Self>, FiltfiltError> {
        lfilter_with_zi_impl(x, options)
    }

    fn sosfilt_zi(sos: &[SosFilter<Self>]) -> Result<Vec<[Self; 2]>, FiltfiltError> {
        sosfilt_zi_impl(sos)
    }

    fn sosfiltfilt(
        sos: &[SosFilter<Self>],
        x: &[Self],
        padding: FilterPadding,
    ) -> Result<Vec<Self>, FiltfiltError> {
        SosFiltFilt::from_sections(sos, padding)?.filter_f32(x)
    }

    fn sosfilt(
        x: &[Self],
        options: SosFilterBuilder<'_, Self>,
    ) -> Result<SosFilterState<Self>, FiltfiltError> {
        sosfilt_impl(x, options)
    }
}

impl Filtering for f64 {
    fn lfilter_zi(b: &[Self], a: &[Self]) -> Result<Vec<Self>, FiltfiltError> {
        lfilter_zi_impl(b, a)
    }

    fn lfilter_with_zi(
        x: &[Self],
        options: LFilterBuilder<'_, Self>,
    ) -> Result<LFilterState<Self>, FiltfiltError> {
        lfilter_with_zi_impl(x, options)
    }

    fn sosfilt_zi(sos: &[SosFilter<Self>]) -> Result<Vec<[Self; 2]>, FiltfiltError> {
        sosfilt_zi_impl(sos)
    }

    fn sosfiltfilt(
        sos: &[SosFilter<Self>],
        x: &[Self],
        padding: FilterPadding,
    ) -> Result<Vec<Self>, FiltfiltError> {
        SosFiltFilt::from_sections(sos, padding)?.filter(x)
    }

    fn sosfilt(
        x: &[Self],
        options: SosFilterBuilder<'_, Self>,
    ) -> Result<SosFilterState<Self>, FiltfiltError> {
        sosfilt_impl(x, options)
    }
}

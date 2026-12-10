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

/// Everything that can go wrong in this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FiltfiltError {
    /// `b` has no coefficients.
    EmptyNumerator,
    /// `a` has no coefficients.
    EmptyDenominator,
    /// `a[0]` is zero or not finite.
    DenominatorLeadingZero,
    /// A coefficient is NaN or infinite, becomes so when divided by `a[0]`, or the coefficients
    /// are so large that their sums overflow.
    NonFiniteCoefficients,
    /// The input signal has no samples.
    EmptySignal,
    /// The signal must be longer than the padding, `signal_len > required`.
    SignalTooShort { signal_len: usize, required: usize },
    /// A pole sits exactly at `z = 1`, so the steady-state initial conditions do not exist.
    UnstableAtDc,
    /// The initial state has the wrong number of entries.
    ZiLengthMismatch { expected: usize, got: usize },
    /// The list of second-order sections is empty.
    EmptySections,
    /// The output buffer does not have the length of the signal.
    LengthMismatch { expected: usize, got: usize },
}

impl std::fmt::Display for FiltfiltError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FiltfiltError::EmptyNumerator => write!(f, "b coefficients must not be empty"),
            FiltfiltError::EmptyDenominator => write!(f, "a coefficients must not be empty"),
            FiltfiltError::DenominatorLeadingZero => {
                write!(
                    f,
                    "a[0] must not be zero or non-finite (used as normalisation divisor)"
                )
            }
            FiltfiltError::NonFiniteCoefficients => {
                write!(f, "all filter coefficients must be finite (no NaN or Inf)")
            }
            FiltfiltError::EmptySignal => write!(f, "input signal must not be empty"),
            FiltfiltError::SignalTooShort {
                signal_len,
                required,
            } => write!(
                f,
                "input signal length ({}) must be greater than padding length ({}); \
                 provide a longer signal or reduce filter order",
                signal_len, required
            ),
            FiltfiltError::UnstableAtDc => f.write_str("Unstable at DC"),
            FiltfiltError::ZiLengthMismatch { expected, got } => {
                f.write_fmt(format_args!("Zi should be {expected}, but got {got}"))
            }
            FiltfiltError::EmptySections => {
                write!(f, "at least one second-order section is required")
            }
            FiltfiltError::LengthMismatch { expected, got } => {
                write!(
                    f,
                    "output buffer length should be {expected}, but got {got}"
                )
            }
        }
    }
}

impl std::error::Error for FiltfiltError {}

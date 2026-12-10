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
//! The zero-phase kernel shared by every second-order-section entry point.
//!
//! Each section is run in direct form I,
//!
//! ```text
//! y[n] = -a1*y[n-1] + (-a2*y[n-2] + (b0*x[n] + (b1*x[n-1] + b2*x[n-2])))
//! ```
//!
//! so that only the outermost multiply-add depends on the previous output: the loop-carried
//! dependency is one fused multiply-add per sample. All sections of a group (up to four) are
//! advanced per sample, which lets the processor overlap them; their state lives in registers.
//! The input history of section `k + 1` is the output history of section `k`.
//!
//! The kernel is generic over [`Lane`]: one `f64` for a single signal, or a vector whose lanes
//! hold independent signals.
use crate::mla::STATIC_FMA;

/// One normalized section, `[b0, b1, b2, a1, a2]` with `a0 == 1`.
pub(crate) type Section = [f64; 5];

/// Sections advanced together. More than this many and the state no longer fits in registers.
pub(crate) const GROUP: usize = 4;

pub(crate) trait Lane: Copy {
    /// Number of `f64` values, that is, of independent signals.
    const N: usize;
    fn splat(v: f64) -> Self;
    /// Reads `N` values from the start of `s`.
    fn load(s: &[f64]) -> Self;
    /// Writes `N` values to the start of `s`.
    fn store(self, s: &mut [f64]);
    fn mul(self, o: Self) -> Self;
    /// `self + a * b`
    fn mla(self, a: Self, b: Self) -> Self;
    /// `self - a * b`
    fn mls(self, a: Self, b: Self) -> Self;
}

/// A single signal. `FMA` selects fused multiply-add; it must only be `true` where the
/// instruction is available, otherwise `mul_add` falls back to a slow library call.
#[derive(Copy, Clone)]
pub(crate) struct Scalar<const FMA: bool>(f64);

impl<const FMA: bool> Lane for Scalar<FMA> {
    const N: usize = 1;

    #[inline(always)]
    fn splat(v: f64) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn load(s: &[f64]) -> Self {
        Self(s[0])
    }

    #[inline(always)]
    fn store(self, s: &mut [f64]) {
        s[0] = self.0;
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0)
    }

    #[inline(always)]
    fn mla(self, a: Self, b: Self) -> Self {
        if FMA {
            Self(a.0.mul_add(b.0, self.0))
        } else {
            Self(self.0 + a.0 * b.0)
        }
    }

    #[inline(always)]
    fn mls(self, a: Self, b: Self) -> Self {
        if FMA {
            Self((-a.0).mul_add(b.0, self.0))
        } else {
            Self(self.0 - a.0 * b.0)
        }
    }
}

struct Coefs<V, const NS: usize> {
    c: [[V; 5]; NS],
}

impl<V: Lane, const NS: usize> Coefs<V, NS> {
    #[inline(always)]
    fn new(sections: &[Section]) -> Self {
        let mut c = [[V::splat(0.0); 5]; NS];
        for (dst, src) in c.iter_mut().zip(sections.iter()) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = V::splat(s);
            }
        }
        Self { c }
    }
}

struct State<V, const NS: usize> {
    /// The last two inputs of each section, newest first.
    xin: [[V; 2]; NS],
    /// The last two outputs of the last section, newest first.
    out: [V; 2],
}

impl<V: Lane, const NS: usize> State<V, NS> {
    /// Steady state for a constant input `c0` of the whole cascade. `gains[k]` is the level of
    /// that constant in front of section `k` of this group, `gains[NS]` behind its last one.
    /// This is what SciPy's `sosfilt_zi(sos) * c0` encodes for the transposed form.
    #[inline(always)]
    fn settled(c0: V, gains: &[f64]) -> Self {
        let mut xin = [[c0; 2]; NS];
        for (x, &g) in xin.iter_mut().zip(gains.iter()) {
            let v = c0.mul(V::splat(g));
            *x = [v, v];
        }
        let o = c0.mul(V::splat(gains[NS]));
        Self { xin, out: [o, o] }
    }

    #[inline(always)]
    fn step(&mut self, c: &Coefs<V, NS>, mut v: V) -> V {
        for k in 0..NS {
            let [b0, b1, b2, a1, a2] = c.c[k];
            let [x1, x2] = self.xin[k];
            let [y1, y2] = if k + 1 < NS {
                self.xin[k + 1]
            } else {
                self.out
            };
            let ff = b2.mul(x2).mla(b1, x1).mla(b0, v);
            let y = ff.mls(a2, y2).mls(a1, y1);
            self.xin[k] = [v, x1];
            v = y;
        }
        self.out = [v, self.out[0]];
        v
    }
}

/// One group of sections forwards over left padding, body and right padding. The body is read
/// from `src` when given (the first group, filtering out of place) and from `body` otherwise.
#[inline(always)]
fn forward<V: Lane, const NS: usize>(
    sections: &[Section],
    gains: &[f64],
    x0: V,
    head: &mut [f64],
    src: Option<&[f64]>,
    body: &mut [f64],
    tail: &mut [f64],
) {
    let c = Coefs::<V, NS>::new(sections);
    let mut st = State::<V, NS>::settled(x0, gains);
    for s in head.chunks_exact_mut(V::N) {
        st.step(&c, V::load(s)).store(s);
    }
    match src {
        Some(x) => {
            for (d, s) in body.chunks_exact_mut(V::N).zip(x.chunks_exact(V::N)) {
                st.step(&c, V::load(s)).store(d);
            }
        }
        None => {
            for s in body.chunks_exact_mut(V::N) {
                st.step(&c, V::load(s)).store(s);
            }
        }
    }
    for s in tail.chunks_exact_mut(V::N) {
        st.step(&c, V::load(s)).store(s);
    }
}

/// One group of sections backwards over right padding and body. The left padding is not
/// needed any more: nothing in the body depends on it in this direction.
#[inline(always)]
fn backward<V: Lane, const NS: usize>(
    sections: &[Section],
    gains: &[f64],
    y0: V,
    body: &mut [f64],
    tail: &mut [f64],
) {
    let c = Coefs::<V, NS>::new(sections);
    let mut st = State::<V, NS>::settled(y0, gains);
    for s in tail.chunks_exact_mut(V::N).rev() {
        st.step(&c, V::load(s)).store(s);
    }
    for s in body.chunks_exact_mut(V::N).rev() {
        st.step(&c, V::load(s)).store(s);
    }
}

/// Forward-backward filtering of `V::N` interleaved signals.
///
/// `head` and `tail` hold the padded samples in front of and behind the body (same length,
/// at least one sample each); `gains` has one entry more than `sections`. On return `body`
/// holds the result; `head` and `tail` are scratch.
#[inline(always)]
fn run_all<V: Lane>(
    sections: &[Section],
    gains: &[f64],
    head: &mut [f64],
    src: Option<&[f64]>,
    body: &mut [f64],
    tail: &mut [f64],
) {
    // Whole lanes only: a remainder would be skipped silently.
    debug_assert!(head.len() >= V::N && head.len() == tail.len());
    debug_assert!(head.len().is_multiple_of(V::N) && body.len().is_multiple_of(V::N));
    debug_assert!(src.is_none_or(|x| x.len() == body.len()));
    debug_assert!(gains.len() == sections.len() + 1);
    let x0 = V::load(head);
    let mut src = src;
    let mut at = 0usize;
    for group in sections.chunks(GROUP) {
        let g = &gains[at..=at + group.len()];
        match group.len() {
            1 => forward::<V, 1>(group, g, x0, head, src, body, tail),
            2 => forward::<V, 2>(group, g, x0, head, src, body, tail),
            3 => forward::<V, 3>(group, g, x0, head, src, body, tail),
            _ => forward::<V, 4>(group, g, x0, head, src, body, tail),
        }
        at += group.len();
        src = None;
    }
    let y0 = V::load(&tail[tail.len() - V::N..]);
    at = 0;
    for group in sections.chunks(GROUP) {
        let g = &gains[at..=at + group.len()];
        match group.len() {
            1 => backward::<V, 1>(group, g, y0, body, tail),
            2 => backward::<V, 2>(group, g, y0, body, tail),
            3 => backward::<V, 3>(group, g, y0, body, tail),
            _ => backward::<V, 4>(group, g, y0, body, tail),
        }
        at += group.len();
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lane;
    use std::arch::aarch64::*;

    /// Two signals in one NEON vector. NEON is part of the aarch64 baseline.
    #[derive(Copy, Clone)]
    pub(crate) struct Neon2(float64x2_t);

    #[allow(unused_unsafe)]
    impl Lane for Neon2 {
        const N: usize = 2;

        #[inline(always)]
        fn splat(v: f64) -> Self {
            // SAFETY: NEON is always available on aarch64.
            unsafe { Self(vdupq_n_f64(v)) }
        }

        #[inline(always)]
        fn load(s: &[f64]) -> Self {
            assert!(s.len() >= 2);
            // SAFETY: two values are readable, checked above.
            unsafe { Self(vld1q_f64(s.as_ptr())) }
        }

        #[inline(always)]
        fn store(self, s: &mut [f64]) {
            assert!(s.len() >= 2);
            // SAFETY: two values are writable, checked above.
            unsafe { vst1q_f64(s.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            // SAFETY: NEON is always available on aarch64.
            unsafe { Self(vmulq_f64(self.0, o.0)) }
        }

        #[inline(always)]
        fn mla(self, a: Self, b: Self) -> Self {
            // SAFETY: NEON is always available on aarch64.
            unsafe { Self(vfmaq_f64(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn mls(self, a: Self, b: Self) -> Self {
            // SAFETY: NEON is always available on aarch64.
            unsafe { Self(vfmsq_f64(self.0, a.0, b.0)) }
        }
    }

    /// Two vectors side by side: twice the signals per step.
    #[derive(Copy, Clone)]
    pub(crate) struct Pair<V>(V, V);

    impl<V: Lane> Lane for Pair<V> {
        const N: usize = 2 * V::N;

        #[inline(always)]
        fn splat(v: f64) -> Self {
            Self(V::splat(v), V::splat(v))
        }

        #[inline(always)]
        fn load(s: &[f64]) -> Self {
            Self(V::load(&s[..V::N]), V::load(&s[V::N..]))
        }

        #[inline(always)]
        fn store(self, s: &mut [f64]) {
            let (lo, hi) = s.split_at_mut(V::N);
            self.0.store(lo);
            self.1.store(hi);
        }

        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Self(self.0.mul(o.0), self.1.mul(o.1))
        }

        #[inline(always)]
        fn mla(self, a: Self, b: Self) -> Self {
            Self(self.0.mla(a.0, b.0), self.1.mla(a.1, b.1))
        }

        #[inline(always)]
        fn mls(self, a: Self, b: Self) -> Self {
            Self(self.0.mls(a.0, b.0), self.1.mls(a.1, b.1))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Lane, Scalar, Section, run_all};
    use std::arch::x86_64::*;

    /// Two signals in one SSE2 vector; SSE2 is part of the x86_64 baseline. Uses fused
    /// multiply-add only when the crate is compiled with it, like the scalar path.
    #[derive(Copy, Clone)]
    pub(crate) struct Sse2(__m128d);

    #[allow(unused_unsafe)]
    impl Lane for Sse2 {
        const N: usize = 2;

        #[inline(always)]
        fn splat(v: f64) -> Self {
            // SAFETY: SSE2 is always available on x86_64.
            unsafe { Self(_mm_set1_pd(v)) }
        }

        #[inline(always)]
        fn load(s: &[f64]) -> Self {
            assert!(s.len() >= 2);
            // SAFETY: two values are readable, checked above.
            unsafe { Self(_mm_loadu_pd(s.as_ptr())) }
        }

        #[inline(always)]
        fn store(self, s: &mut [f64]) {
            assert!(s.len() >= 2);
            // SAFETY: two values are writable, checked above.
            unsafe { _mm_storeu_pd(s.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            // SAFETY: SSE2 is always available on x86_64.
            unsafe { Self(_mm_mul_pd(self.0, o.0)) }
        }

        #[inline(always)]
        fn mla(self, a: Self, b: Self) -> Self {
            #[cfg(target_feature = "fma")]
            // SAFETY: FMA is enabled for the whole crate.
            unsafe {
                Self(_mm_fmadd_pd(a.0, b.0, self.0))
            }
            #[cfg(not(target_feature = "fma"))]
            // SAFETY: SSE2 is always available on x86_64.
            unsafe {
                Self(_mm_add_pd(self.0, _mm_mul_pd(a.0, b.0)))
            }
        }

        #[inline(always)]
        fn mls(self, a: Self, b: Self) -> Self {
            #[cfg(target_feature = "fma")]
            // SAFETY: FMA is enabled for the whole crate.
            unsafe {
                Self(_mm_fnmadd_pd(a.0, b.0, self.0))
            }
            #[cfg(not(target_feature = "fma"))]
            // SAFETY: SSE2 is always available on x86_64.
            unsafe {
                Self(_mm_sub_pd(self.0, _mm_mul_pd(a.0, b.0)))
            }
        }
    }

    pub(crate) fn has_avx2_fma() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    /// The scalar kernel compiled with fused multiply-add.
    ///
    /// # Safety
    /// The processor must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn scalar_avx2_fma(
        sections: &[Section],
        gains: &[f64],
        head: &mut [f64],
        src: Option<&[f64]>,
        body: &mut [f64],
        tail: &mut [f64],
    ) {
        run_all::<Scalar<true>>(sections, gains, head, src, body, tail)
    }

    /// The four-lane kernel. A module of its own so that nothing else can reach `Avx4`.
    mod avx {
        use super::super::{Lane, Section, run_all};
        use std::arch::x86_64::*;

        /// Four signals in one AVX vector with fused multiply-add.
        ///
        /// Its methods run AVX and FMA instructions without a check of their own. That is sound
        /// because the type cannot be named outside this module, and the only code in it that
        /// uses the type is [`lanes4_avx2_fma`], an `unsafe fn` compiled with both features.
        #[derive(Copy, Clone)]
        struct Avx4(__m256d);

        impl Lane for Avx4 {
            const N: usize = 4;

            #[inline(always)]
            fn splat(v: f64) -> Self {
                // SAFETY: see the type; AVX is available.
                unsafe { Self(_mm256_set1_pd(v)) }
            }

            #[inline(always)]
            fn load(s: &[f64]) -> Self {
                assert!(s.len() >= 4);
                // SAFETY: AVX is available and four values are readable, checked above.
                unsafe { Self(_mm256_loadu_pd(s.as_ptr())) }
            }

            #[inline(always)]
            fn store(self, s: &mut [f64]) {
                assert!(s.len() >= 4);
                // SAFETY: AVX is available and four values are writable, checked above.
                unsafe { _mm256_storeu_pd(s.as_mut_ptr(), self.0) }
            }

            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                // SAFETY: see the type; AVX is available.
                unsafe { Self(_mm256_mul_pd(self.0, o.0)) }
            }

            #[inline(always)]
            fn mla(self, a: Self, b: Self) -> Self {
                // SAFETY: see the type; FMA is available.
                unsafe { Self(_mm256_fmadd_pd(a.0, b.0, self.0)) }
            }

            #[inline(always)]
            fn mls(self, a: Self, b: Self) -> Self {
                // SAFETY: see the type; FMA is available.
                unsafe { Self(_mm256_fnmadd_pd(a.0, b.0, self.0)) }
            }
        }

        /// Four interleaved signals.
        ///
        /// # Safety
        /// The processor must support AVX2 and FMA.
        #[target_feature(enable = "avx2,fma")]
        pub(in crate::kernel) unsafe fn lanes4_avx2_fma(
            sections: &[Section],
            gains: &[f64],
            head: &mut [f64],
            body: &mut [f64],
            tail: &mut [f64],
        ) {
            run_all::<Avx4>(sections, gains, head, None, body, tail)
        }
    }
    pub(super) use avx::lanes4_avx2_fma;
}

/// Forward-backward filtering of one signal. See [`run_all`] for the buffers.
pub(crate) fn run_scalar(
    sections: &[Section],
    gains: &[f64],
    head: &mut [f64],
    src: Option<&[f64]>,
    body: &mut [f64],
    tail: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if !STATIC_FMA && x86::has_avx2_fma() {
            // SAFETY: AVX2 and FMA were detected just above.
            unsafe { x86::scalar_avx2_fma(sections, gains, head, src, body, tail) };
            return;
        }
    }
    run_all::<Scalar<{ STATIC_FMA }>>(sections, gains, head, src, body, tail)
}

/// How many signals to interleave when `left` signals of equal length are waiting:
/// 1 means "filter the next one alone with [`run_scalar`]", otherwise the lane count to pass
/// to [`run_lanes`] (unused lanes are filled with zeros).
pub(crate) fn pick_lanes(left: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        match left {
            0 | 1 => 1,
            2 => 2,
            _ => 4,
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if left < 2 {
            1
        } else if x86::has_avx2_fma() {
            4
        } else {
            2
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = left;
        1
    }
}

/// Forward-backward filtering of `lanes` interleaved signals, in place. `lanes` must come from
/// [`pick_lanes`]. Every lane gets exactly the operations of [`run_scalar`], so the result
/// does not depend on how signals are grouped.
pub(crate) fn run_lanes(
    lanes: usize,
    sections: &[Section],
    gains: &[f64],
    head: &mut [f64],
    body: &mut [f64],
    tail: &mut [f64],
) {
    #[cfg(target_arch = "aarch64")]
    {
        match lanes {
            2 => run_all::<neon::Neon2>(sections, gains, head, None, body, tail),
            4 => run_all::<neon::Pair<neon::Neon2>>(sections, gains, head, None, body, tail),
            _ => unreachable!("lane count not offered by pick_lanes"),
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        match lanes {
            2 => run_all::<x86::Sse2>(sections, gains, head, None, body, tail),
            4 => {
                assert!(x86::has_avx2_fma());
                // SAFETY: AVX2 and FMA were detected just above.
                unsafe { x86::lanes4_avx2_fma(sections, gains, head, body, tail) }
            }
            _ => unreachable!("lane count not offered by pick_lanes"),
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (lanes, sections, gains, head, body, tail);
        unreachable!("no vector kernel on this target");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECTIONS: [Section; 5] = [
        [0.3, 0.2, 0.1, -1.2, 0.5],
        [0.5, -0.4, 0.2, -0.9, 0.4],
        [1.0, 2.0, 1.0, 0.1, 0.3],
        [0.7, 0.0, -0.7, -1.5, 0.7],
        [0.2, 0.2, 0.0, -0.6, 0.0],
    ];

    fn gains(sections: &[Section]) -> Vec<f64> {
        let mut g = vec![1.0];
        for &[b0, b1, b2, a1, a2] in sections {
            g.push(g[g.len() - 1] * (b0 + b1 + b2) / (1.0 + a1 + a2));
        }
        g
    }

    /// `lanes` signals of `n` samples, interleaved, with a different signal in every lane.
    fn interleaved(n: usize, lanes: usize) -> Vec<f64> {
        (0..n * lanes)
            .map(|i| {
                let (t, lane) = ((i / lanes) as f64, (i % lanes) as f64);
                2.0 + lane + (t * (0.05 + 0.02 * lane)).sin() + 0.1 * (t * 1.7).cos()
            })
            .collect()
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn lane(buf: &[f64], lane: usize, lanes: usize) -> Vec<f64> {
        buf[lane..].iter().step_by(lanes).copied().collect()
    }

    /// Runs `V` on interleaved signals and `S` on each of them alone; both must agree exactly.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn vector_equals_scalar<V: Lane, S: Lane>(n_sections: usize) {
        assert_eq!(S::N, 1);
        let sections = &SECTIONS[..n_sections];
        let g = gains(sections);
        let (edge, n) = (7, 61);
        let mut head = interleaved(edge, V::N);
        let mut body = interleaved(n, V::N);
        let mut tail = interleaved(edge, V::N);
        let (h0, b0, t0) = (head.clone(), body.clone(), tail.clone());
        run_all::<V>(sections, &g, &mut head, None, &mut body, &mut tail);
        for l in 0..V::N {
            let (mut h, mut b, mut t) =
                (lane(&h0, l, V::N), lane(&b0, l, V::N), lane(&t0, l, V::N));
            run_all::<S>(sections, &g, &mut h, None, &mut b, &mut t);
            assert_eq!(lane(&body, l, V::N), b, "{n_sections} sections, lane {l}");
            // out of place gives the same as in place
            let src = lane(&b0, l, V::N);
            let (mut h, mut t) = (lane(&h0, l, V::N), lane(&t0, l, V::N));
            let mut out = vec![0.0; n];
            run_all::<S>(sections, &g, &mut h, Some(&src), &mut out, &mut t);
            assert_eq!(out, b);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_lanes_equal_scalar() {
        for n in 1..=5 {
            vector_equals_scalar::<neon::Neon2, Scalar<true>>(n);
            vector_equals_scalar::<neon::Pair<neon::Neon2>, Scalar<true>>(n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse2_lanes_equal_scalar() {
        for n in 1..=5 {
            vector_equals_scalar::<x86::Sse2, Scalar<{ STATIC_FMA }>>(n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_lanes_equal_fma_scalar_when_available() {
        if !x86::has_avx2_fma() {
            return;
        }
        for n in 1..=5 {
            let sections = &SECTIONS[..n];
            let g = gains(sections);
            let (edge, len) = (7, 61);
            let mut head = interleaved(edge, 4);
            let mut body = interleaved(len, 4);
            let mut tail = interleaved(edge, 4);
            let (h0, b0, t0) = (head.clone(), body.clone(), tail.clone());
            run_lanes(4, sections, &g, &mut head, &mut body, &mut tail);
            for l in 0..4 {
                let (mut h, mut b, mut t) = (lane(&h0, l, 4), lane(&b0, l, 4), lane(&t0, l, 4));
                // SAFETY: AVX2 and FMA were detected above.
                unsafe { x86::scalar_avx2_fma(sections, &g, &mut h, None, &mut b, &mut t) };
                assert_eq!(lane(&body, l, 4), b, "{n} sections, lane {l}");
            }
        }
    }

    #[test]
    fn fused_and_plain_arithmetic_agree_closely() {
        for n in 1..=5 {
            let sections = &SECTIONS[..n];
            let g = gains(sections);
            let run = |fma: bool| {
                let (mut h, mut b, mut t) =
                    (interleaved(7, 1), interleaved(61, 1), interleaved(7, 1));
                if fma {
                    run_all::<Scalar<true>>(sections, &g, &mut h, None, &mut b, &mut t);
                } else {
                    run_all::<Scalar<false>>(sections, &g, &mut h, None, &mut b, &mut t);
                }
                b
            };
            let (fused, plain) = (run(true), run(false));
            let scale = plain.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (p, q) in fused.iter().zip(plain.iter()) {
                assert!((p - q).abs() <= 1e-12 * scale, "{n} sections: {p} vs {q}");
            }
        }
    }
}

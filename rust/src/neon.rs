//! AArch64 NEON. Callers dispatch only when NEON is enabled for the target.
//! All vector loads use complete chunks, with ordinary slices for the tails.
use std::arch::aarch64::*;

#[inline]
pub fn bits(x: &[u64], y: &[u64]) -> u32 {
    // Give the compiler constant bounds for the SES screen and full code.
    if x.len() == 6 && y.len() == 6 {
        return short_bits(&x[..6], &y[..6]);
    }
    if x.len() == 9 && y.len() == 9 {
        return short_bits(&x[..8], &y[..8]) + (x[8] ^ y[8]).count_ones();
    }
    let mut sum = 0;
    for (a, b) in x.chunks(62).zip(y.chunks(62)) {
        let (pairs, tail) = a.as_chunks::<2>();
        let (other, rest) = b.as_chunks::<2>();
        sum += short_bits(pairs.as_flattened(), other.as_flattened());
        if let ([p], [q]) = (tail, rest) {
            sum += (p ^ q).count_ones();
        }
    }
    sum
}

#[inline(always)]
fn short_bits(x: &[u64], y: &[u64]) -> u32 {
    let (pairs, _) = x.as_chunks::<2>();
    let (other, _) = y.as_chunks::<2>();
    // SAFETY: arrays have two u64 elements. Each byte lane can hold 31 * 8.
    unsafe {
        let mut acc = vdupq_n_u8(0);
        for (p, q) in pairs.iter().zip(other) {
            let d = veorq_u64(vld1q_u64(p.as_ptr()), vld1q_u64(q.as_ptr()));
            acc = vaddq_u8(acc, vcntq_u8(vreinterpretq_u8_u64(d)));
        }
        u32::from(vaddlvq_u8(acc))
    }
}

#[inline]
pub fn quantized(x: &[u8], y: &[u8]) -> u32 {
    if x.len() == 96 && y.len() == 96 {
        squares(&x[..96], &y[..96])
    } else {
        squares(x, y)
    }
}

#[inline(always)]
fn squares(x: &[u8], y: &[u8]) -> u32 {
    let (xs, tx) = x.as_chunks::<16>();
    let (ys, ty) = y.as_chunks::<16>();
    // SAFETY: both loads read exactly 16 bytes. Widen each square before summing.
    let mut sum = unsafe {
        let mut acc = vdupq_n_u32(0);
        for (a, b) in xs.iter().zip(ys) {
            let d = vabdq_u8(vld1q_u8(a.as_ptr()), vld1q_u8(b.as_ptr()));
            let lo = vget_low_u8(d);
            let hi = vget_high_u8(d);
            acc = vpadalq_u16(acc, vmull_u8(lo, lo));
            acc = vpadalq_u16(acc, vmull_u8(hi, hi));
        }
        vaddvq_u32(acc)
    };
    for (&a, &b) in tx.iter().zip(ty) {
        sum += u32::from(a.abs_diff(b)).pow(2);
    }
    sum
}

#[inline]
pub fn l2(x: &[f64], y: &[f64]) -> f64 {
    let (xs, tx) = x.as_chunks::<8>();
    let (ys, ty) = y.as_chunks::<8>();
    let mut lanes = [0.; 8];
    // SAFETY: four disjoint pairs in each eight-element array. Keep the
    // portable reduction order and avoid fused multiply-add rounding changes.
    unsafe {
        let mut acc = [vdupq_n_f64(0.); 4];
        for (a, b) in xs.iter().zip(ys) {
            for (i, s) in acc.iter_mut().enumerate() {
                let d = vsubq_f64(
                    vld1q_f64(a.as_ptr().add(2 * i)),
                    vld1q_f64(b.as_ptr().add(2 * i)),
                );
                *s = vaddq_f64(*s, vmulq_f64(d, d));
            }
        }
        for (i, s) in acc.iter().enumerate() {
            vst1q_f64(lanes.as_mut_ptr().add(2 * i), *s);
        }
    }
    let mut sum = lanes.into_iter().sum::<f64>();
    for (a, b) in tx.iter().zip(ty) {
        sum += (a - b) * (a - b);
    }
    sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::Metric;

    #[test]
    fn vector_and_portable_metrics_agree() {
        for n in [1, 2, 5, 6, 7, 8, 9, 15, 16, 17, 62, 63, 96, 127, 600, 601] {
            let a: Vec<_> = (0..n).map(|i| (i * 17) as f64 / 23.).collect();
            let b: Vec<_> = (0..n).map(|i| (i * 13) as f64 / 31.).collect();
            assert_eq!(l2(&a, &b), f64::distance(&a, &b, false));
            let a = vec![u64::MAX; n];
            let b = vec![0; n];
            assert_eq!(bits(&a, &b), 64 * n as u32);
            let a: Vec<_> = (0..n).map(|i| (i * 157) as u8).collect();
            let b: Vec<_> = (0..n).map(|i| (i * 83) as u8).collect();
            assert_eq!(quantized(&a, &b), f64::screen(&a, &b, false));
        }
        assert_eq!(quantized(&[255; 32768], &[0; 32768]), 32768 * 255 * 255);
    }
}

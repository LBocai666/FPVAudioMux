//! Pure-Rust DSP primitives shared by alignment and v4.5 physical audio synthesis:
//! - Linear interpolation & edge/zero-padded smoothing
//! - Kaiser-windowed sinc zero-phase anti-aliased resampling
//! - Asymmetric envelope smoothing & FFT bandpass RMS
//! - Generalized 1D/ND unmasked & pause-gap-masked FFT cross-correlation
//! - Proper orthogonal (`det = +1`) Procrustes SVD rotation fitting (`O4 -> body`)

use std::f64::consts::PI;

use nalgebra::{Matrix3, Vector3};
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

/// Linear interpolation matching `numpy.interp` (clamped at boundaries).
pub fn interp_1d(t_dst: &[f64], t_src: &[f64], y_src: &[f64]) -> Vec<f64> {
    let n_dst = t_dst.len();
    let mut out = Vec::with_capacity(n_dst);
    if t_src.is_empty() || y_src.is_empty() {
        return vec![0.0; n_dst];
    }
    if t_src.len() == 1 {
        return vec![y_src[0]; n_dst];
    }
    let last = t_src.len() - 1;
    // Check if t_dst is monotonic non-decreasing for O(N+M) scan; otherwise binary search
    let mut j = 0usize;
    let mut prev_tq = f64::NEG_INFINITY;
    let mut mono = true;
    for &tq in t_dst {
        if tq < prev_tq {
            mono = false;
            break;
        }
        prev_tq = tq;
    }

    if mono {
        for &tq in t_dst {
            if tq <= t_src[0] {
                out.push(y_src[0]);
            } else if tq >= t_src[last] {
                out.push(y_src[last]);
            } else {
                while j + 1 < last && t_src[j + 1] < tq {
                    j += 1;
                }
                let dt = t_src[j + 1] - t_src[j];
                let frac = if dt > 0.0 { (tq - t_src[j]) / dt } else { 0.0 };
                out.push(y_src[j] + (y_src[j + 1] - y_src[j]) * frac);
            }
        }
    } else {
        for &tq in t_dst {
            if tq <= t_src[0] {
                out.push(y_src[0]);
            } else if tq >= t_src[last] {
                out.push(y_src[last]);
            } else {
                let idx = t_src.partition_point(|&t| t <= tq);
                let hi = idx.min(last);
                let lo = hi.saturating_sub(1);
                let dt = t_src[hi] - t_src[lo];
                let frac = if dt > 0.0 { (tq - t_src[lo]) / dt } else { 0.0 };
                out.push(y_src[lo] + (y_src[hi] - y_src[lo]) * frac);
            }
        }
    }
    out
}

pub fn interp_nd<const C: usize>(
    t_dst: &[f64],
    t_src: &[f64],
    y_src: &[[f64; C]],
) -> Vec<[f64; C]> {
    let mut out = vec![[0.0; C]; t_dst.len()];
    if t_src.is_empty() || y_src.is_empty() || t_dst.is_empty() {
        return out;
    }
    let mut col_src = vec![0.0; y_src.len()];
    for c in 0..C {
        for (i, row) in y_src.iter().enumerate() {
            col_src[i] = row[c];
        }
        let col_dst = interp_1d(t_dst, t_src, &col_src);
        for (i, &v) in col_dst.iter().enumerate() {
            out[i][c] = v;
        }
    }
    out
}

/// Edge-padded boxcar moving average matching `_smooth_1d` in Python.
pub fn smooth_1d(x: &[f64], win_samples: usize) -> Vec<f64> {
    let w = win_samples.max(1);
    let n = x.len();
    if w <= 1 || n < w {
        return x.to_vec();
    }
    let pad_l = w / 2;
    let pad_r = w - 1 - pad_l;
    let mut xp = Vec::with_capacity(n + pad_l + pad_r);
    xp.resize(pad_l, x[0]);
    xp.extend_from_slice(x);
    xp.resize(n + pad_l + pad_r, x[n - 1]);

    // Prefix sum for O(N) exact moving average
    let mut out = Vec::with_capacity(n);
    let mut acc: f64 = xp[..w].iter().sum();
    let inv_w = 1.0 / w as f64;
    out.push(acc * inv_w);
    for i in 1..n {
        acc += xp[i + w - 1] - xp[i - 1];
        out.push(acc * inv_w);
    }
    out
}

/// Zero-padded boxcar moving average matching `_smooth3` (`np.convolve(..., mode='same')`).
pub fn smooth_3d_same(arr: &[[f64; 3]], win: usize) -> Vec<[f64; 3]> {
    let w = win.max(1);
    let n = arr.len();
    if w <= 1 || n == 0 {
        return arr.to_vec();
    }
    let half = w / 2;
    let inv_w = 1.0 / w as f64;
    let mut out = vec![[0.0; 3]; n];
    for c in 0..3 {
        let mut prefix = vec![0.0; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + arr[i][c];
        }
        for (i, slot) in out.iter_mut().enumerate() {
            let lo = i.saturating_sub(half);
            let hi = (i + w - half).min(n);
            slot[c] = (prefix[hi] - prefix[lo]) * inv_w;
        }
    }
    out
}

/// Modified Bessel function of the first kind `I_0(x)` for Kaiser window.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=40 {
        term *= half_x_sq / ((k * k) as f64);
        sum += term;
        if term <= 1e-16 * sum {
            break;
        }
    }
    sum
}

pub fn kaiser_window(len: usize, beta: f64) -> Vec<f64> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = bessel_i0(beta);
    let m = (len - 1) as f64;
    (0..len)
        .map(|n| {
            let r = 2.0 * (n as f64) / m - 1.0;
            let arg = beta * (1.0 - r * r).max(0.0).sqrt();
            bessel_i0(arg) / denom
        })
        .collect()
}

/// Apply symmetric odd-length FIR filter `h` to 1D array `x` with exact zero phase (edge-padded).
pub fn fft_zero_phase_fir_1d(x: &[f64], h: &[f64]) -> Vec<f64> {
    let n = x.len();
    let m = h.len();
    if n <= 1 || m <= 1 {
        return x.to_vec();
    }
    let half = m / 2;
    let mut xp = Vec::with_capacity(n + 2 * half);
    xp.resize(half, x[0]);
    xp.extend_from_slice(x);
    xp.resize(n + 2 * half, x[n - 1]);

    if n <= 2048 || m <= 33 {
        let mut out = vec![0.0; n];
        for i in 0..n {
            let mut acc = 0.0;
            for k in 0..m {
                acc += xp[i + k] * h[m - 1 - k];
            }
            out[i] = acc;
        }
        return out;
    }

    let conv_len = xp.len() + m - 1;
    let nfft = conv_len.next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let mut x_buf = vec![0.0; nfft];
    x_buf[..xp.len()].copy_from_slice(&xp);
    let mut h_buf = vec![0.0; nfft];
    h_buf[..m].copy_from_slice(h);

    let mut x_spec = r2c.make_output_vec();
    let mut h_spec = r2c.make_output_vec();
    r2c.process(&mut x_buf, &mut x_spec).expect("fft forward");
    r2c.process(&mut h_buf, &mut h_spec).expect("fft forward");

    let inv_n = 1.0 / nfft as f64;
    for (xs, hs) in x_spec.iter_mut().zip(h_spec.iter()) {
        *xs = (*xs * *hs) * inv_n;
    }
    let mut y_buf = c2r.make_output_vec();
    c2r.process(&mut x_spec, &mut y_buf).expect("fft inverse");
    y_buf[m - 1..m - 1 + n].to_vec()
}

fn median_pos_dt(t_s: &[f64]) -> f64 {
    let mut valid_dts = Vec::new();
    let mut all_pos = Vec::new();
    for w in t_s.windows(2) {
        let dt = w[1] - w[0];
        if dt > 0.0 {
            all_pos.push(dt);
            if dt > 1e-6 && dt < 0.05 {
                valid_dts.push(dt);
            }
        }
    }
    let src = if !valid_dts.is_empty() {
        &mut valid_dts
    } else {
        &mut all_pos
    };
    if src.is_empty() {
        return 0.0;
    }
    src.sort_by(|a, b| a.total_cmp(b));
    let mid = src.len() / 2;
    if src.len() % 2 == 1 {
        src[mid]
    } else {
        0.5 * (src[mid - 1] + src[mid])
    }
}

fn build_kaiser_sinc_lpf(fc: f64, fs_work: f64, k_len: usize) -> Vec<f64> {
    let win = kaiser_window(k_len, 8.0);
    let half = 0.5 * (k_len - 1) as f64;
    let norm_fc = 2.0 * fc / fs_work;
    let mut h = Vec::with_capacity(k_len);
    let mut sum = 0.0;
    for (idx, &w) in win.iter().enumerate() {
        let n = idx as f64 - half;
        let x = norm_fc * n;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        let v = norm_fc * sinc * w;
        h.push(v);
        sum += v;
    }
    if sum.abs() > 1e-12 {
        for v in &mut h {
            *v /= sum;
        }
    }
    h
}

/// Zero-phase anti-aliased resampling matching `resample_antialiased` in Python.
pub fn resample_antialiased_1d(
    t_src: &[f64],
    y_src: &[f64],
    t_dst: &[f64],
    fs_dst: f64,
    cutoff_hz: Option<f64>,
    taps: Option<usize>,
) -> Vec<f64> {
    if t_src.len() < 4 || t_dst.is_empty() {
        return interp_1d(t_dst, t_src, y_src);
    }
    let med_dt = median_pos_dt(t_src);
    let fs_src = if med_dt > 1e-6 { 1.0 / med_dt } else { fs_dst };
    let fc = cutoff_hz.filter(|&c| c > 0.0).unwrap_or(0.43 * fs_dst);
    if fs_src <= (fs_dst * 1.15).max(fc * 2.15) {
        return interp_1d(t_dst, t_src, y_src);
    }

    let fs_work = fs_src.max(fs_dst * 2.0).min(2500.0);
    let k_len = match taps {
        Some(t) => (t | 1).max(31),
        None => {
            let auto = ((5.5 * fs_work / fc.max(10.0)).round() as usize) | 1;
            auto.clamp(129, 513)
        }
    };

    let pad_s = ((k_len as f64 / fs_work) * 1.5).max(0.20);
    let t_d_min = t_dst.iter().copied().fold(f64::INFINITY, f64::min);
    let t_d_max = t_dst.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let t_lo = t_src[0].max(t_d_min - pad_s);
    let t_hi = t_src[t_src.len() - 1].min(t_d_max + pad_s);
    if t_hi <= t_lo + 4.0 / fs_work {
        return interp_1d(t_dst, t_src, y_src);
    }

    let i0 = t_src.partition_point(|&t| t < t_lo).saturating_sub(2);
    let i1 = (t_src.partition_point(|&t| t <= t_hi) + 2).min(t_src.len());
    let t_sub = &t_src[i0..i1];
    let y_sub = &y_src[i0..i1];

    let dt_work = 1.0 / fs_work;
    let n_uni = (((t_hi - t_lo) * fs_work).floor() as usize) + 1;
    let t_uni: Vec<f64> = (0..n_uni).map(|k| t_lo + k as f64 * dt_work).collect();
    let h = build_kaiser_sinc_lpf(fc, fs_work, k_len);

    let u = interp_1d(&t_uni, t_sub, y_sub);
    let u_filt = fft_zero_phase_fir_1d(&u, &h);
    interp_1d(t_dst, &t_uni, &u_filt)
}

pub fn resample_antialiased_3d(
    t_src: &[f64],
    y_src: &[[f64; 3]],
    t_dst: &[f64],
    fs_dst: f64,
    cutoff_hz: Option<f64>,
    taps: Option<usize>,
) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0; 3]; t_dst.len()];
    if t_src.is_empty() || y_src.is_empty() || t_dst.is_empty() {
        return out;
    }
    let mut col = vec![0.0; y_src.len()];
    for c in 0..3 {
        for (i, row) in y_src.iter().enumerate() {
            col[i] = row[c];
        }
        let res = resample_antialiased_1d(t_src, &col, t_dst, fs_dst, cutoff_hz, taps);
        for (i, &v) in res.iter().enumerate() {
            out[i][c] = v;
        }
    }
    out
}

pub fn asymmetric_smooth_1d(x: &[f64], fs: f64, tau_up: f64, tau_down: f64) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let a_up = 1.0 - (-1.0 / (tau_up * fs).max(1e-4)).exp();
    let a_dn = 1.0 - (-1.0 / (tau_down * fs).max(1e-4)).exp();
    let mut out = Vec::with_capacity(x.len());
    let mut y = x[0];
    out.push(y);
    for &v in &x[1..] {
        let a = if v > y { a_up } else { a_dn };
        y += a * (v - y);
        out.push(y);
    }
    out
}

pub fn asymmetric_smooth_nd<const C: usize>(
    x: &[[f64; C]],
    fs: f64,
    tau_up: f64,
    tau_down: f64,
) -> Vec<[f64; C]> {
    if x.is_empty() {
        return Vec::new();
    }
    let a_up = 1.0 - (-1.0 / (tau_up * fs).max(1e-4)).exp();
    let a_dn = 1.0 - (-1.0 / (tau_down * fs).max(1e-4)).exp();
    let mut out = Vec::with_capacity(x.len());
    let mut y = x[0];
    out.push(y);
    for row in &x[1..] {
        for c in 0..C {
            let v = row[c];
            let a = if v > y[c] { a_up } else { a_dn };
            y[c] += a * (v - y[c]);
        }
        out.push(y);
    }
    out
}

pub fn bandpass_rms_ctrl_cols(
    cols: &[Vec<f64>],
    fs: f64,
    f_lo: f64,
    f_hi: f64,
    env_win_s: f64,
) -> Vec<f64> {
    if cols.is_empty() {
        return Vec::new();
    }
    let n = cols[0].len();
    if n < 16 {
        return vec![0.0; n];
    }
    let nfft = n.next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);
    let n_bins = nfft / 2 + 1;
    let df = fs / nfft as f64;
    let inv_n = 1.0 / nfft as f64;

    let mut energy = vec![0.0; n];
    let mut in_buf = vec![0.0; nfft];
    let mut spec = r2c.make_output_vec();
    let mut out_buf = c2r.make_output_vec();

    for col in cols {
        let mean = col.iter().sum::<f64>() / n as f64;
        in_buf.fill(0.0);
        for i in 0..n {
            in_buf[i] = col[i] - mean;
        }
        r2c.process(&mut in_buf, &mut spec).expect("fft forward");
        for (k, bin) in spec.iter_mut().enumerate().take(n_bins) {
            let f = k as f64 * df;
            if f >= f_lo && f <= f_hi {
                *bin *= inv_n;
            } else {
                *bin = Complex::new(0.0, 0.0);
            }
        }
        c2r.process(&mut spec, &mut out_buf).expect("fft inverse");
        for i in 0..n {
            energy[i] += out_buf[i] * out_buf[i];
        }
    }

    let inv_c = 1.0 / cols.len() as f64;
    for e in &mut energy {
        *e *= inv_c;
    }
    let sm = smooth_1d(&energy, (env_win_s * fs).round().max(1.0) as usize);
    sm.into_iter().map(|v| v.max(0.0).sqrt()).collect()
}

/// Finite-difference gradient matching `numpy.gradient(x, dt)` (2nd-order interior, 1st-order edges).
pub fn gradient_1d(x: &[f64], dt: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    let mut out = vec![0.0; n];
    out[0] = (x[1] - x[0]) / dt;
    let two_dt = 2.0 * dt;
    for i in 1..n - 1 {
        out[i] = (x[i + 1] - x[i - 1]) / two_dt;
    }
    out[n - 1] = (x[n - 1] - x[n - 2]) / dt;
    out
}

pub fn valid_log_intervals(log_dur_s: f64, gap_intervals: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let dur = log_dur_s.max(0.0);
    if dur <= 0.0 {
        return Vec::new();
    }
    if gap_intervals.is_empty() {
        return vec![(0.0, dur)];
    }
    let mut clamped: Vec<(f64, f64)> = gap_intervals
        .iter()
        .filter(|&&(gs, ge)| ge - gs > 0.15)
        .map(|&(gs, ge)| (gs.max(0.0), ge.min(dur)))
        .filter(|&(gs, ge)| ge > gs)
        .collect();
    clamped.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (gs, ge) in clamped {
        if let Some(last) = merged.last_mut()
            && gs <= last.1
        {
            last.1 = last.1.max(ge);
        } else {
            merged.push((gs, ge));
        }
    }

    let mut valid = Vec::new();
    let mut cur = 0.0;
    for (gs, ge) in merged {
        if gs > cur {
            valid.push((cur, gs));
        }
        cur = cur.max(ge);
    }
    if cur < dur {
        valid.push((cur, dur));
    }
    valid
}

pub fn compute_valid_coverage_s(
    offset_s: f64,
    target_dur_s: f64,
    log_dur_s: f64,
    gap_intervals: &[(f64, f64)],
) -> f64 {
    let w0 = offset_s;
    let w1 = offset_s + target_dur_s.max(0.0);
    let mut total = 0.0;
    for (a, b) in valid_log_intervals(log_dur_s, gap_intervals) {
        let lo = w0.max(a);
        let hi = w1.min(b);
        if hi > lo {
            total += hi - lo;
        }
    }
    total
}

fn rfft_correlate(
    r2c: &std::sync::Arc<dyn realfft::RealToComplex<f64>>,
    c2r: &std::sync::Arc<dyn realfft::ComplexToReal<f64>>,
    a: &[f64],
    b: &[f64],
    nfft: usize,
) -> Vec<f64> {
    let mut a_buf = vec![0.0; nfft];
    a_buf[..a.len()].copy_from_slice(a);
    let mut b_buf = vec![0.0; nfft];
    b_buf[..b.len()].copy_from_slice(b);
    let mut fa = r2c.make_output_vec();
    let mut fb = r2c.make_output_vec();
    r2c.process(&mut a_buf, &mut fa).expect("fft");
    r2c.process(&mut b_buf, &mut fb).expect("fft");
    let inv_n = 1.0 / nfft as f64;
    for (xa, xb) in fa.iter_mut().zip(fb.iter()) {
        *xa = (xa.conj() * *xb) * inv_n;
    }
    let mut out = c2r.make_output_vec();
    c2r.process(&mut fa, &mut out).expect("ifft");
    out
}

/// Multi-channel FFT cross-correlation finding `tau` so `b(t + tau)` best aligns with `a(t)`.
/// Supports exact masked zero-mean normalized cross-correlation when `mask_b` contains pause gaps.
/// Returns `(tau_s, correlation_r, effective_max_search_s)`.
pub fn fft_xcorr_channels(
    a_cols: &[Vec<f64>],
    b_cols: &[Vec<f64>],
    fs: f64,
    max_lag_s: f64,
    mask_b: Option<&[f64]>,
) -> (f64, f64, f64) {
    let c_cnt = a_cols.len();
    if c_cnt == 0 || b_cols.len() != c_cnt {
        return (0.0, 0.0, 0.0);
    }
    let na = a_cols[0].len();
    let nb = b_cols[0].len();
    let max_k = ((max_lag_s * fs).round() as isize)
        .min(na.max(nb).saturating_sub(10) as isize)
        .max(1);
    let eff_max = max_k as f64 / fs;
    let n_lags = (2 * max_k + 1) as usize;
    let nfft = (na + nb).next_power_of_two();

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let c2r = planner.plan_fft_inverse(nfft);

    let use_mask = mask_b.is_some_and(|m| m.iter().any(|&v| v <= 0.5));
    if !use_mask {
        let mut a0_cols = Vec::with_capacity(c_cnt);
        let mut b0_cols = Vec::with_capacity(c_cnt);
        let mut cc = vec![0.0; nfft];
        for c in 0..c_cnt {
            let ma = a_cols[c].iter().sum::<f64>() / na as f64;
            let mb = b_cols[c].iter().sum::<f64>() / nb as f64;
            let a0: Vec<f64> = a_cols[c].iter().map(|&v| v - ma).collect();
            let b0: Vec<f64> = b_cols[c].iter().map(|&v| v - mb).collect();
            let corr = rfft_correlate(&r2c, &c2r, &a0, &b0, nfft);
            for i in 0..nfft {
                cc[i] += corr[i];
            }
            a0_cols.push(a0);
            b0_cols.push(b0);
        }

        let mut vals = Vec::with_capacity(n_lags);
        let mut bi = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for idx in 0..n_lags {
            let lag = idx as isize - max_k;
            let m_idx = lag.rem_euclid(nfft as isize) as usize;
            let v = cc[m_idx];
            vals.push(v);
            if v > best_v {
                best_v = v;
                bi = idx;
            }
        }
        let bk = bi as isize - max_k;
        let mut sub = 0.0;
        if bi > 0 && bi + 1 < n_lags {
            let (y0, y1, y2) = (vals[bi - 1], vals[bi], vals[bi + 1]);
            let denom = y0 - 2.0 * y1 + y2;
            if denom.abs() > 1e-12 {
                sub = 0.5 * (y0 - y2) / denom;
            }
        }
        let tau = (bk as f64 + sub) / fs;

        // Exact normalized Pearson correlation on overlapping slice
        let (a_start, b_start, len) = if bk >= 0 {
            let k = bk as usize;
            (0, k, na.min(nb.saturating_sub(k)))
        } else {
            let k = (-bk) as usize;
            (k, 0, na.saturating_sub(k).min(nb))
        };
        let r = if len > 10 {
            let mut dot = 0.0;
            let mut na2 = 0.0;
            let mut nb2 = 0.0;
            for c in 0..c_cnt {
                let sa = &a0_cols[c][a_start..a_start + len];
                let sb = &b0_cols[c][b_start..b_start + len];
                let ma = sa.iter().sum::<f64>() / len as f64;
                let mb = sb.iter().sum::<f64>() / len as f64;
                for i in 0..len {
                    let da = sa[i] - ma;
                    let db = sb[i] - mb;
                    dot += da * db;
                    na2 += da * da;
                    nb2 += db * db;
                }
            }
            let denom = na2.sqrt() * nb2.sqrt();
            if denom > 0.0 { dot / denom } else { 0.0 }
        } else {
            0.0
        };
        return (tau, r, eff_max);
    }

    // Masked zero-mean normalized FFT cross-correlation
    let m_raw = mask_b.unwrap();
    let m: Vec<f64> = m_raw
        .iter()
        .map(|&v| if v > 0.5 { 1.0 } else { 0.0 })
        .collect();
    let valid_b_total: f64 = m.iter().sum();
    if valid_b_total < (0.5 * fs).max(20.0) {
        return (0.0, 0.0, eff_max);
    }

    let ones_a = vec![1.0; na];
    let n_eff_full = rfft_correlate(&r2c, &c2r, &ones_a, &m, nfft);
    let idx_mod: Vec<usize> = (0..n_lags)
        .map(|i| (i as isize - max_k).rem_euclid(nfft as isize) as usize)
        .collect();
    let n_eff: Vec<f64> = idx_mod.iter().map(|&mi| n_eff_full[mi]).collect();
    let min_ov = (2.0 * fs).max(0.30 * (na as f64).min(valid_b_total));

    let mut num = vec![0.0; n_lags];
    let mut var_a = vec![0.0; n_lags];
    let mut var_b = vec![0.0; n_lags];

    for c in 0..c_cnt {
        let ac = &a_cols[c];
        let ac2: Vec<f64> = ac.iter().map(|&v| v * v).collect();
        let bc: Vec<f64> = b_cols[c].iter().zip(&m).map(|(&v, &mv)| v * mv).collect();
        let bc2: Vec<f64> = bc.iter().map(|&v| v * v).collect();

        let sab = rfft_correlate(&r2c, &c2r, ac, &bc, nfft);
        let sa = rfft_correlate(&r2c, &c2r, ac, &m, nfft);
        let sb = rfft_correlate(&r2c, &c2r, &ones_a, &bc, nfft);
        let sa2 = rfft_correlate(&r2c, &c2r, &ac2, &m, nfft);
        let sb2 = rfft_correlate(&r2c, &c2r, &ones_a, &bc2, nfft);

        for i in 0..n_lags {
            let mi = idx_mod[i];
            let sn = n_eff[i].max(1.0);
            num[i] += sab[mi] - (sa[mi] * sb[mi]) / sn;
            var_a[i] += (sa2[mi] - (sa[mi] * sa[mi]) / sn).max(0.0);
            var_b[i] += (sb2[mi] - (sb[mi] * sb[mi]) / sn).max(0.0);
        }
    }

    let mut ok_lag = vec![false; n_lags];
    let mut vals = vec![-2.0; n_lags];
    let mut any_ok = false;
    let mut bi = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 0..n_lags {
        if n_eff[i] >= min_ov && var_a[i] > 1e-9 && var_b[i] > 1e-9 {
            ok_lag[i] = true;
            any_ok = true;
            vals[i] = num[i] / (var_a[i] * var_b[i]).max(1e-18).sqrt();
        }
        if vals[i] > best_v {
            best_v = vals[i];
            bi = i;
        }
    }
    if !any_ok {
        return (0.0, 0.0, eff_max);
    }
    let bk = bi as isize - max_k;
    let mut sub = 0.0;
    if bi > 0 && bi + 1 < n_lags && ok_lag[bi - 1] && ok_lag[bi + 1] {
        let (y0, y1, y2) = (vals[bi - 1], vals[bi], vals[bi + 1]);
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-12 {
            sub = 0.5 * (y0 - y2) / denom;
        }
    }
    let tau = (bk as f64 + sub) / fs;

    let (a_start, b_start, len) = if bk >= 0 {
        let k = bk as usize;
        (0, k, na.min(nb.saturating_sub(k)))
    } else {
        let k = (-bk) as usize;
        (k, 0, na.saturating_sub(k).min(nb))
    };
    let valid_cnt = (0..len).filter(|&i| m[b_start + i] > 0.5).count();
    let r = if valid_cnt > 10 {
        let mut dot = 0.0;
        let mut na2 = 0.0;
        let mut nb2 = 0.0;
        for c in 0..c_cnt {
            let mut ma = 0.0;
            let mut mb = 0.0;
            for i in 0..len {
                if m[b_start + i] > 0.5 {
                    ma += a_cols[c][a_start + i];
                    mb += b_cols[c][b_start + i];
                }
            }
            ma /= valid_cnt as f64;
            mb /= valid_cnt as f64;
            for i in 0..len {
                if m[b_start + i] > 0.5 {
                    let da = a_cols[c][a_start + i] - ma;
                    let db = b_cols[c][b_start + i] - mb;
                    dot += da * db;
                    na2 += da * da;
                    nb2 += db * db;
                }
            }
        }
        let denom = na2.sqrt() * nb2.sqrt();
        if denom > 0.0 { dot / denom } else { 0.0 }
    } else {
        0.0
    };
    (tau, r, eff_max)
}

/// Proper 3x3 orthogonal Procrustes SVD (`H = A^T B -> R = U D V^T` with `det(R) = +1`).
fn procrustes_proper_rotation(h: Matrix3<f64>) -> Matrix3<f64> {
    let svd = h.svd(true, true);
    let u = svd.u.unwrap_or_else(Matrix3::identity);
    let vt = svd.v_t.unwrap_or_else(Matrix3::identity);
    let mut d = Matrix3::identity();
    if (u * vt).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    u * d * vt
}

/// Unconstrained Procrustes SVD (`R = U V^T`, allowing reflection if mounted inverted/left-handed,
/// matching `align_bbl_to_o4` Stage 2 in Python).
pub fn svd_procrustes_rotation(a: &[[f64; 3]], b: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len());
    if n < 3 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let mut ma = [0.0; 3];
    let mut mb = [0.0; 3];
    for i in 0..n {
        for c in 0..3 {
            ma[c] += a[i][c];
            mb[c] += b[i][c];
        }
    }
    for c in 0..3 {
        ma[c] /= n as f64;
        mb[c] /= n as f64;
    }
    let mut h = Matrix3::<f64>::zeros();
    for i in 0..n {
        let va = Vector3::new(a[i][0] - ma[0], a[i][1] - ma[1], a[i][2] - ma[2]);
        let vb = Vector3::new(b[i][0] - mb[0], b[i][1] - mb[1], b[i][2] - mb[2]);
        h += va * vb.transpose();
    }
    let svd = h.svd(true, true);
    let u = svd.u.unwrap_or_else(Matrix3::identity);
    let vt = svd.v_t.unwrap_or_else(Matrix3::identity);
    let r = u * vt;
    [
        [r[(0, 0)], r[(0, 1)], r[(0, 2)]],
        [r[(1, 0)], r[(1, 1)], r[(1, 2)]],
        [r[(2, 0)], r[(2, 1)], r[(2, 2)]],
    ]
}

/// Solve `min_M ||A0 M - B0||_F` for 3-column matrices using SVD pseudoinverse of `A0^T A0`.
pub fn lstsq_3x3(a: &[[f64; 3]], b: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let n = a.len().min(b.len());
    if n < 3 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let mut ma = [0.0; 3];
    let mut mb = [0.0; 3];
    for i in 0..n {
        for c in 0..3 {
            ma[c] += a[i][c];
            mb[c] += b[i][c];
        }
    }
    for c in 0..3 {
        ma[c] /= n as f64;
        mb[c] /= n as f64;
    }
    let mut ata = Matrix3::<f64>::zeros();
    let mut atb = Matrix3::<f64>::zeros();
    for i in 0..n {
        let va = Vector3::new(a[i][0] - ma[0], a[i][1] - ma[1], a[i][2] - ma[2]);
        let vb = Vector3::new(b[i][0] - mb[0], b[i][1] - mb[1], b[i][2] - mb[2]);
        ata += va * va.transpose();
        atb += va * vb.transpose();
    }
    let svd = ata.svd(true, true);
    let pinv = svd
        .pseudo_inverse(1e-12)
        .unwrap_or_else(|_| Matrix3::identity());
    let m = pinv * atb;
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

/// Multiply row vector `[x, y, z]` by 3x3 matrix `R` (`v @ R`).
#[inline]
pub fn mat_mul_row(v: [f64; 3], m: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
        v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
        v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ]
}

/// Fit proper 3x3 orthogonal rotation `R` (`det = +1`) mapping O4 IMU frame to
/// Betaflight body frame `[Roll (+right), Pitch (+nose-down), Yaw (+left/CCW)]`:
/// `W_body = W_o4 @ R`.
/// Exact port of `fit_o4_to_body_rotation` in `audio_synth.py`.
pub fn fit_o4_to_body_rotation(
    w_o4: &[[f64; 3]],
    ref_body: &[[f64; 3]],
    normalize_axes: bool,
) -> ([[f64; 3]; 3], f64) {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let n = w_o4.len();
    if n != ref_body.len() || n < 40 {
        return (eye, 0.0);
    }

    let mut ma = [0.0; 3];
    let mut mb = [0.0; 3];
    for i in 0..n {
        for c in 0..3 {
            ma[c] += w_o4[i][c];
            mb[c] += ref_body[i][c];
        }
    }
    for c in 0..3 {
        ma[c] /= n as f64;
        mb[c] /= n as f64;
    }

    let a0: Vec<[f64; 3]> = w_o4
        .iter()
        .map(|v| [v[0] - ma[0], v[1] - ma[1], v[2] - ma[2]])
        .collect();
    let b0: Vec<[f64; 3]> = ref_body
        .iter()
        .map(|v| [v[0] - mb[0], v[1] - mb[1], v[2] - mb[2]])
        .collect();

    let mut b_std = [0.0; 3];
    for row in &b0 {
        for c in 0..3 {
            b_std[c] += row[c] * row[c];
        }
    }
    for v in &mut b_std {
        *v = (*v / n as f64).sqrt();
    }

    let (a_fit, b_fit, active_axes) = if normalize_axes {
        let a_norm = (a0
            .iter()
            .map(|r| r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
            .sum::<f64>()
            / n as f64)
            .sqrt();
        if a_norm < 1e-6 {
            return (eye, 0.0);
        }
        let max_b = b_std[0].max(b_std[1]).max(b_std[2]);
        let thresh = (0.08 * max_b).max(1e-4);
        let active = [b_std[0] > thresh, b_std[1] > thresh, b_std[2] > thresh];
        if active.iter().filter(|&&f| f).count() < 2 {
            return (eye, 0.0);
        }
        let af: Vec<[f64; 3]> = a0
            .iter()
            .map(|r| [r[0] / a_norm, r[1] / a_norm, r[2] / a_norm])
            .collect();
        let bf: Vec<[f64; 3]> = b0
            .iter()
            .map(|r| {
                [
                    if active[0] { r[0] / b_std[0] } else { 0.0 },
                    if active[1] { r[1] / b_std[1] } else { 0.0 },
                    if active[2] { r[2] / b_std[2] } else { 0.0 },
                ]
            })
            .collect();
        (af, bf, active)
    } else {
        let active = [b_std[0] > 1e-4, b_std[1] > 1e-4, b_std[2] > 1e-4];
        (a0.clone(), b0.clone(), active)
    };

    let mut h = Matrix3::<f64>::zeros();
    for i in 0..n {
        let va = Vector3::new(a_fit[i][0], a_fit[i][1], a_fit[i][2]);
        let vb = Vector3::new(b_fit[i][0], b_fit[i][1], b_fit[i][2]);
        h += va * vb.transpose();
    }
    let mut r_mat = procrustes_proper_rotation(h);

    if normalize_axes {
        for _ in 0..3 {
            let r_arr = [
                [r_mat[(0, 0)], r_mat[(0, 1)], r_mat[(0, 2)]],
                [r_mat[(1, 0)], r_mat[(1, 1)], r_mat[(1, 2)]],
                [r_mat[(2, 0)], r_mat[(2, 1)], r_mat[(2, 2)]],
            ];
            let mut g_c = [0.0; 3];
            for c in 0..3 {
                if !active_axes[c] {
                    continue;
                }
                let mut num = 0.0;
                let mut den = 0.0;
                for i in 0..n {
                    let pred_c = mat_mul_row(a0[i], &r_arr)[c];
                    num += pred_c * b0[i][c];
                    den += b0[i][c] * b0[i][c];
                }
                if den > 1e-12 {
                    g_c[c] = (num / den).max(0.0);
                }
            }
            let mut h2 = Matrix3::<f64>::zeros();
            let mut b_norm2 = 0.0;
            for i in 0..n {
                let va = Vector3::new(a0[i][0], a0[i][1], a0[i][2]);
                let vb = Vector3::new(b0[i][0] * g_c[0], b0[i][1] * g_c[1], b0[i][2] * g_c[2]);
                b_norm2 += vb.norm_squared();
                h2 += va * vb.transpose();
            }
            if b_norm2.sqrt() < 1e-9 {
                break;
            }
            r_mat = procrustes_proper_rotation(h2);
        }
    }

    let r_arr = [
        [r_mat[(0, 0)], r_mat[(0, 1)], r_mat[(0, 2)]],
        [r_mat[(1, 0)], r_mat[(1, 1)], r_mat[(1, 2)]],
        [r_mat[(2, 0)], r_mat[(2, 1)], r_mat[(2, 2)]],
    ];

    let mut corrs = Vec::new();
    for c in 0..3 {
        if !active_axes[c] {
            continue;
        }
        let mut dot = 0.0;
        let mut na2 = 0.0;
        let mut nb2 = 0.0;
        for i in 0..n {
            let ra = mat_mul_row(a0[i], &r_arr)[c];
            let bv = b0[i][c];
            dot += ra * bv;
            na2 += ra * ra;
            nb2 += bv * bv;
        }
        let na = na2.sqrt();
        let nb = nb2.sqrt();
        if na > 1e-9 && nb > 1e-9 {
            corrs.push(dot / (na * nb));
        }
    }
    if corrs.len() < 2 {
        return (eye, 0.0);
    }
    let mean_r = corrs.iter().sum::<f64>() / corrs.len() as f64;
    let min_r = corrs.iter().copied().fold(f64::INFINITY, f64::min);
    if min_r < 0.25 || mean_r < 0.45 {
        return (eye, 0.0);
    }
    let conf = ((mean_r - 0.40) / 0.40).clamp(0.0, 1.0);
    (r_arr, conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antialiased_resampling_rejects_hf_and_has_zero_delay() {
        let t2k: Vec<f64> = (0..8000).map(|i| i as f64 / 2000.0).collect();
        let t250: Vec<f64> = (0..1000).map(|i| i as f64 / 250.0).collect();

        let sig20: Vec<f64> = t2k
            .iter()
            .map(|&t| 100.0 * (2.0 * PI * 20.0 * t).sin())
            .collect();
        let res20 = resample_antialiased_1d(&t2k, &sig20, &t250, 250.0, Some(108.0), None);
        let bp20 = bandpass_rms_ctrl_cols(&[res20], 250.0, 14.0, 95.0, 0.065);
        let rms20 = bp20[40..960].iter().sum::<f64>() / 920.0;

        for hf in [230.0, 270.0, 480.0] {
            let sighf: Vec<f64> = t2k
                .iter()
                .map(|&t| 100.0 * (2.0 * PI * hf * t).sin())
                .collect();
            let reshf = resample_antialiased_1d(&t2k, &sighf, &t250, 250.0, Some(108.0), None);
            let bphf = bandpass_rms_ctrl_cols(&[reshf], 250.0, 14.0, 95.0, 0.065);
            let rmshf = bphf[40..960].iter().sum::<f64>() / 920.0;
            let rej_db = 20.0 * (rmshf.max(1e-12) / rms20).log10();
            assert!(rej_db < -40.0, "hf={hf} rej_db={rej_db}");
        }

        // Zero group delay
        let pulse: Vec<f64> = t2k
            .iter()
            .map(|&t| (-0.5 * ((t - 2.0) / 0.025).powi(2)).exp())
            .collect();
        let t100: Vec<f64> = (0..400).map(|i| i as f64 / 100.0).collect();
        let y100 = resample_antialiased_1d(&t2k, &pulse, &t100, 100.0, Some(40.0), None);
        let peak_idx = y100
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!((t100[peak_idx] - 2.0).abs() <= 0.005);
    }

    #[test]
    fn orthogonal_o4_body_rotation_arbitrary_mount() {
        // Construct known 3D Euler rotation matrix Q (det=+1)
        let (a, b, c) = (0.42f64, -0.35f64, 1.15f64);
        let rx = Matrix3::new(1.0, 0.0, 0.0, 0.0, a.cos(), -a.sin(), 0.0, a.sin(), a.cos());
        let ry = Matrix3::new(b.cos(), 0.0, b.sin(), 0.0, 1.0, 0.0, -b.sin(), 0.0, b.cos());
        let rz = Matrix3::new(c.cos(), -c.sin(), 0.0, c.sin(), c.cos(), 0.0, 0.0, 0.0, 1.0);
        let q = rz * ry * rx;

        let mut wb = Vec::with_capacity(2000);
        let mut wo = Vec::with_capacity(2000);
        let mut sticks = Vec::with_capacity(2000);
        for i in 0..2000 {
            let t = i as f64 * 0.01;
            let v = Vector3::new(
                180.0 * (1.3 * t).sin() + 70.0 * (2.7 * t).cos(),
                140.0 * (0.9 * t + 0.5).sin(),
                110.0 * (0.7 * t + 1.1).cos(),
            );
            let vo = q * v;
            wb.push([v[0], v[1], v[2]]);
            wo.push([vo[0], vo[1], vo[2]]);
            sticks.push([v[0] * 2.4, v[1] * 3.3, v[2] * 4.1]);
        }

        let (r_fit, conf) = fit_o4_to_body_rotation(&wo, &sticks, true);
        assert!(conf > 0.9, "conf={conf}");
        for axis in 0..3 {
            let mut dot = 0.0;
            let mut n1 = 0.0;
            let mut n2 = 0.0;
            for i in 0..wb.len() {
                let rec = mat_mul_row(wo[i], &r_fit)[axis];
                dot += wb[i][axis] * rec;
                n1 += wb[i][axis] * wb[i][axis];
                n2 += rec * rec;
            }
            let r = dot / (n1.sqrt() * n2.sqrt());
            assert!(r > 0.99, "axis={axis} r={r}");
        }
    }
}

use crate::gguf::GgmlType;

/// Converts IEEE 754 binary16 bits to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits & 0x7C00) >> 10;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[derive(Debug, Clone, Default)]
pub struct QuantizedVec {
    pub blocks_scale: Vec<f32>,
    pub qs: Vec<i8>,
    pub blocks_sum: Vec<i32>,
}

impl QuantizedVec {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Pre-quantizes an f32 activation vector into Q8_0 (blocks of 32) once per matmul
/// so matrix-vector dot products run purely with integer multiplies inside inner loops.
pub fn quantize_row_q8_0(x: &[f32], out: &mut QuantizedVec) {
    debug_assert_eq!(x.len() % 32, 0);
    let n_blocks = x.len() / 32;
    out.blocks_scale.resize(n_blocks, 0.0);
    out.qs.resize(x.len(), 0);
    out.blocks_sum.resize(n_blocks, 0);

    for b in 0..n_blocks {
        let chunk = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.blocks_scale[b] = scale;
        let dst = &mut out.qs[b * 32..(b + 1) * 32];
        let mut bsum = 0i32;
        for i in 0..32 {
            let q = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
            dst[i] = q;
            bsum += q as i32;
        }
        out.blocks_sum[b] = bsum;
    }
}

#[inline]
pub fn dequant_row(data: &[u8], row_idx: usize, cols: usize, ty: GgmlType, out: &mut [f32]) {
    let row_bytes = (cols / ty.block_size()) * ty.type_size();
    let row = &data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
    match ty {
        GgmlType::F32 => {
            for (i, chunk) in row.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in row.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dst = &mut out[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    dst[i] = d * ((blk[2 + i] as i8) as f32);
                }
            }
        }
        GgmlType::Q4K => {
            for (b, blk) in row.chunks_exact(144).enumerate() {
                dequant_block_q4_k(blk, &mut out[b * 256..(b + 1) * 256]);
            }
        }
        GgmlType::Q6K => {
            for (b, blk) in row.chunks_exact(210).enumerate() {
                dequant_block_q6_k(blk, &mut out[b * 256..(b + 1) * 256]);
            }
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[inline]
pub fn dequant_block_q4_k(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];

    let mut is = 0usize;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        is += 2;

        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        let dst = &mut out[chunk * 64..(chunk + 1) * 64];
        for l in 0..32 {
            let b = q[l];
            dst[l] = d1 * ((b & 0x0F) as f32) - min1;
            dst[l + 32] = d2 * ((b >> 4) as f32) - min2;
        }
    }
}

#[inline]
pub fn dequant_block_q6_k(blk: &[u8], out: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let scales = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_h = &scales[half * 8..(half + 1) * 8];
        let dst = &mut out[half * 128..(half + 1) * 128];

        for l in 0..32 {
            let is = l >> 4;
            let qh_v = qh_h[l];
            let ql_lo = ql_h[l];
            let ql_hi = ql_h[l + 32];

            let q1 = ((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) as i8 - 32;
            let q2 = ((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) as i8 - 32;
            let q3 = ((ql_lo >> 4) | (((qh_v >> 4) & 0x03) << 4)) as i8 - 32;
            let q4 = ((ql_hi >> 4) | (((qh_v >> 6) & 0x03) << 4)) as i8 - 32;

            dst[l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
            dst[l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
            dst[l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
            dst[l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn dot_q8_0_block_i32(wq: &[u8], xq: &[i8]) -> i32 {
    debug_assert_eq!(wq.len(), 32);
    debug_assert_eq!(xq.len(), 32);
    // Safety: baseline ARMv8.0 NEON is guaranteed on aarch64 and slices are 32 bytes.
    unsafe {
        use std::arch::aarch64::{
            vaddvq_s32, vget_high_s8, vget_low_s8, vld1q_s8, vmull_s8, vpadalq_s16, vpaddlq_s16,
        };
        let w_ptr = wq.as_ptr() as *const i8;
        let x_ptr = xq.as_ptr();
        let w0 = vld1q_s8(w_ptr);
        let x0 = vld1q_s8(x_ptr);
        let w1 = vld1q_s8(w_ptr.add(16));
        let x1 = vld1q_s8(x_ptr.add(16));

        // Widen each 8x8 -> 16-bit product immediately into i32 so even -128 * -128 never overflows i16.
        let acc = vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0)));
        let acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(w0), vget_high_s8(x0)));
        let acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w1), vget_low_s8(x1)));
        let acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(w1), vget_high_s8(x1)));
        vaddvq_s32(acc)
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(crate) fn dot_q8_0_block_i32(wq: &[u8], xq: &[i8]) -> i32 {
    debug_assert_eq!(wq.len(), 32);
    debug_assert_eq!(xq.len(), 32);
    let mut isum = 0i32;
    for i in 0..32 {
        isum += (wq[i] as i8 as i32) * (xq[i] as i32);
    }
    isum
}

#[inline]
fn dot_q8_0_q8_0(w_row: &[u8], x_f32: &[f32], x_q: &QuantizedVec) -> f32 {
    let _ = x_f32;
    let mut sum = 0.0f32;
    for (b, blk) in w_row.chunks_exact(34).enumerate() {
        let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let xs = x_q.blocks_scale[b];
        let wq = &blk[2..34];
        let xq = &x_q.qs[b * 32..(b + 1) * 32];
        let isum = dot_q8_0_block_i32(wq, xq);
        sum += wd * xs * (isum as f32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn dot_q4_k_chunk_i32(q: &[u8], x1: &[i8], x2: &[i8]) -> (i32, i32, i32, i32) {
    debug_assert_eq!(q.len(), 32);
    debug_assert_eq!(x1.len(), 32);
    debug_assert_eq!(x2.len(), 32);
    // Safety: baseline ARMv8.0 NEON is guaranteed on aarch64 and slices are 32 bytes.
    // All 4-bit nibbles (0..=15) fit in signed i8, and each product lies in [-1920, 1905],
    // so immediate widening from i16 -> i32 prevents any i16 overflow even at x = -128.
    unsafe {
        use std::arch::aarch64::{
            vaddvq_s32, vandq_u8, vdupq_n_u8, vget_high_s8, vget_low_s8, vld1q_s8, vld1q_u8,
            vmull_s8, vpadalq_s16, vpaddlq_s16, vpaddlq_s8, vreinterpretq_s8_u8, vshrq_n_u8,
        };
        let mask = vdupq_n_u8(0x0F);
        let q_ptr = q.as_ptr();
        let x1_ptr = x1.as_ptr();
        let x2_ptr = x2.as_ptr();

        let q0 = vld1q_u8(q_ptr);
        let q1 = vld1q_u8(q_ptr.add(16));
        let q0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask));
        let q1_lo = vreinterpretq_s8_u8(vandq_u8(q1, mask));
        let q0_hi = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
        let q1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

        let x1_0 = vld1q_s8(x1_ptr);
        let x1_1 = vld1q_s8(x1_ptr.add(16));
        let x2_0 = vld1q_s8(x2_ptr);
        let x2_1 = vld1q_s8(x2_ptr.add(16));

        let mut acc1 = vpaddlq_s16(vmull_s8(vget_low_s8(q0_lo), vget_low_s8(x1_0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(q0_lo), vget_high_s8(x1_0)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_low_s8(q1_lo), vget_low_s8(x1_1)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(q1_lo), vget_high_s8(x1_1)));

        let mut acc2 = vpaddlq_s16(vmull_s8(vget_low_s8(q0_hi), vget_low_s8(x2_0)));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_high_s8(q0_hi), vget_high_s8(x2_0)));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(q1_hi), vget_low_s8(x2_1)));
        acc2 = vpadalq_s16(acc2, vmull_s8(vget_high_s8(q1_hi), vget_high_s8(x2_1)));

        let sumx1 = vpadalq_s16(vpaddlq_s16(vpaddlq_s8(x1_0)), vpaddlq_s8(x1_1));
        let sumx2 = vpadalq_s16(vpaddlq_s16(vpaddlq_s8(x2_0)), vpaddlq_s8(x2_1));

        (
            vaddvq_s32(acc1),
            vaddvq_s32(sumx1),
            vaddvq_s32(acc2),
            vaddvq_s32(sumx2),
        )
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(crate) fn dot_q4_k_chunk_i32(q: &[u8], x1: &[i8], x2: &[i8]) -> (i32, i32, i32, i32) {
    dot_q4_k_chunk_i32_scalar(q, x1, x2)
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
pub(crate) fn dot_q4_k_chunk_i32_scalar(q: &[u8], x1: &[i8], x2: &[i8]) -> (i32, i32, i32, i32) {
    debug_assert_eq!(q.len(), 32);
    debug_assert_eq!(x1.len(), 32);
    debug_assert_eq!(x2.len(), 32);
    let mut acc1 = 0i32;
    let mut sumx1 = 0i32;
    let mut acc2 = 0i32;
    let mut sumx2 = 0i32;
    for l in 0..32 {
        let b_val = q[l];
        let xv1 = x1[l] as i32;
        let xv2 = x2[l] as i32;
        acc1 += ((b_val & 0x0F) as i32) * xv1;
        sumx1 += xv1;
        acc2 += ((b_val >> 4) as i32) * xv2;
        sumx2 += xv2;
    }
    (acc1, sumx1, acc2, sumx2)
}

#[inline]
fn dot_q4_k_q8_0(w_row: &[u8], x_q: &QuantizedVec) -> f32 {
    let mut sum = 0.0f32;
    for (b, blk) in w_row.chunks_exact(144).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xq_blk = &x_q.qs[b * 256..(b + 1) * 256];
        let x_scales = &x_q.blocks_scale[b * 8..(b + 1) * 8];
        let x_sums = &x_q.blocks_sum[b * 8..(b + 1) * 8];

        let mut is = 0usize;
        for chunk in 0..4 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            is += 2;

            let x1 = &xq_blk[chunk * 64..chunk * 64 + 32];
            let x2 = &xq_blk[chunk * 64 + 32..(chunk + 1) * 64];
            let xs1 = x_scales[chunk * 2];
            let xs2 = x_scales[chunk * 2 + 1];

            let (acc1, _, acc2, _) = dot_q4_k_chunk_i32(q, x1, x2);
            let sumx1 = x_sums[chunk * 2];
            let sumx2 = x_sums[chunk * 2 + 1];
            sum += xs1 * (d * (sc1 as f32) * (acc1 as f32) - dmin * (m1 as f32) * (sumx1 as f32))
                + xs2 * (d * (sc2 as f32) * (acc2 as f32) - dmin * (m2 as f32) * (sumx2 as f32));
        }
    }
    sum
}

#[inline]
fn dot_q6_k_q8_0(w_row: &[u8], x_q: &QuantizedVec) -> f32 {
    let mut sum = 0.0f32;
    for (b, blk) in w_row.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xq_blk = &x_q.qs[b * 256..(b + 1) * 256];
        let x_scales = &x_q.blocks_scale[b * 8..(b + 1) * 8];

        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let xh = &xq_blk[half * 128..(half + 1) * 128];
            let xsh = &x_scales[half * 4..(half + 1) * 4];

            // Accumulate per 16-element sub-block so scales match exactly.
            for sub in 0..2 {
                let l_start = sub * 16;
                let l_end = l_start + 16;
                let mut a0 = 0i32;
                let mut a1 = 0i32;
                let mut a2 = 0i32;
                let mut a3 = 0i32;
                for l in l_start..l_end {
                    let qh_v = qh_h[l];
                    let ql_lo = ql_h[l];
                    let ql_hi = ql_h[l + 32];

                    let q1 = ((ql_lo & 0x0F) | ((qh_v & 0x03) << 4)) as i8 - 32;
                    let q2 = ((ql_hi & 0x0F) | (((qh_v >> 2) & 0x03) << 4)) as i8 - 32;
                    let q3 = ((ql_lo >> 4) | (((qh_v >> 4) & 0x03) << 4)) as i8 - 32;
                    let q4 = ((ql_hi >> 4) | (((qh_v >> 6) & 0x03) << 4)) as i8 - 32;

                    a0 += (q1 as i32) * (xh[l] as i32);
                    a1 += (q2 as i32) * (xh[l + 32] as i32);
                    a2 += (q3 as i32) * (xh[l + 64] as i32);
                    a3 += (q4 as i32) * (xh[l + 96] as i32);
                }
                let idx_lo = if sub == 0 { 0usize } else { 16usize };
                let _ = idx_lo;
                // Sub-block scales within Q8_0 block (each Q8_0 block covers 32 weights = 2 x 16).
                blk_sum += d
                    * (xsh[0] * ((sc_h[sub] as i8) as f32) * (a0 as f32)
                        + xsh[1] * ((sc_h[sub + 2] as i8) as f32) * (a1 as f32)
                        + xsh[2] * ((sc_h[sub + 4] as i8) as f32) * (a2 as f32)
                        + xsh[3] * ((sc_h[sub + 6] as i8) as f32) * (a3 as f32));
            }
        }
        sum += blk_sum;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_aarch64_dotprod() -> bool {
    static HAS_DOTPROD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_DOTPROD.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn neon_sdot(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    // Stable equivalent of `vdotq_s32` (ARMv8.2 `sdot` is always present when FEAT_DotProd is detected).
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_range_q8_0_dotprod(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    x_q: &QuantizedVec,
    out_slice: &mut [f32],
) {
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1q_s8};
    let n_blocks = row_bytes / 34;
    let x_qs = &x_q.qs;
    let x_scales = &x_q.blocks_scale;
    for (local_r, r) in rows.enumerate() {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 34..(b + 1) * 34];
            let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let xs = *x_scales.get_unchecked(b);
            let w_ptr = blk.as_ptr().add(2) as *const i8;
            let x_ptr = x_qs.as_ptr().add(b * 32);
            let w0 = vld1q_s8(w_ptr);
            let w1 = vld1q_s8(w_ptr.add(16));
            let x0 = vld1q_s8(x_ptr);
            let x1 = vld1q_s8(x_ptr.add(16));
            let acc = neon_sdot(vdupq_n_s32(0), w0, x0);
            let acc = neon_sdot(acc, w1, x1);
            let isum = vaddvq_s32(acc);
            sum += wd * xs * (isum as f32);
        }
        *out_slice.get_unchecked_mut(local_r) = sum;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_range_q4_k_dotprod(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    x_q: &QuantizedVec,
    out_slice: &mut [f32],
) {
    use std::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8, vreinterpretq_s8_u8,
        vshrq_n_u8,
    };
    let n_blocks = row_bytes / 144;
    let x_qs = &x_q.qs;
    let x_scales = &x_q.blocks_scale;
    let x_sums = &x_q.blocks_sum;
    let mask = vdupq_n_u8(0x0F);
    let zeros = vdupq_n_s32(0);

    for (local_r, r) in rows.enumerate() {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xq_ptr = x_qs.as_ptr().add(b * 256);

            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                is += 2;

                let xs1 = *x_scales.get_unchecked(b * 8 + chunk * 2);
                let xs2 = *x_scales.get_unchecked(b * 8 + chunk * 2 + 1);
                let sumx1 = *x_sums.get_unchecked(b * 8 + chunk * 2);
                let sumx2 = *x_sums.get_unchecked(b * 8 + chunk * 2 + 1);

                let qp = qs_ptr.add(chunk * 32);
                let q0 = vld1q_u8(qp);
                let q1 = vld1q_u8(qp.add(16));
                let q0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask));
                let q1_lo = vreinterpretq_s8_u8(vandq_u8(q1, mask));
                let q0_hi = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                let q1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

                let x1_p = xq_ptr.add(chunk * 64);
                let x2_p = x1_p.add(32);
                let x1_0 = vld1q_s8(x1_p);
                let x1_1 = vld1q_s8(x1_p.add(16));
                let x2_0 = vld1q_s8(x2_p);
                let x2_1 = vld1q_s8(x2_p.add(16));

                let a1 = neon_sdot(neon_sdot(zeros, q0_lo, x1_0), q1_lo, x1_1);
                let a2 = neon_sdot(neon_sdot(zeros, q0_hi, x2_0), q1_hi, x2_1);

                let acc1 = vaddvq_s32(a1);
                let acc2 = vaddvq_s32(a2);

                sum += xs1
                    * (d * (sc1 as f32) * (acc1 as f32) - dmin * (m1 as f32) * (sumx1 as f32))
                    + xs2
                        * (d * (sc2 as f32) * (acc2 as f32)
                            - dmin * (m2 as f32) * (sumx2 as f32));
            }
        }
        *out_slice.get_unchecked_mut(local_r) = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_x86_avx2() -> bool {
    static HAS_AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::{
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm_add_epi32, _mm_cvtsi128_si32,
        _mm_shuffle_epi32,
    };
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b00_00_00_01));
    _mm_cvtsi128_si32(s)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_range_q8_0_avx2(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    x_q: &QuantizedVec,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_abs_epi8, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_sign_epi8,
    };
    let n_blocks = row_bytes / 34;
    let x_qs = &x_q.qs;
    let x_scales = &x_q.blocks_scale;
    let ones16 = _mm256_set1_epi16(1);
    for (local_r, r) in rows.enumerate() {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 34..(b + 1) * 34];
            let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let xs = *x_scales.get_unchecked(b);
            let wv = _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i);
            let xv = _mm256_loadu_si256(x_qs.as_ptr().add(b * 32) as *const __m256i);
            let aw = _mm256_abs_epi8(wv);
            let sx = _mm256_sign_epi8(xv, wv);
            let p16 = _mm256_maddubs_epi16(aw, sx);
            let p32 = _mm256_madd_epi16(p16, ones16);
            sum += wd * xs * (hsum_i32_avx2(p32) as f32);
        }
        *out_slice.get_unchecked_mut(local_r) = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_range_q4_k_avx2(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    x_q: &QuantizedVec,
    out_slice: &mut [f32],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_set1_epi8, _mm256_srli_epi16,
    };
    let n_blocks = row_bytes / 144;
    let x_qs = &x_q.qs;
    let x_scales = &x_q.blocks_scale;
    let x_sums = &x_q.blocks_sum;
    let mask = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for (local_r, r) in rows.enumerate() {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xq_ptr = x_qs.as_ptr().add(b * 256);

            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                is += 2;

                let xs1 = *x_scales.get_unchecked(b * 8 + chunk * 2);
                let xs2 = *x_scales.get_unchecked(b * 8 + chunk * 2 + 1);
                let sumx1 = *x_sums.get_unchecked(b * 8 + chunk * 2);
                let sumx2 = *x_sums.get_unchecked(b * 8 + chunk * 2 + 1);

                let qv = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qv, mask);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);

                let x1 = _mm256_loadu_si256(xq_ptr.add(chunk * 64) as *const __m256i);
                let x2 = _mm256_loadu_si256(xq_ptr.add(chunk * 64 + 32) as *const __m256i);

                let a1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x1), ones16);
                let a2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x2), ones16);

                let acc1 = hsum_i32_avx2(a1);
                let acc2 = hsum_i32_avx2(a2);

                sum += xs1
                    * (d * (sc1 as f32) * (acc1 as f32) - dmin * (m1 as f32) * (sumx1 as f32))
                    + xs2
                        * (d * (sc2 as f32) * (acc2 as f32)
                            - dmin * (m2 as f32) * (sumx2 as f32));
            }
        }
        *out_slice.get_unchecked_mut(local_r) = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_batch_range_q8_0_avx2(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    xs_q: &[QuantizedVec],
    outs_ptrs: &[usize],
    r_offset: usize,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_abs_epi8, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_sign_epi8,
    };
    let n_blocks = row_bytes / 34;
    let t_count = xs_q.len();
    debug_assert!(t_count <= MAX_MATVEC_BATCH);
    let ones16 = _mm256_set1_epi16(1);
    let r_start = rows.start;
    for r in rows {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sums = [0.0f32; MAX_MATVEC_BATCH];
        for b in 0..n_blocks {
            let blk = &row[b * 34..(b + 1) * 34];
            let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let wv = _mm256_loadu_si256(blk.as_ptr().add(2) as *const __m256i);
            let aw = _mm256_abs_epi8(wv);
            for (k, sum_k) in sums.iter_mut().enumerate().take(t_count) {
                let xq = xs_q.get_unchecked(k);
                let xs = *xq.blocks_scale.get_unchecked(b);
                let xv = _mm256_loadu_si256(xq.qs.as_ptr().add(b * 32) as *const __m256i);
                let sx = _mm256_sign_epi8(xv, wv);
                let p16 = _mm256_maddubs_epi16(aw, sx);
                let p32 = _mm256_madd_epi16(p16, ones16);
                *sum_k += wd * xs * (hsum_i32_avx2(p32) as f32);
            }
        }
        let dst_idx = r_offset + (r - r_start);
        for (k, &val) in sums.iter().enumerate().take(t_count) {
            let out_ptr = outs_ptrs[k] as *mut f32;
            *out_ptr.add(dst_idx) = val;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_batch_range_q4_k_avx2(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    xs_q: &[QuantizedVec],
    outs_ptrs: &[usize],
    r_offset: usize,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_set1_epi16, _mm256_set1_epi8, _mm256_srli_epi16,
    };
    let n_blocks = row_bytes / 144;
    let t_count = xs_q.len();
    debug_assert!(t_count <= MAX_MATVEC_BATCH);
    let mask = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let r_start = rows.start;
    for r in rows {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sums = [0.0f32; MAX_MATVEC_BATCH];
        for b in 0..n_blocks {
            let blk = &row[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                is += 2;
                let qv = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qv, mask);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask);
                let dsc1 = d * (sc1 as f32);
                let dm1 = dmin * (m1 as f32);
                let dsc2 = d * (sc2 as f32);
                let dm2 = dmin * (m2 as f32);
                let s_idx1 = b * 8 + chunk * 2;
                let s_idx2 = s_idx1 + 1;
                let q_off1 = b * 256 + chunk * 64;
                let q_off2 = q_off1 + 32;
                for (k, sum_k) in sums.iter_mut().enumerate().take(t_count) {
                    let xq = xs_q.get_unchecked(k);
                    let xs1 = *xq.blocks_scale.get_unchecked(s_idx1);
                    let xs2 = *xq.blocks_scale.get_unchecked(s_idx2);
                    let s1 = *xq.blocks_sum.get_unchecked(s_idx1);
                    let s2 = *xq.blocks_sum.get_unchecked(s_idx2);
                    let x1 = _mm256_loadu_si256(xq.qs.as_ptr().add(q_off1) as *const __m256i);
                    let x2 = _mm256_loadu_si256(xq.qs.as_ptr().add(q_off2) as *const __m256i);
                    let a1 = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x1), ones16));
                    let a2 = hsum_i32_avx2(_mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x2), ones16));
                    *sum_k += xs1 * (dsc1 * (a1 as f32) - dm1 * (s1 as f32))
                        + xs2 * (dsc2 * (a2 as f32) - dm2 * (s2 as f32));
                }
            }
        }
        let dst_idx = r_offset + (r - r_start);
        for (k, &val) in sums.iter().enumerate().take(t_count) {
            let out_ptr = outs_ptrs[k] as *mut f32;
            *out_ptr.add(dst_idx) = val;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_batch_range_q8_0_dotprod(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    xs_q: &[QuantizedVec],
    outs_ptrs: &[usize],
    r_offset: usize,
) {
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1q_s8};
    let n_blocks = row_bytes / 34;
    let t_count = xs_q.len();
    debug_assert!(t_count <= MAX_MATVEC_BATCH);
    let zeros = vdupq_n_s32(0);
    let r_start = rows.start;
    for r in rows {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sums = [0.0f32; MAX_MATVEC_BATCH];
        for b in 0..n_blocks {
            let blk = &row[b * 34..(b + 1) * 34];
            let wd = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let w_ptr = blk.as_ptr().add(2) as *const i8;
            let w0 = vld1q_s8(w_ptr);
            let w1 = vld1q_s8(w_ptr.add(16));
            let q_off = b * 32;
            for (k, sum_k) in sums.iter_mut().enumerate().take(t_count) {
                let xq = xs_q.get_unchecked(k);
                let xs = *xq.blocks_scale.get_unchecked(b);
                let x_ptr = xq.qs.as_ptr().add(q_off);
                let x0 = vld1q_s8(x_ptr);
                let x1 = vld1q_s8(x_ptr.add(16));
                let acc = neon_sdot(neon_sdot(zeros, w0, x0), w1, x1);
                *sum_k += wd * xs * (vaddvq_s32(acc) as f32);
            }
        }
        let dst_idx = r_offset + (r - r_start);
        for (k, &val) in sums.iter().enumerate().take(t_count) {
            let out_ptr = outs_ptrs[k] as *mut f32;
            *out_ptr.add(dst_idx) = val;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_batch_range_q4_k_dotprod(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    xs_q: &[QuantizedVec],
    outs_ptrs: &[usize],
    r_offset: usize,
) {
    use std::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8, vreinterpretq_s8_u8,
        vshrq_n_u8,
    };
    let n_blocks = row_bytes / 144;
    let t_count = xs_q.len();
    debug_assert!(t_count <= MAX_MATVEC_BATCH);
    let mask = vdupq_n_u8(0x0F);
    let zeros = vdupq_n_s32(0);
    let r_start = rows.start;
    for r in rows {
        let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
        let mut sums = [0.0f32; MAX_MATVEC_BATCH];
        for b in 0..n_blocks {
            let blk = &row[b * 144..(b + 1) * 144];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                is += 2;
                let qp = qs_ptr.add(chunk * 32);
                let q0 = vld1q_u8(qp);
                let q1 = vld1q_u8(qp.add(16));
                let q0_lo = vreinterpretq_s8_u8(vandq_u8(q0, mask));
                let q1_lo = vreinterpretq_s8_u8(vandq_u8(q1, mask));
                let q0_hi = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                let q1_hi = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                let dsc1 = d * (sc1 as f32);
                let dm1 = dmin * (m1 as f32);
                let dsc2 = d * (sc2 as f32);
                let dm2 = dmin * (m2 as f32);
                let s_idx1 = b * 8 + chunk * 2;
                let s_idx2 = s_idx1 + 1;
                let q_off1 = b * 256 + chunk * 64;
                for (k, sum_k) in sums.iter_mut().enumerate().take(t_count) {
                    let xq = xs_q.get_unchecked(k);
                    let xs1 = *xq.blocks_scale.get_unchecked(s_idx1);
                    let xs2 = *xq.blocks_scale.get_unchecked(s_idx2);
                    let s1 = *xq.blocks_sum.get_unchecked(s_idx1);
                    let s2 = *xq.blocks_sum.get_unchecked(s_idx2);
                    let x1_p = xq.qs.as_ptr().add(q_off1);
                    let x2_p = x1_p.add(32);
                    let x1_0 = vld1q_s8(x1_p);
                    let x1_1 = vld1q_s8(x1_p.add(16));
                    let x2_0 = vld1q_s8(x2_p);
                    let x2_1 = vld1q_s8(x2_p.add(16));
                    let a1 = vaddvq_s32(neon_sdot(neon_sdot(zeros, q0_lo, x1_0), q1_lo, x1_1));
                    let a2 = vaddvq_s32(neon_sdot(neon_sdot(zeros, q0_hi, x2_0), q1_hi, x2_1));
                    *sum_k += xs1 * (dsc1 * (a1 as f32) - dm1 * (s1 as f32))
                        + xs2 * (dsc2 * (a2 as f32) - dm2 * (s2 as f32));
                }
            }
        }
        let dst_idx = r_offset + (r - r_start);
        for (k, &val) in sums.iter().enumerate().take(t_count) {
            let out_ptr = outs_ptrs[k] as *mut f32;
            *out_ptr.add(dst_idx) = val;
        }
    }
}

#[inline]
fn matvec_range(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    ty: GgmlType,
    x_f32: &[f32],
    x_q: &QuantizedVec,
    out_slice: &mut [f32],
) {
    debug_assert_eq!(out_slice.len(), rows.end - rows.start);
    match ty {
        GgmlType::F32 => {
            for (local_r, r) in rows.enumerate() {
                let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f32;
                for (i, chunk) in row.chunks_exact(4).enumerate() {
                    let w = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    acc += w * x_f32[i];
                }
                out_slice[local_r] = acc;
            }
        }
        GgmlType::F16 => {
            for (local_r, r) in rows.enumerate() {
                let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                let mut acc = 0.0f32;
                for (i, chunk) in row.chunks_exact(2).enumerate() {
                    let w = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    acc += w * x_f32[i];
                }
                out_slice[local_r] = acc;
            }
        }
        GgmlType::Q8_0 => {
            #[cfg(target_arch = "aarch64")]
            if has_aarch64_dotprod() {
                // Safety: runtime check confirmed FEAT_DotProd; caller verified slice bounds up front.
                unsafe {
                    matvec_range_q8_0_dotprod(w_data, rows, row_bytes, x_q, out_slice);
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if has_x86_avx2() {
                // Safety: runtime check confirmed AVX2; caller verified slice bounds up front.
                unsafe {
                    matvec_range_q8_0_avx2(w_data, rows, row_bytes, x_q, out_slice);
                }
                return;
            }
            for (local_r, r) in rows.enumerate() {
                let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                out_slice[local_r] = dot_q8_0_q8_0(row, x_f32, x_q);
            }
        }
        GgmlType::Q4K => {
            #[cfg(target_arch = "aarch64")]
            if has_aarch64_dotprod() {
                // Safety: runtime check confirmed FEAT_DotProd; caller verified slice bounds up front.
                unsafe {
                    matvec_range_q4_k_dotprod(w_data, rows, row_bytes, x_q, out_slice);
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if has_x86_avx2() {
                // Safety: runtime check confirmed AVX2; caller verified slice bounds up front.
                unsafe {
                    matvec_range_q4_k_avx2(w_data, rows, row_bytes, x_q, out_slice);
                }
                return;
            }
            for (local_r, r) in rows.enumerate() {
                let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                out_slice[local_r] = dot_q4_k_q8_0(row, x_q);
            }
        }
        GgmlType::Q6K => {
            for (local_r, r) in rows.enumerate() {
                let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                out_slice[local_r] = dot_q6_k_q8_0(row, x_q);
            }
        }
    }
}

#[inline]
fn chunk_bounds(rows: usize, total_chunks: usize, chunk_idx: usize) -> (usize, usize) {
    let base = rows / total_chunks;
    let rem = rows % total_chunks;
    let start = chunk_idx * base + chunk_idx.min(rem);
    let len = base + usize::from(chunk_idx < rem);
    (start, start + len)
}

const MAX_MATVEC_BATCH: usize = 16;

#[derive(Clone, Copy)]
struct SharedJob {
    w_data_ptr: usize,
    w_data_len: usize,
    x_f32_ptr: usize,
    x_f32_len: usize,
    x_q_ptr: usize,
    out_ptr: usize,
    batch_count: usize,
    xs_f32_ptrs: [usize; MAX_MATVEC_BATCH],
    outs_ptrs: [usize; MAX_MATVEC_BATCH],
    rows: usize,
    row_bytes: usize,
    ty: GgmlType,
}

impl Default for SharedJob {
    fn default() -> Self {
        Self {
            w_data_ptr: 0,
            w_data_len: 0,
            x_f32_ptr: 0,
            x_f32_len: 0,
            x_q_ptr: 0,
            out_ptr: 0,
            batch_count: 1,
            xs_f32_ptrs: [0; MAX_MATVEC_BATCH],
            outs_ptrs: [0; MAX_MATVEC_BATCH],
            rows: 0,
            row_bytes: 0,
            ty: GgmlType::F32,
        }
    }
}

/// Safety: callers guarantee valid disjoint output rows in `outs_ptrs[t][r_start..r_end]`
/// and immutable `w_data`, `xs_f32_ptrs`, and `xs_q` slices for the duration of the call.
#[allow(clippy::too_many_arguments)]
unsafe fn matvec_batch_range(
    w_data: &[u8],
    rows: std::ops::Range<usize>,
    row_bytes: usize,
    ty: GgmlType,
    xs_f32_ptrs: &[usize],
    x_f32_len: usize,
    xs_q: &[QuantizedVec],
    outs_ptrs: &[usize],
) {
    let r_start = rows.start;
    match ty {
        GgmlType::Q8_0 => {
            #[cfg(target_arch = "aarch64")]
            if has_aarch64_dotprod() {
                matvec_batch_range_q8_0_dotprod(w_data, rows, row_bytes, xs_q, outs_ptrs, r_start);
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if has_x86_avx2() {
                matvec_batch_range_q8_0_avx2(w_data, rows, row_bytes, xs_q, outs_ptrs, r_start);
                return;
            }
            for (t, xq) in xs_q.iter().enumerate() {
                let xf = std::slice::from_raw_parts(xs_f32_ptrs[t] as *const f32, x_f32_len);
                let out_ptr = outs_ptrs[t] as *mut f32;
                for r in rows.clone() {
                    let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                    *out_ptr.add(r) = dot_q8_0_q8_0(row, xf, xq);
                }
            }
        }
        GgmlType::Q4K => {
            #[cfg(target_arch = "aarch64")]
            if has_aarch64_dotprod() {
                matvec_batch_range_q4_k_dotprod(w_data, rows, row_bytes, xs_q, outs_ptrs, r_start);
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if has_x86_avx2() {
                matvec_batch_range_q4_k_avx2(w_data, rows, row_bytes, xs_q, outs_ptrs, r_start);
                return;
            }
            for (t, xq) in xs_q.iter().enumerate() {
                let out_ptr = outs_ptrs[t] as *mut f32;
                for r in rows.clone() {
                    let row = &w_data[r * row_bytes..(r + 1) * row_bytes];
                    *out_ptr.add(r) = dot_q4_k_q8_0(row, xq);
                }
            }
        }
        other => {
            for (t, xq) in xs_q.iter().enumerate() {
                let xf = std::slice::from_raw_parts(xs_f32_ptrs[t] as *const f32, x_f32_len);
                let out_slice = std::slice::from_raw_parts_mut(
                    (outs_ptrs[t] as *mut f32).add(r_start),
                    rows.end - r_start,
                );
                matvec_range(w_data, rows.clone(), row_bytes, other, xf, xq, out_slice);
            }
        }
    }
}

const SPIN_ITERS: usize = 50_000;

pub(crate) struct MatvecPool {
    n_workers: usize,
    dispatch_lock: std::sync::Mutex<()>,
    job: std::cell::UnsafeCell<SharedJob>,
    generation: std::sync::atomic::AtomicU64,
    remaining: std::sync::atomic::AtomicUsize,
    sleepers: std::sync::atomic::AtomicUsize,
    caller_sleeping: std::sync::atomic::AtomicBool,
    shutdown: std::sync::atomic::AtomicBool,
    workers: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    work_mu: std::sync::Mutex<()>,
    done_mu: std::sync::Mutex<()>,
    work_cv: std::sync::Condvar,
    done_cv: std::sync::Condvar,
}

// Safety: `job` is mutated solely by the `dispatch_lock` holder prior to incrementing `generation`,
// read-only by workers after observing the new `generation`, and never mutated again until `remaining == 0`.
unsafe impl Sync for MatvecPool {}

impl MatvecPool {
    pub(crate) fn new(total_threads: usize) -> std::sync::Arc<Self> {
        let n_workers = total_threads.saturating_sub(1);
        let pool = std::sync::Arc::new(Self {
            n_workers,
            dispatch_lock: std::sync::Mutex::new(()),
            job: std::cell::UnsafeCell::new(SharedJob::default()),
            generation: std::sync::atomic::AtomicU64::new(0),
            remaining: std::sync::atomic::AtomicUsize::new(0),
            sleepers: std::sync::atomic::AtomicUsize::new(0),
            caller_sleeping: std::sync::atomic::AtomicBool::new(false),
            shutdown: std::sync::atomic::AtomicBool::new(false),
            workers: std::sync::Mutex::new(Vec::with_capacity(n_workers)),
            work_mu: std::sync::Mutex::new(()),
            done_mu: std::sync::Mutex::new(()),
            work_cv: std::sync::Condvar::new(),
            done_cv: std::sync::Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n_workers);
        for worker_id in 0..n_workers {
            let p = std::sync::Arc::clone(&pool);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("yaime-matvec-{}", worker_id))
                .spawn(move || {
                    use std::sync::atomic::Ordering;
                    let mut last_gen = 0u64;
                    loop {
                        let mut cur_gen = p.generation.load(Ordering::Acquire);
                        if cur_gen == last_gen {
                            for _ in 0..SPIN_ITERS {
                                cur_gen = p.generation.load(Ordering::Acquire);
                                if cur_gen != last_gen {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            if cur_gen == last_gen {
                                let mut g = p.work_mu.lock().unwrap_or_else(|e| e.into_inner());
                                p.sleepers.fetch_add(1, Ordering::SeqCst);
                                loop {
                                    cur_gen = p.generation.load(Ordering::SeqCst);
                                    if cur_gen != last_gen {
                                        break;
                                    }
                                    if p.shutdown.load(Ordering::SeqCst) {
                                        p.sleepers.fetch_sub(1, Ordering::SeqCst);
                                        return;
                                    }
                                    g = p.work_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                p.sleepers.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        if p.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        last_gen = cur_gen;
                        // Safety: `generation` publish guarantees `job` initialized and immutable
                        // until `remaining` reaches 0.
                        let job = unsafe { *p.job.get() };
                        let total = p.n_workers + 1;
                        let (r_start, r_end) = chunk_bounds(job.rows, total, worker_id + 1);
                        if r_start < r_end {
                            // Safety: caller verified all bounds up front and waits until
                            // `remaining` reaches 0 before dropping inputs or `out`.
                            // Every participant writes strictly disjoint `out[r_start..r_end]`.
                            unsafe {
                                let w_data = std::slice::from_raw_parts(
                                    job.w_data_ptr as *const u8,
                                    job.w_data_len,
                                );
                                if job.batch_count > 1 {
                                    let xs_q = std::slice::from_raw_parts(
                                        job.x_q_ptr as *const QuantizedVec,
                                        job.batch_count,
                                    );
                                    matvec_batch_range(
                                        w_data,
                                        r_start..r_end,
                                        job.row_bytes,
                                        job.ty,
                                        &job.xs_f32_ptrs[..job.batch_count],
                                        job.x_f32_len,
                                        xs_q,
                                        &job.outs_ptrs[..job.batch_count],
                                    );
                                } else {
                                    let x_f32 = std::slice::from_raw_parts(
                                        job.x_f32_ptr as *const f32,
                                        job.x_f32_len,
                                    );
                                    let x_q = &*(job.x_q_ptr as *const QuantizedVec);
                                    let out_slice = std::slice::from_raw_parts_mut(
                                        (job.out_ptr as *mut f32).add(r_start),
                                        r_end - r_start,
                                    );
                                    matvec_range(
                                        w_data,
                                        r_start..r_end,
                                        job.row_bytes,
                                        job.ty,
                                        x_f32,
                                        x_q,
                                        out_slice,
                                    );
                                }
                            }
                        }
                        if p.remaining.fetch_sub(1, Ordering::SeqCst) == 1
                            && p.caller_sleeping.load(Ordering::SeqCst)
                        {
                            let _g = p.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                            p.done_cv.notify_all();
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        *pool.workers.lock().unwrap_or_else(|e| e.into_inner()) = handles;
        pool
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct MatvecPoolHandle {
    pool: std::sync::Arc<MatvecPool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl MatvecPoolHandle {
    pub(crate) fn new(total_threads: usize) -> Self {
        let pool = MatvecPool::new(total_threads);
        let handles = std::mem::take(&mut *pool.workers.lock().unwrap_or_else(|e| e.into_inner()));
        Self { pool, handles }
    }

    pub(crate) fn pool(&self) -> &MatvecPool {
        &self.pool
    }
}

impl Drop for MatvecPoolHandle {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        {
            let _dispatch_guard = self
                .pool
                .dispatch_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.pool.shutdown.store(true, Ordering::SeqCst);
            self.pool.generation.fetch_add(1, Ordering::SeqCst);
            let _work_guard = self.pool.work_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.pool.work_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn configured_matvec_threads() -> usize {
    if let Ok(raw) = std::env::var("YAIME_MATVEC_THREADS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.clamp(1, 16);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 4)
}

static MATVEC_POOL: std::sync::OnceLock<std::sync::Arc<MatvecPool>> = std::sync::OnceLock::new();

fn global_matvec_pool() -> &'static std::sync::Arc<MatvecPool> {
    MATVEC_POOL.get_or_init(|| MatvecPool::new(configured_matvec_threads()))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec_with_pool(
    pool: &MatvecPool,
    w_data: &[u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    x_f32: &[f32],
    x_q: &QuantizedVec,
    out: &mut [f32],
) {
    use std::sync::atomic::Ordering;

    debug_assert_eq!(out.len(), rows);
    if rows == 0 || cols == 0 {
        return;
    }
    let bs = ty.block_size();
    assert_eq!(cols % bs, 0, "cols={} not divisible by block_size={}", cols, bs);
    let row_bytes = (cols / bs) * ty.type_size();
    assert!(
        w_data.len() >= rows * row_bytes,
        "w_data len {} < expected {}",
        w_data.len(),
        rows * row_bytes
    );
    assert_eq!(out.len(), rows);
    match ty {
        GgmlType::F32 | GgmlType::F16 => {
            assert!(x_f32.len() >= cols, "x_f32 len {} < cols {}", x_f32.len(), cols);
        }
        GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K => {
            assert!(x_q.qs.len() >= cols, "x_q.qs len {} < cols {}", x_q.qs.len(), cols);
            assert!(
                x_q.blocks_scale.len() >= cols / 32,
                "x_q.blocks_scale len {} < {}",
                x_q.blocks_scale.len(),
                cols / 32
            );
            if matches!(ty, GgmlType::Q4K) {
                assert!(
                    x_q.blocks_sum.len() >= cols / 32,
                    "x_q.blocks_sum len {} < {}",
                    x_q.blocks_sum.len(),
                    cols / 32
                );
            }
        }
    }

    if pool.n_workers > 0 && rows >= 256 && rows.saturating_mul(cols) >= 131_072 {
        if let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() {
            // Safety: `dispatch_lock` serializes writes and previous generation's `remaining == 0`.
            unsafe {
                *pool.job.get() = SharedJob {
                    w_data_ptr: w_data.as_ptr() as usize,
                    w_data_len: w_data.len(),
                    x_f32_ptr: x_f32.as_ptr() as usize,
                    x_f32_len: x_f32.len(),
                    x_q_ptr: (x_q as *const QuantizedVec) as usize,
                    out_ptr: out.as_mut_ptr() as usize,
                    batch_count: 1,
                    xs_f32_ptrs: [0; MAX_MATVEC_BATCH],
                    outs_ptrs: [0; MAX_MATVEC_BATCH],
                    rows,
                    row_bytes,
                    ty,
                };
            }
            pool.remaining.store(pool.n_workers, Ordering::Relaxed);
            pool.caller_sleeping.store(false, Ordering::Relaxed);
            pool.generation.fetch_add(1, Ordering::SeqCst);

            if pool.sleepers.load(Ordering::SeqCst) > 0 {
                let _g = pool.work_mu.lock().unwrap_or_else(|e| e.into_inner());
                pool.work_cv.notify_all();
            }

            let total = pool.n_workers + 1;
            let (r0_start, r0_end) = chunk_bounds(rows, total, 0);
            if r0_start < r0_end {
                matvec_range(
                    w_data,
                    r0_start..r0_end,
                    row_bytes,
                    ty,
                    x_f32,
                    x_q,
                    &mut out[r0_start..r0_end],
                );
            }

            let mut done = false;
            for _ in 0..SPIN_ITERS {
                if pool.remaining.load(Ordering::Acquire) == 0 {
                    done = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if !done {
                let mut g = pool.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                pool.caller_sleeping.store(true, Ordering::SeqCst);
                while pool.remaining.load(Ordering::SeqCst) != 0 {
                    g = pool.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                pool.caller_sleeping.store(false, Ordering::SeqCst);
            }
            return;
        }
    }

    matvec_range(w_data, 0..rows, row_bytes, ty, x_f32, x_q, out);
}

/// Computes `out[row] = dot(W[row, :], x)` where W is `(rows, cols)` stored row-major.
pub fn matvec(
    w_data: &[u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    x_f32: &[f32],
    x_q: &QuantizedVec,
    out: &mut [f32],
) {
    matvec_with_pool(global_matvec_pool(), w_data, rows, cols, ty, x_f32, x_q, out);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matvec_batch_with_pool(
    pool: &MatvecPool,
    w_data: &[u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    xs_f32: &[&[f32]],
    xs_q: &[QuantizedVec],
    outs: &mut [&mut [f32]],
) {
    use std::sync::atomic::Ordering;

    let t_total = xs_q.len();
    assert_eq!(xs_f32.len(), t_total);
    assert_eq!(outs.len(), t_total);
    if t_total == 0 || rows == 0 || cols == 0 {
        return;
    }
    if t_total == 1 {
        matvec_with_pool(pool, w_data, rows, cols, ty, xs_f32[0], &xs_q[0], outs[0]);
        return;
    }

    let bs = ty.block_size();
    assert_eq!(cols % bs, 0, "cols={} not divisible by block_size={}", cols, bs);
    let row_bytes = (cols / bs) * ty.type_size();
    assert!(w_data.len() >= rows * row_bytes);
    for t in 0..t_total {
        assert_eq!(outs[t].len(), rows);
        match ty {
            GgmlType::F32 | GgmlType::F16 => assert!(xs_f32[t].len() >= cols),
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K => {
                assert!(xs_q[t].qs.len() >= cols);
                assert!(xs_q[t].blocks_scale.len() >= cols / 32);
                if matches!(ty, GgmlType::Q4K) {
                    assert!(xs_q[t].blocks_sum.len() >= cols / 32);
                }
            }
        }
    }

    let mut chunk_start = 0usize;
    while chunk_start < t_total {
        let count = (t_total - chunk_start).min(MAX_MATVEC_BATCH);
        let mut xs_f32_ptrs = [0usize; MAX_MATVEC_BATCH];
        let mut outs_ptrs = [0usize; MAX_MATVEC_BATCH];
        for i in 0..count {
            xs_f32_ptrs[i] = xs_f32[chunk_start + i].as_ptr() as usize;
            outs_ptrs[i] = outs[chunk_start + i].as_mut_ptr() as usize;
        }
        let q_slice = &xs_q[chunk_start..chunk_start + count];

        let mut dispatched = false;
        if pool.n_workers > 0 && rows >= 128 && rows.saturating_mul(cols) >= 65_536 {
            if let Ok(_dispatch_guard) = pool.dispatch_lock.try_lock() {
                unsafe {
                    *pool.job.get() = SharedJob {
                        w_data_ptr: w_data.as_ptr() as usize,
                        w_data_len: w_data.len(),
                        x_f32_ptr: 0,
                        x_f32_len: cols,
                        x_q_ptr: q_slice.as_ptr() as usize,
                        out_ptr: 0,
                        batch_count: count,
                        xs_f32_ptrs,
                        outs_ptrs,
                        rows,
                        row_bytes,
                        ty,
                    };
                }
                pool.remaining.store(pool.n_workers, Ordering::Relaxed);
                pool.caller_sleeping.store(false, Ordering::Relaxed);
                pool.generation.fetch_add(1, Ordering::SeqCst);

                if pool.sleepers.load(Ordering::SeqCst) > 0 {
                    let _g = pool.work_mu.lock().unwrap_or_else(|e| e.into_inner());
                    pool.work_cv.notify_all();
                }

                let total = pool.n_workers + 1;
                let (r0_start, r0_end) = chunk_bounds(rows, total, 0);
                if r0_start < r0_end {
                    unsafe {
                        matvec_batch_range(
                            w_data,
                            r0_start..r0_end,
                            row_bytes,
                            ty,
                            &xs_f32_ptrs[..count],
                            cols,
                            q_slice,
                            &outs_ptrs[..count],
                        );
                    }
                }

                let mut done = false;
                for _ in 0..SPIN_ITERS {
                    if pool.remaining.load(Ordering::Acquire) == 0 {
                        done = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                if !done {
                    let mut g = pool.done_mu.lock().unwrap_or_else(|e| e.into_inner());
                    pool.caller_sleeping.store(true, Ordering::SeqCst);
                    while pool.remaining.load(Ordering::SeqCst) != 0 {
                        g = pool.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    pool.caller_sleeping.store(false, Ordering::SeqCst);
                }
                dispatched = true;
            }
        }
        if !dispatched {
            unsafe {
                matvec_batch_range(
                    w_data,
                    0..rows,
                    row_bytes,
                    ty,
                    &xs_f32_ptrs[..count],
                    cols,
                    q_slice,
                    &outs_ptrs[..count],
                );
            }
        }
        chunk_start += count;
    }
}

/// Computes `outs[t][row] = dot(W[row, :], xs[t])` streaming each weight row once per 4 tokens.
pub fn matvec_batch(
    w_data: &[u8],
    rows: usize,
    cols: usize,
    ty: GgmlType,
    xs_f32: &[&[f32]],
    xs_q: &[QuantizedVec],
    outs: &mut [&mut [f32]],
) {
    matvec_batch_with_pool(
        global_matvec_pool(),
        w_data,
        rows,
        cols,
        ty,
        xs_f32,
        xs_q,
        outs,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            let v = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (v * 2.0 - 1.0) * scale
        }
    }

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if val == 0.0 || exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((exp as u16) << 10) | (mant as u16)
    }

    fn fnv1a_f32_slices(slices: &[&[f32]]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for slice in slices {
            for &v in *slice {
                for &b in &v.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
        }
        h
    }

    fn make_weights(rng: &mut XorShift64, rows: usize, cols: usize, ty: GgmlType) -> Vec<u8> {
        let bs = ty.block_size();
        let n_blocks = (rows * cols) / bs;
        let mut buf = Vec::with_capacity(n_blocks * ty.type_size());
        match ty {
            GgmlType::F32 => {
                for _ in 0..rows * cols {
                    buf.extend_from_slice(&rng.next_f32(1.0).to_le_bytes());
                }
            }
            GgmlType::F16 => {
                for _ in 0..rows * cols {
                    buf.extend_from_slice(&f32_to_f16_bits(rng.next_f32(1.0)).to_le_bytes());
                }
            }
            GgmlType::Q8_0 => {
                for _ in 0..n_blocks {
                    let d = f32_to_f16_bits(rng.next_f32(0.1).abs().max(0.005));
                    buf.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..32 {
                        let q = ((rng.next_u64() % 255) as i16 - 127) as i8;
                        buf.push(q as u8);
                    }
                }
            }
            GgmlType::Q4K => {
                for _ in 0..n_blocks {
                    let d = f32_to_f16_bits(rng.next_f32(0.1).abs().max(0.005));
                    let dm = f32_to_f16_bits(rng.next_f32(0.05).abs().max(0.002));
                    buf.extend_from_slice(&d.to_le_bytes());
                    buf.extend_from_slice(&dm.to_le_bytes());
                    for _ in 0..12 {
                        buf.push((rng.next_u64() & 0xFF) as u8);
                    }
                    for _ in 0..128 {
                        buf.push((rng.next_u64() & 0xFF) as u8);
                    }
                }
            }
            GgmlType::Q6K => {
                for _ in 0..n_blocks {
                    for _ in 0..128 {
                        buf.push((rng.next_u64() & 0xFF) as u8);
                    }
                    for _ in 0..64 {
                        buf.push((rng.next_u64() & 0xFF) as u8);
                    }
                    for _ in 0..16 {
                        let sc = ((rng.next_u64() % 255) as i16 - 127) as i8;
                        buf.push(sc as u8);
                    }
                    let d = f32_to_f16_bits(rng.next_f32(0.1).abs().max(0.005));
                    buf.extend_from_slice(&d.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn test_matvec_bit_exact_determinism_across_threads() {
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let cols = 512usize;
        let single_rows = 512usize;
        let batch_rows = 256usize;
        let batch_n = 4usize;

        let xs_f32: Vec<Vec<f32>> = (0..batch_n)
            .map(|_| (0..cols).map(|_| rng.next_f32(2.0)).collect())
            .collect();
        let xs_q: Vec<QuantizedVec> = xs_f32
            .iter()
            .map(|x| {
                let mut q = QuantizedVec::new();
                quantize_row_q8_0(x, &mut q);
                q
            })
            .collect();

        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q6K,
        ];
        let thread_counts = [1usize, 2, 4, 8, 16];

        for ty in types {
            let w_single = make_weights(&mut rng, single_rows, cols, ty);
            let w_batch = make_weights(&mut rng, batch_rows, cols, ty);

            let mut expected_single_hash = None;
            let mut expected_batch_hash = None;

            for &threads in &thread_counts {
                let handle = MatvecPoolHandle::new(threads);

                let mut out_single = vec![0.0f32; single_rows];
                matvec_with_pool(
                    handle.pool(),
                    &w_single,
                    single_rows,
                    cols,
                    ty,
                    &xs_f32[0],
                    &xs_q[0],
                    &mut out_single,
                );
                let h_single = fnv1a_f32_slices(&[out_single.as_slice()]);
                match expected_single_hash {
                    None => expected_single_hash = Some(h_single),
                    Some(exp) => assert_eq!(
                        h_single, exp,
                        "matvec {:?} hash mismatch at {} threads",
                        ty, threads
                    ),
                }

                let xs_refs: Vec<&[f32]> = xs_f32.iter().map(|v| v.as_slice()).collect();
                let mut outs_batch: Vec<Vec<f32>> = vec![vec![0.0f32; batch_rows]; batch_n];
                let mut out_refs: Vec<&mut [f32]> =
                    outs_batch.iter_mut().map(|v| v.as_mut_slice()).collect();
                matvec_batch_with_pool(
                    handle.pool(),
                    &w_batch,
                    batch_rows,
                    cols,
                    ty,
                    &xs_refs,
                    &xs_q,
                    &mut out_refs,
                );
                let out_const_refs: Vec<&[f32]> = outs_batch.iter().map(|v| v.as_slice()).collect();
                let h_batch = fnv1a_f32_slices(&out_const_refs);
                match expected_batch_hash {
                    None => expected_batch_hash = Some(h_batch),
                    Some(exp) => assert_eq!(
                        h_batch, exp,
                        "matvec_batch {:?} hash mismatch at {} threads",
                        ty, threads
                    ),
                }
            }
        }
    }
}

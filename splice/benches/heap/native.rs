use std::arch::x86_64::*;

/// The caller guarantees AVX-512F and that every index is in bounds for src.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn probe(src: &[i32], order: &[i32], seed: i32) -> i32 {
    if src.is_empty() {
        return 0;
    }
    const WIDTH: usize = 16;
    let layout = std::alloc::Layout::array::<i32>(src.len()).unwrap();
    // SAFETY: src is nonempty, both tails stay in bounds, the index contract
    // covers the gathers, and the allocation is freed with its original layout.
    unsafe {
        let allocation = std::alloc::alloc(layout);
        if allocation.is_null() {
            return -1;
        }
        let p = allocation.cast::<i32>();
        let bias = _mm512_set1_epi32(seed);
        let end = src.len() & !(WIDTH - 1);
        for i in (0..end).step_by(WIDTH) {
            let data = _mm512_loadu_si512(src.as_ptr().add(i).cast());
            _mm512_storeu_si512(p.add(i).cast(), _mm512_add_epi32(data, bias));
        }
        for (i, &value) in src.iter().enumerate().skip(end) {
            p.add(i).write(value.wrapping_add(seed));
        }

        let mut sums = _mm512_setzero_si512();
        let end = order.len() & !(WIDTH - 1);
        for j in (0..end).step_by(WIDTH) {
            let indices = _mm512_loadu_si512(order.as_ptr().add(j).cast());
            sums = _mm512_add_epi32(sums, _mm512_i32gather_epi32::<4>(indices, p));
        }
        let mut result = _mm512_reduce_add_epi32(sums);
        for &index in &order[end..] {
            result = result.wrapping_add(p.add(index as usize).read());
        }
        std::alloc::dealloc(allocation, layout);
        result
    }
}

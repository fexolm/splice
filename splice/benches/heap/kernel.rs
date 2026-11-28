use splice::{kernel, std::intrinsics::simd::Lane};

#[kernel]
pub fn probe_simd(src: &[i32], order: &[i32], seed: i32) -> i32 {
    if src.is_empty() {
        return 0;
    }
    // SAFETY: benchmark callers provide lengths representable as i32 and
    // only indices into src. Full packs and tails together initialize the
    // whole block before the gather, and the allocation is freed once.
    unsafe {
        let layout = std::alloc::Layout::array::<i32>(src.len()).unwrap();
        let allocation = std::alloc::alloc(layout);
        if allocation.is_null() {
            return -1;
        }
        let p = allocation.cast::<i32>();
        let width = Lane::<i32>::element_width() as i32;
        let batch = 4 * width;
        let bias = Lane::splat(seed);
        let len = src.len() as i32;
        let mut i = 0;
        while len - i >= batch {
            let a = i as usize;
            let b = (i + width) as usize;
            let c = (i + 2 * width) as usize;
            let d = (i + 3 * width) as usize;
            (Lane::load(src, a) + bias).store_ptr(p.add(a));
            (Lane::load(src, b) + bias).store_ptr(p.add(b));
            (Lane::load(src, c) + bias).store_ptr(p.add(c));
            (Lane::load(src, d) + bias).store_ptr(p.add(d));
            i += batch;
        }
        while len - i >= width {
            let values = Lane::load(src, i as usize) + bias;
            values.store_ptr(p.add(i as usize));
            i += width;
        }
        while i < len {
            p.add(i as usize).write(src[i as usize].wrapping_add(seed));
            i += 1;
        }

        let end = order.len() as i32;
        let mut j = 0;
        let mut sum0 = Lane::<i32>::splat(0);
        let mut sum1 = sum0;
        let mut sum2 = sum0;
        let mut sum3 = sum0;
        while end - j >= batch {
            sum0 += Lane::<i32>::gather_ptr(p, Lane::load(order, j as usize));
            sum1 += Lane::<i32>::gather_ptr(p, Lane::load(order, (j + width) as usize));
            sum2 += Lane::<i32>::gather_ptr(p, Lane::load(order, (j + 2 * width) as usize));
            sum3 += Lane::<i32>::gather_ptr(p, Lane::load(order, (j + 3 * width) as usize));
            j += batch;
        }
        while end - j >= width {
            let indices = Lane::load(order, j as usize);
            sum0 += Lane::<i32>::gather_ptr(p, indices);
            j += width;
        }
        let mut result = ((sum0 + sum1) + (sum2 + sum3)).reduce_sum();
        while j < end {
            result = result.wrapping_add(p.add(order[j as usize] as usize).read());
            j += 1;
        }
        std::alloc::dealloc(allocation, layout);
        result
    }
}

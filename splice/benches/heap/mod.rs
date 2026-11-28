use criterion::Criterion;
use splice::{Codegen, Executable, kernel};
use std::hint::black_box;

#[allow(clippy::needless_range_loop)]
#[kernel]
fn probe(src: &[i32], order: &[i32], seed: i32) -> i32 {
    if src.is_empty() {
        return 0;
    }
    // SAFETY: the benchmark only passes indices into src. The loops initialize
    // every element before reading, and we free the allocation once.
    unsafe {
        let layout = std::alloc::Layout::array::<i32>(src.len()).unwrap();
        let allocation = std::alloc::alloc(layout);
        if allocation.is_null() {
            return -1;
        }
        let p = allocation.cast::<i32>();
        for i in 0..src.len() {
            p.add(i).write(src[i].wrapping_add(seed));
        }
        let mut result = 0_i32;
        for i in 0..order.len() {
            let index = order[i] as usize;
            result = result.wrapping_add(p.add(index).read());
        }
        std::alloc::dealloc(allocation, layout);
        result
    }
}

pub fn compare(c: &mut Criterion) {
    let size = 4096_u32;
    let src: Vec<_> = (0..size)
        .map(|i| i.wrapping_mul(0x9e3779b9) as i32)
        .collect();
    let order: Vec<_> = (0..size)
        .map(|i| (i.wrapping_mul(15553) % size) as i32)
        .collect();
    let expected = probe(&src, &order, 19);
    c.bench_function("heap_probe/call/rust", |b| {
        b.iter(|| probe(black_box(&src), black_box(&order), black_box(19)))
    });
    backend::<splice::lancy::Lancy>(c, "lancy", &src, &order, expected);
    backend::<splice::cranelift::Cranelift>(c, "cranelift", &src, &order, expected);
    backend::<splice::llvm::LlvmManualSimd>(c, "llvm_manual_simd", &src, &order, expected);
}

fn backend<B: Codegen<Output: Executable>>(
    c: &mut Criterion,
    name: &str,
    src: &[i32],
    order: &[i32],
    expected: i32,
) {
    let portable = probe::ir().unwrap();
    let build = || probe::build::<B>(probe::BuildArgs {});
    let compile = || B::compile(&portable);
    let mut group = c.benchmark_group(format!("heap_probe/{name}"));
    super::bench_compile(&mut group, "build", build);
    super::bench_compile(&mut group, "portable", compile);
    for (label, code) in [
        ("call_staged", build().unwrap()),
        ("call_portable", compile().unwrap()),
    ] {
        let call = || {
            // SAFETY: the permutation was constructed from valid indices.
            unsafe {
                code.call_unchecked(probe::CallArgs {
                    src: black_box(src),
                    order: black_box(order),
                    seed: black_box(19),
                })
                .unwrap()
            }
        };
        assert_eq!(call(), expected);
        group.bench_function(label, |b| b.iter(&call));
    }
    group.finish();
}

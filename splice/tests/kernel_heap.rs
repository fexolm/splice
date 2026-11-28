use splice::std::intrinsics::simd::Lane;
use splice::{BuildOptions, CallError, Codegen, Executable, Mode, SignatureError, Trap, kernel};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::ptr;

#[path = "../benches/heap/kernel.rs"]
mod heap_benchmark;
#[cfg(target_arch = "x86_64")]
#[path = "../benches/heap/native.rs"]
mod heap_native;

const ALIGN: usize = 4096;
const OLD: usize = 32;
const NEW: usize = 80;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Events {
    allocated: usize,
    resized: usize,
    freed: usize,
}

#[derive(Clone, Copy)]
enum Growth {
    Move,
    Reuse,
    Fail,
}

thread_local! {
    static ALLOCATOR_MODE: Cell<Option<(Growth, bool)>> = const { Cell::new(None) };
    static ALLOCATIONS: Cell<Events> = const { Cell::new(Events { allocated: 0, resized: 0, freed: 0 }) };
    static DROPS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

struct Allocator;

// SAFETY: the normal path forwards matching arguments to System. For the
// instrumented alignment, every tracked allocation physically reserves 128
// bytes and is allocated and freed with the same layout.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if let Some((_, fail)) = tracked(layout) {
            let mut events = ALLOCATIONS.get();
            events.allocated += 1;
            ALLOCATIONS.set(events);
            if fail {
                return ptr::null_mut();
            }
            // SAFETY: a nonzero layout with the requested alignment.
            return unsafe { System.alloc(test_layout()) };
        }
        // SAFETY: GlobalAlloc's caller guarantees a valid request.
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if let Some((growth, _)) = tracked(layout) {
            let mut events = ALLOCATIONS.get();
            events.resized += 1;
            ALLOCATIONS.set(events);
            if !matches!(new_size, 16 | OLD | NEW) {
                return ptr::null_mut();
            }
            return match growth {
                Growth::Reuse => ptr,
                Growth::Fail => ptr::null_mut(),
                Growth::Move => {
                    // SAFETY: both blocks use test_layout. The new block
                    // is disjoint and the copy is bounded by both sizes.
                    unsafe {
                        let new = System.alloc(test_layout());
                        if !new.is_null() {
                            ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
                            System.dealloc(ptr, test_layout());
                        }
                        new
                    }
                }
            };
        }
        // SAFETY: GlobalAlloc's caller guarantees a live System block.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if tracked(layout).is_some() {
            let mut events = ALLOCATIONS.get();
            events.freed += 1;
            ALLOCATIONS.set(events);
            // SAFETY: the tracked block was allocated with test_layout.
            unsafe { System.dealloc(ptr, test_layout()) };
        } else {
            // SAFETY: GlobalAlloc's caller guarantees a matching layout.
            unsafe { System.dealloc(ptr, layout) };
        }
    }
}

fn tracked(layout: Layout) -> Option<(Growth, bool)> {
    ALLOCATOR_MODE
        .get()
        .filter(|_| layout.align() == ALIGN && matches!(layout.size(), 16 | OLD | NEW))
}

#[global_allocator]
static GLOBAL: Allocator = Allocator;

fn test_layout() -> Layout {
    Layout::from_size_align(128, ALIGN).unwrap()
}

fn recorded<R>(growth: Growth, fail: bool, f: impl FnOnce() -> R) -> (R, Events) {
    struct Disable;
    impl Drop for Disable {
        fn drop(&mut self) {
            ALLOCATOR_MODE.set(None);
        }
    }
    ALLOCATIONS.set(Events::default());
    assert!(ALLOCATOR_MODE.replace(Some((growth, fail))).is_none());
    let _restore = Disable;
    let value = f();
    (value, ALLOCATIONS.get())
}

#[kernel]
fn round_trip(run: bool, size: usize, new_size: usize, value: u64) -> u64 {
    if !run {
        return 1;
    }
    // SAFETY: the caller here supplies valid layouts, keeps both sizes at
    // least eight bytes, and the branches check allocation failure.
    unsafe {
        let layout = std::alloc::Layout::from_size_align_unchecked(size, ALIGN);
        let old = std::alloc::alloc(layout);
        if old.is_null() {
            return 2;
        }
        *old.cast::<u64>() = value;
        let old_addr = old as usize;
        let next = std::alloc::realloc(old, layout, new_size);
        if next.is_null() {
            let result = *old.cast::<u64>() + 3;
            std::alloc::dealloc(old, layout);
            return result;
        }
        let replaced = std::alloc::Layout::from_size_align_unchecked(new_size, ALIGN);
        let last = next.add(new_size - 1);
        *last = 6;
        *last += 1;
        let value = next.cast::<u64>().read() + last.read() as u64;
        let aligned = (next as usize) & (ALIGN - 1) == 0;
        let in_place = next as usize == old_addr;
        std::alloc::dealloc(next, replaced);
        if aligned {
            if in_place { value + 1000 } else { value }
        } else {
            0
        }
    }
}

#[kernel]
fn aliasing(same: bool, index: usize) -> u8 {
    // SAFETY: the constant layout has room for the two used bytes. The
    // caller passes index 0 or 1, and both pointers are checked for null.
    unsafe {
        let layout = std::alloc::Layout::new::<u16>();
        let a = std::alloc::alloc(layout);
        if a.is_null() {
            return 0;
        }
        let b = std::alloc::alloc(layout);
        if b.is_null() {
            std::alloc::dealloc(a, layout);
            return 0;
        }
        let b_view = if same { a.add(index) } else { b.add(index) };
        a.cast::<bool>().write(true);
        b_view.write(22);
        let value = a.read();
        std::alloc::dealloc(b, layout);
        std::alloc::dealloc(a, layout);
        value
    }
}

// Index ranges exercise the induction emitted by the kernel frontend.
#[allow(clippy::needless_range_loop)]
#[kernel]
fn heap_scan(input: &[i32], output: &mut [i32], seed: i32) -> usize {
    // SAFETY: the extra element holds the initial value, allocation failure
    // is handled, and iteration i initializes the element read by i + 1.
    unsafe {
        let layout = std::alloc::Layout::array::<i32>(input.len() + 1).unwrap();
        let allocation = std::alloc::alloc(layout);
        if allocation.is_null() {
            return usize::MAX;
        }
        let p = allocation.cast::<i32>();
        p.write(seed);
        for i in 0..input.len() {
            let sum = p.add(i).read().wrapping_add(input[i]);
            p.add(i + 1).write(sum);
        }
        for i in 0..input.len() {
            output[i] = p.add(i + 1).read();
        }
        std::alloc::dealloc(allocation, layout);
        input.len()
    }
}

#[test]
fn heap_loops_preserve_aliasing_and_the_scalar_tail() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = heap_scan::ir_with_options(options).unwrap();
        for code in [
            heap_scan::build_with_options::<B>(options, heap_scan::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let input = [
                i32::MAX,
                2,
                -7,
                4,
                5,
                -6,
                7,
                8,
                9,
                10,
                -11,
                12,
                13,
                14,
                -15,
                16,
                17,
            ];
            for n in (0..=9).chain([15, 16, 17]) {
                let mut output = [-99; 18];
                // SAFETY: output is long enough and all inputs have valid slice layouts.
                let got = unsafe {
                    code.call_unchecked(heap_scan::CallArgs {
                        input: &input[..n],
                        output: &mut output,
                        seed: 13,
                    })
                };
                assert_eq!(got, Ok(n));
                let mut oracle = [-99; 18];
                assert_eq!(heap_scan(&input[..n], &mut oracle, 13), n);
                assert_eq!(output, oracle, "length {n}");
            }
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[test]
fn heap_simd_gather_matches_wrapping_sum_with_repeated_indices() {
    use heap_benchmark::probe_simd;

    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = probe_simd::ir_with_options(options).unwrap();
        let width = options.target.vector_bytes() / size_of::<i32>();
        let batch = 4 * width;
        let long = 11 * width + 1;
        for code in [
            probe_simd::build_with_options::<B>(options, probe_simd::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            #[repr(align(64))]
            struct Aligned([i32; 11 * splice::target::MAX_VECTOR_BYTES / size_of::<i32>() + 2]);
            let input = Aligned(std::array::from_fn(|i| {
                if i.is_multiple_of(2) {
                    i32::MAX - i as i32
                } else {
                    i32::MIN + i as i32
                }
            }));
            for (source_len, order_len) in [
                (0, 0),
                (1, 0),
                (1, 17),
                (15, 16),
                (16, 15),
                (16, 16),
                (17, 1),
                (17, 17),
                (31, 32),
                (32, 31),
                (33, 35),
                (batch - 1, batch),
                (batch, batch - 1),
                (batch, batch),
                (batch + 1, batch + 1),
                (batch + 1, 1),
                (1, batch + 1),
                (batch + width - 1, batch + width - 1),
                (batch + width, batch + width),
                (batch + width + 1, batch + width + 1),
                (long, long),
            ] {
                let src = &input.0[1..1 + source_len];
                let order = Aligned(std::array::from_fn(|i| match i % 5 {
                    0 => 0,
                    1 => source_len.saturating_sub(1) as i32,
                    _ => ((i * 11 + i / 3) % source_len.max(1)) as i32,
                }));
                let order = &order.0[1..1 + order_len];
                let seed = i32::MAX;
                let expected = order.iter().fold(0i32, |sum, &at| {
                    sum.wrapping_add(src[at as usize].wrapping_add(seed))
                });
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: AVX-512F was detected and each index is valid.
                    assert_eq!(unsafe { heap_native::probe(src, order, seed) }, expected);
                }
                let args = || probe_simd::CallArgs { src, order, seed };
                assert!(matches!(
                    code.call(args()),
                    Err(CallError::Signature(SignatureError::UnsafeKernel))
                ));
                // SAFETY: all indices are in bounds and both lengths fit i32.
                let got = unsafe { code.call_unchecked(args()) };
                assert_eq!(
                    got,
                    Ok(expected),
                    "source length {source_len}, order length {order_len}"
                );
            }

            let src = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
            let order: Vec<_> = (0..9 * width + 1).map(|i| (i / width) as i32).collect();
            // SAFETY: indices range from 0 to 9, and both lengths fit i32.
            let got = unsafe {
                code.call_unchecked(probe_simd::CallArgs {
                    src: &src,
                    order: &order,
                    seed: 0,
                })
            };
            assert_eq!(got, Ok(511 * width as i32 + 512));
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[kernel]
fn heap_simd_round_trip(input: &[i32], indices: &[i32], output: &mut [i32]) -> bool {
    let width = Lane::<i32>::element_width();
    // SAFETY: the caller provides one vector of elements and valid indices.
    // One extra slot lets the vector start a single i32 into the allocation.
    unsafe {
        let layout = std::alloc::Layout::from_size_align((width + 1) * 4, 64).unwrap();
        let allocation = std::alloc::alloc(layout);
        if allocation.is_null() {
            return false;
        }
        let data = allocation.cast::<i32>().add(1);
        Lane::load(input, 0).store_ptr(data);
        let result = Lane::<i32>::gather_ptr(data, Lane::load(indices, 0));
        std::alloc::dealloc(allocation, layout);
        result.store(output, 0);
        true
    }
}

#[test]
fn heap_simd_gather_preserves_each_lane() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = heap_simd_round_trip::ir_with_options(options).unwrap();
        let width = options.target.vector_bytes() / size_of::<i32>();
        let input: Vec<_> = (100..100 + width as i32).collect();
        let indices: Vec<_> = (0..width)
            .map(|i| {
                if i % 3 == 1 {
                    1
                } else {
                    (width - 1 - i) as i32
                }
            })
            .collect();
        let expected: Vec<_> = indices.iter().map(|&i| input[i as usize]).collect();
        for code in [
            heap_simd_round_trip::build_with_options::<B>(
                options,
                heap_simd_round_trip::BuildArgs {},
            )
            .unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let mut output = vec![-1; width + 2];
            // SAFETY: all buffers hold a full vector and each index is in bounds.
            let got = unsafe {
                code.call_unchecked(heap_simd_round_trip::CallArgs {
                    input: &input,
                    indices: &indices,
                    output: &mut output[1..],
                })
            };
            assert_eq!(got, Ok(true));
            assert_eq!(&output[1..=width], expected);
            assert_eq!((output[0], output[width + 1]), (-1, -1));
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[cfg(feature = "llvm")]
#[test]
fn llvm_heap_simd_emits_element_aligned_store_and_vector_gather() {
    let ir = heap_benchmark::probe_simd::ir().unwrap();
    let target = &ir.options().target;
    let lanes = target.vector_bytes() / size_of::<i32>();
    let text = splice::llvm::to_llvm_ir(&ir, target).unwrap();
    let store = format!("store <{lanes} x i32>");
    assert!(
        text.lines()
            .any(|line| line.contains(&store) && line.ends_with("align 4")),
        "{text}"
    );
    assert!(
        text.contains(&format!("llvm.masked.gather.v{lanes}i32")),
        "{text}"
    );
}

#[allow(unused_assignments)]
#[kernel]
fn assignment_order(value: u8) -> u32 {
    // SAFETY: both accesses are initialized and within this allocation.
    unsafe {
        let layout = std::alloc::Layout::new::<u16>();
        let a = std::alloc::alloc(layout);
        if a.is_null() {
            return 0;
        }
        let b = a.add(1);
        *a = 10;
        *b = 20;
        let mut p = a;
        *p += {
            p = b;
            *p = value;
            3
        };
        let result = ((a.read() as u32) << 8) | (b.read() as u32);
        std::alloc::dealloc(a, layout);
        result
    }
}

struct Watch {
    id: i32,
}

impl Drop for Watch {
    fn drop(&mut self) {
        observe(self.id);
    }
}

fn observe(id: i32) {
    DROPS.with(|log| log.borrow_mut().push(id));
}

fn read_log() -> Vec<i32> {
    DROPS.with(|log| std::mem::take(&mut *log.borrow_mut()))
}

#[kernel]
fn child(id: i32, input: &[i32], trap: bool) -> i32 {
    let child_guard = Watch { id };
    if trap {
        return input[input.len()];
    }
    child_guard.id
}

#[kernel]
fn lexical(input: &[i32], abort: bool, stop: bool) -> i32 {
    let outer = Watch { id: 10 };
    {
        let inner = Watch { id: 20 };
        let inner = Watch { id: inner.id + 1 };
        observe(inner.id + 1);
        if stop {
            return inner.id;
        }
    }
    for i in 0..input.len() {
        let iteration = Watch { id: 30 + i as i32 };
        if i == 0 {
            continue;
        }
        if i == 2 {
            break;
        }
        observe(iteration.id + 10);
    }
    child(50, input, abort) + outer.id
}

struct HeapOwner {
    ptr: *mut u8,
    size: usize,
}

impl Drop for HeapOwner {
    fn drop(&mut self) {
        // SAFETY: kernel construction gives this owner the unique allocation.
        unsafe {
            std::alloc::dealloc(
                self.ptr,
                Layout::from_size_align_unchecked(self.size, ALIGN),
            )
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, splice::KernelType)]
struct HeapPoint {
    x: f32,
    y: u8,
}

#[kernel]
fn copy_record_with_guard(input: &[HeapPoint], output: &mut [HeapPoint]) -> u8 {
    // SAFETY: OLD and ALIGN describe a valid layout, and the owner frees
    // the allocation once. The first store initializes the byte we read.
    unsafe {
        let layout = std::alloc::Layout::from_size_align(OLD, ALIGN).unwrap();
        let p = std::alloc::alloc(layout);
        if p.is_null() {
            return 0;
        }
        let owner = HeapOwner { ptr: p, size: OLD };
        *owner.ptr = input[0].y;
        let point = HeapPoint {
            x: 0.5,
            y: *owner.ptr,
        };
        output[0] = point;
        input[1].y
    }
}

#[test]
fn struct_slice_writes_and_heap_cleanup_survive_a_trap() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = copy_record_with_guard::ir_with_options(options).unwrap();
        for code in [
            copy_record_with_guard::build_with_options::<B>(
                options,
                copy_record_with_guard::BuildArgs {},
            )
            .unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let sample = HeapPoint { x: 3.0, y: 17 };
            let untouched = HeapPoint { x: -1.0, y: 0 };
            let input = [sample; 2];
            for (len, expected) in [(1, Err(CallError::Trap(Trap::Bounds))), (2, Ok(17))] {
                let mut output = [untouched; 2];
                let (result, events) = recorded(Growth::Move, false, || {
                    // SAFETY: the kernel owns the allocation and initializes
                    // it before any read. The slice accesses are checked.
                    unsafe {
                        code.call_unchecked(copy_record_with_guard::CallArgs {
                            input: &input[..len],
                            output: &mut output,
                        })
                    }
                });
                assert_eq!(result, expected);
                assert_eq!(output, [HeapPoint { x: 0.5, y: 17 }, untouched]);
                assert_eq!(
                    events,
                    Events {
                        allocated: 1,
                        resized: 0,
                        freed: 1
                    }
                );
            }
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[kernel]
fn guard(size: usize, input: &[i32], fault: bool) -> u8 {
    // SAFETY: the layout is positive and valid for ALIGN in the caller.
    unsafe {
        let p = std::alloc::alloc(std::alloc::Layout::from_size_align(size, ALIGN).unwrap());
        if p.is_null() {
            return 0;
        }
        let owner = HeapOwner { ptr: p, size };
        owner.ptr.write(33);
        if fault {
            let bad = input[input.len()];
            return bad as u8;
        }
        owner.ptr.read()
    }
}

#[kernel]
fn layouts(size: usize, align: usize, array: bool) -> usize {
    if array {
        let layout = std::alloc::Layout::array::<u32>(size).unwrap();
        return layout.size() + layout.align();
    }
    let layout = std::alloc::Layout::from_size_align(size, align).unwrap();
    layout.size()
}

#[test]
fn layout_validation_is_native_on_the_valid_path() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = layouts::ir_with_options(options).unwrap();
        for code in [
            layouts::build_with_options::<B>(options, layouts::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            for (size, align, array, result) in [
                (7, 4, true, Some(32)),
                (11, 8, false, Some(11)),
                (0, 1usize << (usize::BITS - 1), false, Some(0)),
                (0, 0, false, None),
                (12, 3, false, None),
                (isize::MAX as usize, 2, false, None),
                (usize::MAX, 4, true, None),
            ] {
                let actual = code.call(layouts::CallArgs { size, align, array });
                if let Some(expected) = result {
                    assert_eq!(actual, Ok(expected));
                    assert_eq!(layouts(size, align, array), expected);
                } else {
                    assert!(
                        matches!(&actual, Err(CallError::RustPanic(message)) if message.ends_with("LayoutError")),
                        "{actual:?}"
                    );
                }
            }
        }
    }
    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

struct Faulting {
    id: i32,
    fail: bool,
}

impl Drop for Faulting {
    fn drop(&mut self) {
        observe(self.id);
        assert!(!self.fail, "destructor {}", self.id);
    }
}

fn invoke_maybe_panics(id: i32, fire: bool) -> i32 {
    assert!(!fire, "import {id}");
    id
}

#[kernel]
fn cleanup_precedence(out: &mut [i32], action: i32, early_drop_panics: bool) -> i32 {
    let first = Faulting { id: 1, fail: false };
    let second = Faulting {
        id: 2,
        fail: early_drop_panics,
    };
    if action == 0 {
        return second.id;
    }
    out[0] = first.id + 10;
    if action == 1 {
        out[out.len()] = 5;
    }
    if action == 2 {
        return invoke_maybe_panics(2, true);
    }
    {
        let second = Faulting { id: 3, fail: false };
        observe(second.id + 10);
    }
    out[0]
}

#[kernel]
fn labelled(input: &[i32], take_inner: bool) -> i32 {
    let outside = Watch { id: 7 };
    'outer: for i in 0..input.len() {
        let outer = Watch { id: 10 + i as i32 };
        if take_inner {
            for j in 0..input.len() {
                let inner = Watch { id: 20 + j as i32 };
                if i == 0 {
                    continue 'outer;
                }
                if j == 1 {
                    break 'outer;
                }
                observe(inner.id + 20);
            }
        }
        observe(outer.id + 20);
    }
    outside.id
}

struct Callback {
    id: i32,
}

impl Drop for Callback {
    fn drop(&mut self) {
        observe(self.id);
        let nested = child::build::<splice::lancy::Lancy>(child::BuildArgs {}).unwrap();
        assert_eq!(
            nested.call(child::CallArgs {
                id: 62,
                input: &[],
                trap: true
            }),
            Err(CallError::Trap(Trap::Bounds))
        );
        observe(63);
    }
}

struct TypedGuard<T> {
    tag: T,
    a: u16,
    b: i8,
    c: u64,
    d: i32,
}

impl<T> Drop for TypedGuard<T> {
    fn drop(&mut self) {
        let _ = &self.tag;
        observe(self.a as i32 + self.b as i32 + self.c as i32 + self.d);
    }
}

#[kernel]
fn reentrant(id: i32, out: &mut [i32]) -> i32 {
    let outer = Watch { id: 65 };
    let first = Watch { id: 60 };
    let second = Watch { id: 59 };
    let third = Watch { id: 58 };
    let wide: TypedGuard<u64> = TypedGuard {
        tag: 1,
        a: 2,
        b: 3,
        c: 4,
        d: id,
    };
    {
        let inner = Callback { id: 61 };
        out[0] = inner.id;
        out[1] = first.id + second.id + third.id;
    }
    wide.d + outer.id
}

#[test]
fn drops_preserve_error_precedence_and_exit_order() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = cleanup_precedence::ir_with_options(options).unwrap();
        for code in [
            cleanup_precedence::build_with_options::<B>(options, cleanup_precedence::BuildArgs {})
                .unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            for (action, fail, expected, expected_out, log) in [
                (0, false, Ok(2), 0, &[2, 1][..]),
                (
                    0,
                    true,
                    Err(CallError::RustPanic("destructor 2".into())),
                    0,
                    &[2, 1][..],
                ),
                (1, true, Err(CallError::Trap(Trap::Bounds)), 11, &[2, 1][..]),
                (
                    2,
                    true,
                    Err(CallError::RustPanic("import 2".into())),
                    11,
                    &[2, 1][..],
                ),
                (3, false, Ok(11), 11, &[13, 3, 2, 1][..]),
            ] {
                let out = &mut [0];
                assert_eq!(
                    code.call(cleanup_precedence::CallArgs {
                        out,
                        action,
                        early_drop_panics: fail
                    }),
                    expected
                );
                assert_eq!(out[0], expected_out);
                assert_eq!(read_log(), log);
            }
        }

        let ir = labelled::ir_with_options(options).unwrap();
        for code in [
            labelled::build_with_options::<B>(options, labelled::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let input = &[0, 1, 2];
            for (take_inner, log) in [
                (false, &[30, 10, 31, 11, 32, 12, 7][..]),
                (true, &[20, 10, 40, 20, 21, 11, 7][..]),
            ] {
                assert_eq!(code.call(labelled::CallArgs { input, take_inner }), Ok(7));
                assert_eq!(read_log(), log);
                assert_eq!(labelled(input, take_inner), 7);
                assert_eq!(read_log(), log);
            }
        }

        let ir = reentrant::ir_with_options(options).unwrap();
        for code in [
            reentrant::build_with_options::<B>(options, reentrant::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let out = &mut [0, 0];
            assert_eq!(code.call(reentrant::CallArgs { id: 55, out }), Ok(120));
            assert_eq!(read_log(), [61, 62, 63, 64, 58, 59, 60, 65]);
            assert_eq!(*out, [61, 177]);
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[cfg(feature = "llvm")]
#[test]
fn llvm_annotates_only_the_fresh_pointer_results() {
    let function = round_trip::ir().unwrap();
    let text = splice::llvm::to_llvm_ir(&function, &function.options().target).unwrap();
    assert_eq!(
        text.lines()
            .filter(|line| line.contains("call noalias ptr"))
            .count(),
        2,
        "{text}"
    );
    assert_eq!(
        text.lines()
            .filter(|line| line.contains("call ptr inttoptr"))
            .count(),
        2,
        "{text}"
    );
}

#[test]
fn allocator_and_drop_in_every_backend_and_build_mode() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = round_trip::ir_with_options(options).unwrap();
        for code in [
            round_trip::build_with_options::<B>(options, round_trip::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let args = || round_trip::CallArgs {
                run: true,
                size: OLD,
                new_size: NEW,
                value: 100,
            };
            assert!(matches!(
                code.call(args()),
                Err(CallError::Signature(SignatureError::UnsafeKernel))
            ));
            for (growth, fail, run, new_size, expected, counts) in [
                (Growth::Move, false, true, NEW, 107, (1, 1, 1)),
                (Growth::Reuse, false, true, NEW, 1107, (1, 1, 1)),
                (Growth::Reuse, false, true, 16, 1107, (1, 1, 1)),
                (Growth::Fail, false, true, NEW, 103, (1, 1, 1)),
                (Growth::Move, true, true, NEW, 2, (1, 0, 0)),
                (Growth::Move, false, false, NEW, 1, (0, 0, 0)),
            ] {
                let expected_events = Events {
                    allocated: counts.0,
                    resized: counts.1,
                    freed: counts.2,
                };
                let oracle = recorded(growth, fail, || round_trip(run, OLD, new_size, 100));
                assert_eq!(oracle, (expected, expected_events));
                let actual = recorded(growth, fail, || {
                    // SAFETY: both layouts and all reads and writes are valid.
                    unsafe {
                        code.call_unchecked(round_trip::CallArgs {
                            run,
                            new_size,
                            ..args()
                        })
                    }
                    .unwrap()
                });
                assert_eq!(actual, oracle);
            }
        }

        let ir = aliasing::ir_with_options(options).unwrap();
        for code in [
            aliasing::build_with_options::<B>(options, aliasing::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            for (same, index, expected) in [(false, 0, 1), (true, 0, 22), (true, 1, 1)] {
                // SAFETY: the index is within both allocations.
                let got =
                    unsafe { code.call_unchecked(aliasing::CallArgs { same, index }) }.unwrap();
                assert_eq!(got, expected);
                assert_eq!(got, aliasing(same, index));
            }
        }

        let ir = lexical::ir_with_options(options).unwrap();
        for code in [
            lexical::build_with_options::<B>(options, lexical::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let input = [1, 2, 3];
            for (abort, stop, expected, log) in [
                (
                    false,
                    false,
                    Ok(60),
                    &[22, 21, 20, 30, 41, 31, 32, 50, 10][..],
                ),
                (false, true, Ok(21), &[22, 21, 20, 10][..]),
                (
                    true,
                    false,
                    Err(CallError::Trap(Trap::Bounds)),
                    &[22, 21, 20, 30, 41, 31, 32, 50, 10][..],
                ),
            ] {
                assert_eq!(
                    code.call(lexical::CallArgs {
                        input: &input,
                        abort,
                        stop
                    }),
                    expected
                );
                assert_eq!(read_log(), log);
                if let Ok(expected) = expected {
                    assert_eq!(lexical(&input, abort, stop), expected);
                    assert_eq!(read_log(), log);
                }
            }
        }

        let ir = guard::ir_with_options(options).unwrap();
        for code in [
            guard::build_with_options::<B>(options, guard::BuildArgs {}).unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            for (fault, expected) in [(false, Ok(33)), (true, Err(CallError::Trap(Trap::Bounds)))] {
                let (result, events) = recorded(Growth::Move, false, || {
                    // SAFETY: the size is positive and the owner keeps its pointer live.
                    unsafe {
                        code.call_unchecked(guard::CallArgs {
                            size: OLD,
                            input: &[1],
                            fault,
                        })
                    }
                });
                assert_eq!(result, expected);
                assert_eq!(
                    events,
                    Events {
                        allocated: 1,
                        resized: 0,
                        freed: 1
                    }
                );
            }
        }

        let ir = assignment_order::ir_with_options(options).unwrap();
        for code in [
            assignment_order::build_with_options::<B>(options, assignment_order::BuildArgs {})
                .unwrap(),
            B::compile_with_options(&ir, options).unwrap(),
        ] {
            let value = 40;
            // SAFETY: all accesses are inside a live two-byte allocation.
            let got = unsafe { code.call_unchecked(assignment_order::CallArgs { value }) };
            assert_eq!(got, Ok((10 << 8) | 43));
            assert_eq!(got, Ok(assignment_order(value)));
        }
    }

    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

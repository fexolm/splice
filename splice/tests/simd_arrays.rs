use splice::hir::{Instr, SimdOp};
use splice::std::intrinsics::simd::Lane;
use splice::{BuildError, BuildOptions, CallError, Codegen, Executable, Mode, Trap, kernel};

const SLOTS: usize = 2;
const UNTOUCHED: i64 = -999;

#[kernel(print)]
fn carry(#[comptime] slot: usize, src: &[i64], dst: &mut [i64]) {
    let width = Lane::<i64>::element_width();
    let zero = Lane::<i64>::splat(0);
    let full = Lane::<i64>::first_n(width);
    let mut values: [Lane<i64>; SLOTS] = [Lane::splat(0); SLOTS];
    let mut flags = [full, !full];
    let mut offset = 0;
    while offset + width <= src.len() {
        let input = Lane::<i64>::load(src, offset);
        let previous = values[1];
        values[comptime!(slot)] = values[1] + input;
        values[0] += previous;
        flags[slot] = flags[slot] | input.simd_gt(zero);
        offset += width;
    }
    values[0].store_select(dst, 0, flags[0]);
    values[1].store_select(dst, width, flags[1]);
}

// The control specializes the update to slot 1 using ordinary mutable SIMD locals.
#[kernel]
fn named_carry(src: &[i64], dst: &mut [i64]) {
    let width = Lane::<i64>::element_width();
    let zero = Lane::<i64>::splat(0);
    let full = Lane::<i64>::first_n(width);
    let initial = Lane::<i64>::splat(0);
    let mut left = initial;
    let mut right = initial;
    let mut active = !full;
    let mut offset = 0;
    while offset + width <= src.len() {
        let input = Lane::<i64>::load(src, offset);
        let previous = right;
        right += input;
        left += previous;
        active = active | input.simd_gt(zero);
        offset += width;
    }
    left.store_select(dst, 0, full);
    right.store_select(dst, width, active);
}

fn reference(slot: usize, width: usize, src: &[i64]) -> Vec<i64> {
    let mut dst = vec![UNTOUCHED; SLOTS * width];
    for lane in 0..width {
        let mut totals = [0; SLOTS];
        let mut right_active = false;
        for block in src.chunks_exact(width) {
            let previous = totals[1];
            let input = block[lane];
            totals[slot] = previous + input;
            totals[0] += previous;
            right_active |= slot == 1 && input > 0;
        }
        dst[lane] = totals[0];
        if right_active {
            dst[width + lane] = totals[1];
        }
    }
    dst
}

fn check<B: Codegen<Output: Executable>>() {
    for mode in [Mode::Release, Mode::Debug] {
        let options = BuildOptions::host(mode).unwrap();
        let width = options.target.vector_bytes() / size_of::<i64>();
        // Positive and negative lanes with separate values in each iteration.
        let rows: Vec<_> = (0..3 * width)
            .map(|i| {
                if i % 2 == 0 {
                    2 + i as i64
                } else {
                    -2 - i as i64
                }
            })
            .collect();
        let control_ir = named_carry::ir_with_options(options).unwrap();
        let control = B::compile(&control_ir).unwrap();
        for slot in 0..SLOTS {
            let ir = carry::ir_with_options(options, slot).unwrap();
            assert_eq!(
                splice_testkit::simd_ops(&ir),
                splice_testkit::simd_ops(&control_ir),
                "both forms must only access the input and output slices"
            );
            assert!(ir.instructions().iter().all(|op| !matches!(
                op,
                Instr::Load { .. }
                    | Instr::Store { .. }
                    | Instr::LoadField { .. }
                    | Instr::StoreField { .. }
                    | Instr::RawMemory { .. }
            )));
            let direct =
                carry::build_with_options::<B>(options, carry::BuildArgs { slot }).unwrap();
            let portable = B::compile(&ir).unwrap();
            for src in [&rows[..0], &rows[..]] {
                let expected = reference(slot, width, src);
                if slot == 1 {
                    let mut dst = vec![UNTOUCHED; SLOTS * width];
                    control
                        .call(named_carry::CallArgs { src, dst: &mut dst })
                        .unwrap();
                    assert_eq!(dst, expected);
                }
                for code in [&direct, &portable] {
                    let mut dst = vec![UNTOUCHED; SLOTS * width];
                    code.call(carry::CallArgs { src, dst: &mut dst }).unwrap();
                    assert_eq!(dst, expected, "{mode:?}, slot {slot}, {src:?}");

                    if slot == 1 && !src.is_empty() {
                        // The first store must survive a fault in the second one.
                        let mut short = vec![UNTOUCHED; width];
                        assert_eq!(
                            code.call(carry::CallArgs {
                                src,
                                dst: &mut short,
                            }),
                            Err(CallError::Trap(Trap::Bounds))
                        );
                        assert_eq!(short, expected[..width]);
                    }
                }
            }
        }
        for error in [
            carry::ir_with_options(options, SLOTS).err().unwrap(),
            carry::build_with_options::<B>(options, carry::BuildArgs { slot: SLOTS })
                .err()
                .unwrap(),
        ] {
            assert!(
                matches!(&error, BuildError::Staging(message) if message.contains("SIMD array index is out of bounds")),
                "{error:?}"
            );
        }
    }
}

#[test]
fn simd_array_elements_are_independent_mutable_registers() {
    let listing = carry::print(1).unwrap();
    assert!(listing.contains("store_select"), "{listing}");
    assert!(!listing.contains("comptime"), "{listing}");
    let ir = carry::ir(1).unwrap();
    assert_eq!(
        splice_testkit::simd_ops(&ir)
            .iter()
            .filter(|inst| inst.op.info().memory.is_some())
            .map(|inst| inst.op)
            .collect::<Vec<_>>(),
        [
            SimdOp::Load(ir.param_slice(0)),
            SimdOp::StoreSelect(ir.param_slice(1)),
            SimdOp::StoreSelect(ir.param_slice(1)),
        ]
    );
    splice_testkit::each_backend!(B => check::<B>());
}

#[kernel]
fn empty(#[comptime] slot: usize) -> i64 {
    let slots: [Lane<i64>; 0] = [];
    slots[slot].reduce_sum()
}

#[test]
fn empty_simd_array_has_no_valid_index() {
    for error in [
        empty::ir(0).unwrap_err(),
        empty::build::<splice::lancy::Lancy>(empty::BuildArgs { slot: 0 })
            .err()
            .unwrap(),
    ] {
        assert!(
            matches!(&error, BuildError::Staging(message) if message == "SIMD array index is out of bounds"),
            "{error:?}"
        );
    }
}

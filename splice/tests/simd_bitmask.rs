use splice::hir::{Simd, SimdOp};
use splice::std::intrinsics::simd::{Lane, LaneElement, Mask};
use splice::{BuildOptions, Codegen, Executable, Mode};
use std::fmt::Debug;

#[splice::kernel]
fn packed_masks<T: LaneElement>(
    bits: u64,
    tail: usize,
    values: &[T],
    flags: &[T],
    output: &mut [T],
    packed: &mut [u64],
) {
    let active = Mask::<T>::from_bitmask(bits);
    let zero = Lane::<T>::splat(T::ZERO);
    Lane::<T>::load_select(values, 0, active, zero).store_select(output, 1, active);
    let copied = active;
    let edges = Mask::<T>::from_bitmask(0x8000_0000_0000_0001);
    let nonzero = Lane::<T>::load(flags, 0).simd_ne(zero);
    packed[0] = nonzero.to_bitmask();
    packed[1] = active.to_bitmask();
    packed[2] = Lane::<T>::first_n(tail).to_bitmask();
    packed[3] = (copied ^ edges).to_bitmask();
    packed[4] = if active.any() { 1 } else { 0 };
}

fn low_bits(lanes: usize) -> u64 {
    if lanes == u64::BITS as usize {
        u64::MAX
    } else {
        (1 << lanes) - 1
    }
}

fn check<T: LaneElement + TryFrom<u8, Error: Debug>, B: Codegen<Output: Executable>>() {
    for mode in [Mode::Release, Mode::Debug] {
        let options = BuildOptions::host(mode).unwrap();
        let lanes = options.target.vector_bytes() / size_of::<T>();
        let width_mask = low_bits(lanes);
        let last = 1 << (lanes - 1);
        let sparse = (0x42d1_0230_4080_c129 & width_mask) | last;
        let values: Vec<_> = (1..=lanes as u8).map(|x| T::try_from(x).unwrap()).collect();
        let sentinel = T::try_from(99).unwrap();

        let ir = packed_masks::ir_with_options::<T>(options).unwrap();
        let ops = splice_testkit::simd_ops(&ir);
        for op in [SimdOp::MaskFromBitmask, SimdOp::MaskToBitmask] {
            assert!(ops.contains(&Simd {
                element: T::TYPE,
                op,
            }));
        }
        let direct =
            packed_masks::build_with_options::<B, T>(options, packed_masks::BuildArgs {}).unwrap();
        let portable = B::compile(&ir).unwrap();

        let mut cases = vec![
            (0, 0, 0),
            (!width_mask, sparse, 1),
            (1, u64::MAX, lanes - 1),
            (last, 1, lanes),
            (sparse, last, lanes + 5),
            (u64::MAX, !sparse, usize::MAX),
        ];
        if size_of::<T>() == 1 {
            // Straddle each 8-bit group, 128-bit chunk and 256-bit half.
            cases.extend([7, 8, 15, 16, 23, 24, 31, 32, 47, 48, 63].map(|i| {
                let bit = 1 << i;
                (bit, bit, i)
            }));
        }
        for (bits, flags, tail) in cases {
            let flags_values: Vec<_> = (0..lanes)
                .map(|i| {
                    if flags & (1 << i) != 0 {
                        values[i]
                    } else {
                        T::ZERO
                    }
                })
                .collect();
            let input_len = (u64::BITS - (bits & width_mask).leading_zeros()) as usize;
            let mut expected = vec![sentinel; lanes + 2];
            for (i, &value) in values.iter().enumerate() {
                if bits & (1 << i) != 0 {
                    expected[i + 1] = value;
                }
            }
            let expected_packed = [
                flags & width_mask,
                bits & width_mask,
                low_bits(tail.min(lanes)),
                (bits ^ 0x8000_0000_0000_0001) & width_mask,
                u64::from(bits & width_mask != 0),
                0x1234,
            ];
            for kernel in [&direct, &portable] {
                let mut output = vec![sentinel; lanes + 2];
                let mut packed = [0x1234; 6];
                kernel
                    .call(packed_masks::CallArgs {
                        bits,
                        tail,
                        values: &values[..input_len],
                        flags: &flags_values,
                        output: &mut output,
                        packed: &mut packed,
                    })
                    .unwrap();
                assert_eq!(output, expected, "import {bits:#018x} for {:?}", T::TYPE);
                assert_eq!(packed, expected_packed, "export masks for {:?}", T::TYPE);
            }
        }
    }
}

#[test]
fn packed_masks_map_low_bits_to_low_lanes_at_every_element_width() {
    splice_testkit::each_backend!(B => {
        check::<i8, B>();
        check::<u8, B>();
        check::<i16, B>();
        check::<u16, B>();
        check::<i32, B>();
        check::<u32, B>();
        check::<i64, B>();
        check::<f32, B>();
        check::<f64, B>();
    });
}

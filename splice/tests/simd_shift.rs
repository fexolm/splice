use core::ops::Shr;
use splice::hir::{ScalarType, Simd, SimdOp};
use splice::std::intrinsics::simd::{Lane, Mask};
use splice::{BuildOptions, CallError, Codegen, Executable, Mode, Trap, kernel};

#[kernel]
fn signed_high_words(input: &[i64], active: u64, out: &mut [i64], roundtrip: &mut [i64]) {
    let mask = Mask::<i64>::from_bitmask(active);
    let signed = Lane::<i64>::load_select(input, 0, mask, Lane::<i64>::splat(-1));
    let bits = signed.cast::<u64>();
    (bits >> Lane::<u64>::splat(32)).cast::<i64>().store(out, 0);
    bits.cast::<i64>().store(roundtrip, 0);
}

#[test]
fn signed_unsigned_qword_casts_preserve_bits() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = signed_high_words::ir_with_options(options).unwrap();
        let direct =
            signed_high_words::build_with_options::<B>(options, signed_high_words::BuildArgs {})
                .unwrap();
        let portable = B::compile(&ir).unwrap();
        let width = options.target.vector_bytes() / size_of::<i64>();
        let patterns = [i64::MIN, -0x1234_5678_1234_5678, i64::MAX, 0, i64::MIN + 1];
        for code in [&direct, &portable] {
            for start in 0..patterns.len() {
                let input: Vec<_> = (0..width - 1)
                    .map(|lane| patterns[(start + lane) % patterns.len()])
                    .collect();
                let mut out = vec![0; width];
                let mut roundtrip = vec![0; width];
                code.call(signed_high_words::CallArgs {
                    input: &input,
                    active: (1 << input.len()) - 1,
                    out: &mut out,
                    roundtrip: &mut roundtrip,
                })
                .unwrap();
                let expected: Vec<_> = input.into_iter().chain([-1]).collect();
                assert_eq!(roundtrip, expected);
                assert_eq!(
                    out,
                    expected
                        .iter()
                        .map(|&x| ((x as u64) >> 32) as i64)
                        .collect::<Vec<_>>()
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
fn shift_lanes(
    words: &[u32],
    word_counts: &[u32],
    words_out: &mut [u32],
    qwords: &[u64],
    qword_counts: &[u64],
    qwords_out: &mut [u64],
) {
    let words = Lane::<u32>::load(words, 0);
    let word_counts = Lane::<u32>::load(word_counts, 0);
    (words >> word_counts).store(words_out, 1);
    let word_width = Lane::<u32>::element_width();
    (words >> 1u32).store(words_out, word_width + 1);
    words.shr(1u32).store(words_out, 2 * word_width + 1);
    <Lane<u32> as Shr<u32>>::shr(words, 1).store(words_out, 3 * word_width + 1);
    let qwords = Lane::<u64>::load(qwords, 0);
    let qword_counts = Lane::<u64>::load(qword_counts, 0);
    (qwords >> qword_counts).store(qwords_out, 1);
    qwords
        .shr(qword_counts)
        .store(qwords_out, Lane::<u64>::element_width() + 1);
}

fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
    let ir = shift_lanes::ir_with_options(options).unwrap();
    let shifts: Vec<_> = splice_testkit::simd_ops(&ir)
        .into_iter()
        .filter(|inst| matches!(inst.op, SimdOp::ShrVar | SimdOp::Shr(_)))
        .collect();
    let shift = |element, op| Simd { element, op };
    assert_eq!(
        shifts,
        [
            shift(ScalarType::U32, SimdOp::ShrVar),
            shift(ScalarType::U32, SimdOp::Shr(1)),
            shift(ScalarType::U32, SimdOp::Shr(1)),
            shift(ScalarType::U32, SimdOp::Shr(1)),
            shift(ScalarType::U64, SimdOp::ShrVar),
            shift(ScalarType::U64, SimdOp::ShrVar),
        ]
    );

    let direct = shift_lanes::build_with_options::<B>(options, shift_lanes::BuildArgs {}).unwrap();
    let portable = B::compile(&ir).unwrap();
    let word_len = options.target.vector_bytes() / size_of::<u32>();
    let qword_len = options.target.vector_bytes() / size_of::<u64>();
    let words: Vec<_> = (0..word_len).map(|i| 0x8000_0040 + i as u32).collect();
    let qwords: Vec<_> = (0..qword_len)
        .map(|i| 0x8000_0000_0000_0040 + i as u64)
        .collect();
    let expected_immediate: Vec<_> = words.iter().map(|value| value >> 1).collect();
    let word_patterns = [0, 1, 31, 32, 33, u32::MAX, 9, 65];
    let qword_patterns = [0, 3, 63, 64, 65, u64::MAX, (1 << 63) | 17, 128];

    for start in 0..word_patterns.len() {
        let word_counts: Vec<_> = (0..word_len)
            .map(|lane| word_patterns[(start + lane) % word_patterns.len()])
            .collect();
        let qword_counts: Vec<_> = (0..qword_len)
            .map(|lane| qword_patterns[(start + lane) % qword_patterns.len()])
            .collect();
        let expected_words: Vec<_> = words
            .iter()
            .zip(&word_counts)
            .map(|(&value, &count)| value.wrapping_shr(count))
            .collect();
        let expected_qwords: Vec<_> = qwords
            .iter()
            .zip(&qword_counts)
            .map(|(&value, &count)| value >> (count % u64::from(u64::BITS)))
            .collect();

        for code in [&direct, &portable] {
            let mut words_out = vec![0xab; 4 * word_len + 2];
            let mut qwords_out = vec![0xcd; 2 * qword_len + 2];
            code.call(shift_lanes::CallArgs {
                words: &words,
                word_counts: &word_counts,
                words_out: &mut words_out,
                qwords: &qwords,
                qword_counts: &qword_counts,
                qwords_out: &mut qwords_out,
            })
            .unwrap();
            assert_eq!(words_out[1..=word_len], expected_words);
            for result in words_out[word_len + 1..=4 * word_len].chunks_exact(word_len) {
                assert_eq!(result, expected_immediate);
            }
            assert_eq!(qwords_out[1..=qword_len], expected_qwords);
            assert_eq!(qwords_out[qword_len + 1..=2 * qword_len], expected_qwords);
            assert_eq!([words_out[0], words_out[4 * word_len + 1]], [0xab; 2]);
            assert_eq!([qwords_out[0], qwords_out[2 * qword_len + 1]], [0xcd; 2]);
        }
    }
}

#[test]
fn unsigned_lane_shifts_wrap_each_count_and_zero_fill() {
    for mode in [Mode::Debug, Mode::Release] {
        let options = BuildOptions::host(mode).unwrap();
        splice_testkit::each_backend!(B => check::<B>(options));
    }
}

#[kernel]
fn gather_qwords(input: &[u64], indices: &[u64], count: usize, out: &mut [u64]) {
    let active = Lane::<u64>::first_n(count);
    let indices = Lane::<u64>::load(indices, 0);
    Lane::gather_select(input, active, indices, Lane::<u64>::splat(9)).store(out, 0);
}

#[test]
fn unsigned_qword_indices_preserve_high_bits_until_bounds_check() {
    fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
        let ir = gather_qwords::ir_with_options(options).unwrap();
        let direct =
            gather_qwords::build_with_options::<B>(options, gather_qwords::BuildArgs {}).unwrap();
        let portable = B::compile(&ir).unwrap();
        let lanes = options.target.vector_bytes() / size_of::<u64>();
        let mut indices = vec![1 << 63; lanes];
        indices[0] = 0;
        for code in [&direct, &portable] {
            let mut out = vec![99; lanes];
            assert_eq!(
                code.call(gather_qwords::CallArgs {
                    input: &[7],
                    indices: &indices,
                    count: 2,
                    out: &mut out,
                }),
                Err(CallError::Trap(Trap::Bounds))
            );
            assert_eq!(out, vec![99; lanes]);

            code.call(gather_qwords::CallArgs {
                input: &[7],
                indices: &indices,
                count: 1,
                out: &mut out,
            })
            .unwrap();
            assert_eq!(out[0], 7);
            assert!(out[1..].iter().all(|&value| value == 9));
        }
    }
    let options = BuildOptions::host(Mode::Release).unwrap();
    splice_testkit::each_backend!(B => check::<B>(options));
}

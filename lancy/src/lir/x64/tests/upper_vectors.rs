//! Register pressure and mixed encodings on the fixed AVX-512 target.
use crate::{
    CompileOptions, Inlining, Kernel,
    hir::{Binary, Function, Lane, Op, Scale, Terminator, Type, Value},
    lir::TargetInst,
};
use iced_x86::{Decoder, DecoderOptions, OpKind, Register};
use regalloc2::RegClass;
use splice_target::{CallingConvention, Profile, Target};
use std::sync::Arc;

const VECTORS: usize = 18;
const LANES: usize = 8;
const WORDS: usize = VECTORS * LANES;

fn append(f: &mut Function, op: Op) -> Value {
    f.append(f.entry(), op).unwrap()
}

fn offset(f: &mut Function, base: Value, words: usize) -> Value {
    let words = append(f, Op::Const(words as i32));
    append(f, Op::PtrOffset(base, words, Scale::Eight))
}

/// Keep each input live across the lane-wise sum and use it again in its
/// own output. An inserted operation runs between that sum and the stores.
fn pressure(extra: impl FnOnce(&mut Function, Value, Value) -> Value) -> Function {
    let mut f = Function::new(&[Type::Ptr, Type::Ptr], Type::I32);
    let block = f.entry();
    let [src, dst] = f.params(block).try_into().unwrap();
    let inputs: [Value; VECTORS] = std::array::from_fn(|index| {
        let ptr = offset(&mut f, src, index * LANES);
        append(&mut f, Op::Load(Type::Vector(Lane::I64), ptr))
    });
    let sum = inputs[1..].iter().fold(inputs[0], |sum, &value| {
        append(&mut f, Op::Bin(Binary::Add, sum, value))
    });
    let result = extra(&mut f, src, dst);
    for (index, value) in inputs.into_iter().enumerate() {
        let addr = offset(&mut f, dst, index * LANES);
        let value = append(&mut f, Op::Bin(Binary::Add, sum, value));
        f.append_inst(block, Op::Store(addr, value)).unwrap();
    }
    f.set_terminator(block, Terminator::Return(result));
    f
}

fn avx512(convention: CallingConvention) -> Target {
    Target::from_profile(Profile::Avx512)
        .unwrap()
        .with_calling_convention(convention)
        .unwrap()
}

fn emit(function: &Function, target: &Target) -> Vec<iced_x86::Instruction> {
    let source = function.verified_module().unwrap();
    let code = crate::jit::optimize_and_lower(&source, Inlining::Never, target.arch(), |module| {
        super::super::emit::emit(target, module, false, &mut |_| {})
    })
    .unwrap();
    let instructions = Decoder::new(64, &code.bytes[..code.text_len], DecoderOptions::NONE)
        .into_iter()
        .collect::<Vec<_>>();
    assert!(instructions.iter().all(|inst| !inst.is_invalid()));
    instructions
}

fn uses_upper_zmm(instructions: &[iced_x86::Instruction]) -> bool {
    instructions.iter().any(|inst| {
        (0..inst.op_count()).any(|index| {
            let reg = inst.op_register(index);
            (Register::ZMM16..=Register::ZMM31).contains(&reg)
        }) || (Register::ZMM16..=Register::ZMM31).contains(&inst.memory_index())
    })
}

fn full_width_spills(instructions: &[iced_x86::Instruction]) -> usize {
    instructions
        .iter()
        .filter(|inst| {
            inst.op_kinds().any(|kind| kind == OpKind::Memory)
                && inst.memory_base() == Register::R11
                && inst.memory_size().size() == 64
        })
        .count()
}

fn exercise(function: &Function, target: Target, regions: usize, result: u64) {
    if target.check_execution().is_err() {
        return;
    }
    let options = CompileOptions::new(target).with_inlining(Inlining::Never);
    let code = Kernel::compile(function, &options).unwrap();
    let mut input: Vec<_> = (0..regions * WORDS)
        .map(|i| (i as u64).wrapping_mul(0x1023_4567_89ab_cdef))
        .collect();
    // Some cases cast the first input word from f64 to i32. Give every
    // region the same scalar result while keeping the rest of its lanes distinct.
    for region in input.chunks_exact_mut(WORDS) {
        region[0] = 3.75f64.to_bits();
    }
    let mut output = vec![0; input.len()];
    // SAFETY: the initialized arrays are disjoint and cover every fixed vector
    // load and store on this path, including those in an outlined callee.
    let got =
        unsafe { code.call_word(&[input.as_ptr() as u64, output.as_mut_ptr() as u64]) }.unwrap();
    assert_eq!(got, result);
    for (input, output) in input.chunks_exact(WORDS).zip(output.chunks_exact(WORDS)) {
        for lane in 0..LANES {
            let sum = input[lane..]
                .iter()
                .step_by(LANES)
                .copied()
                .fold(0u64, u64::wrapping_add);
            for index in (lane..WORDS).step_by(LANES) {
                assert_eq!(output[index], input[index].wrapping_add(sum));
            }
        }
    }
}

#[test]
fn upper_zmm_registers_avoid_spilling_eighteen_live_vectors() {
    let f = pressure(|f, _, _| append(f, Op::Const(0)));
    for convention in [CallingConvention::SysV, CallingConvention::Win64] {
        let target = avx512(convention);
        let code = emit(&f, &target);
        assert!(uses_upper_zmm(&code), "{convention:?}");
        assert_eq!(full_width_spills(&code), 0, "{convention:?}");
        exercise(&f, target, 1, 0);
    }
}

fn scalar_cast(f: &mut Function, src: Value) -> Value {
    let scalar = append(f, Op::Load(Type::F64, src));
    append(f, Op::Cast(Type::I32, scalar))
}

#[test]
fn low_only_scalar_encoding_constrains_registers_in_a_wide_function() {
    let f = pressure(|f, src, _| scalar_cast(f, src));
    for convention in [CallingConvention::SysV, CallingConvention::Win64] {
        let target = avx512(convention);
        let code = emit(&f, &target);
        assert!(!uses_upper_zmm(&code), "{convention:?}");
        assert!(full_width_spills(&code) > 0, "{convention:?}");
        exercise(&f, target, 1, 3);
    }
}

#[test]
fn win64_without_avx512vl_keeps_the_lower_register_pool() {
    let f = pressure(|f, _, _| append(f, Op::Const(0)));
    let default = avx512(CallingConvention::Win64);
    let mut features = default.x86().unwrap();
    features.vl = false;
    let target = Target::x86_64(features, 64)
        .unwrap()
        .with_calling_convention(CallingConvention::Win64)
        .unwrap();
    let code = emit(&f, &target);
    assert!(!uses_upper_zmm(&code));
    exercise(&f, target, 1, 0);
}

#[test]
fn low_only_caller_propagates_its_callees_upper_register_clobbers() {
    use crate::lir::x64::{Machine, abi::vectors, compile::compile, inst::Inst};

    let leaf = Arc::new(pressure(|f, _, _| append(f, Op::Const(0))));
    let mut middle = Function::new(&[Type::Ptr, Type::Ptr], Type::I32);
    let block = middle.entry();
    let [src, dst] = middle.params(block).try_into().unwrap();
    let converted = scalar_cast(&mut middle, src);
    let site = middle.add_call(leaf, &[src, dst]);
    let called = append(&mut middle, Op::Call(site));
    let result = append(&mut middle, Op::Bin(Binary::Add, converted, called));
    middle.set_terminator(block, Terminator::Return(result));
    let middle = Arc::new(middle);

    let f = pressure(|f, src, dst| {
        let src = offset(f, src, WORDS);
        let dst = offset(f, dst, WORDS);
        let site = f.add_call(middle.clone(), &[src, dst]);
        append(f, Op::Call(site))
    });

    for convention in [CallingConvention::SysV, CallingConvention::Win64] {
        let target = avx512(convention);
        let source = f.verified_module().unwrap();
        let root = source.call_graph.root();
        let mid = source.call_graph.callees(root)[0];
        let leaf = source.call_graph.callees(mid)[0];
        let module = compile(Machine::new(&target), source, &mut |_| {}).unwrap();
        let upper = module.functions[leaf].written & vectors(16, 32);
        assert!(!upper.is_empty(RegClass::Vector), "{convention:?}");
        let caller = &module.functions[root].body;
        let call = caller
            .insts()
            .iter()
            .find(|inst| matches!(inst, Inst::Call { .. }))
            .unwrap();
        let actual = call.clobbers(caller.machine(), caller.details());
        assert_eq!(actual & upper, upper, "{convention:?}");
        exercise(&f, target, 2, 3);
    }
}

#[test]
fn host_calls_clobber_all_upper_vector_registers() {
    use crate::hir::RustFunction;
    use crate::lir::x64::{Machine, abi::vectors, compile::compile, inst::Inst};

    unsafe extern "C" fn echo(_: *mut u8, value: u32, _: *mut u8, _: i32) -> i64 {
        i64::from(value)
    }
    static ECHO: RustFunction = RustFunction {
        name: "echo",
        entry: echo,
    };

    let f = pressure(|f, src, _| {
        let value = append(f, Op::Const(7));
        let zero = append(f, Op::Const(0));
        append(f, Op::RustCall(&ECHO, [src, value, src, zero]))
    });
    let target = Target::from_profile(Profile::Avx512).unwrap();
    let source = f.verified_module().unwrap();
    let root = source.call_graph.root();
    let module = compile(Machine::new(&target), source, &mut |_| {}).unwrap();
    let body = &module.functions[root].body;
    let call = body
        .insts()
        .iter()
        .find(|inst| matches!(inst, Inst::RustCall(..)))
        .unwrap();
    let upper = vectors(16, 32);
    assert_eq!(call.clobbers(body.machine(), body.details()) & upper, upper);
    exercise(&f, target, 1, 7);
}

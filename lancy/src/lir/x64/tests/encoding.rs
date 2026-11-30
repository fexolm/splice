//! Encoding and layout choices of emitted code: VEX forms and `vzeroupper`
//! with AVX (X64-02), spill widths (X64-08), and the constant pool (X64-16).
use crate::hir::{Function, Op, Terminator, Type, Value};
use iced_x86::{Decoder, DecoderOptions, EncodingKind};
use splice_target::{Profile, Target};

unsafe extern "C" fn double(_: *mut u8, value: u32, _: *mut u8, _: i32) -> i64 {
    i64::from(value.wrapping_mul(2))
}

static DOUBLE: crate::hir::RustFunction = crate::hir::RustFunction {
    name: "double",
    entry: double,
};

/// The listing of `text` compiled for `profile`.
fn listing(text: &str, profile: Profile) -> String {
    target_listing(text, Target::from_profile(profile).unwrap())
}

fn target_listing(text: &str, target: Target) -> String {
    let f = crate::hir::text::parse(text, &[&DOUBLE]).unwrap();
    let code =
        crate::lir::x64::emit::emit(&target, f.verified_module().unwrap(), false, &mut |_| {})
            .unwrap_or_else(|e| panic!("{e:?}"));
    super::disassembly::disassemble(&code.bytes[..code.text_len]).unwrap()
}

#[test]
fn unsigned_variable_right_shifts_use_packed_avx_instructions() {
    let fixture = include_str!("../../../../filetests/passes/packed-logical-shifts.lancy")
        .lines()
        .filter(|line| !line.starts_with('@'))
        .collect::<Vec<_>>()
        .join("\n");
    let mut cases = fixture.split("\n---\n");
    for mnemonic in ["vpsrlvd", "vpsrlvq"] {
        let hir = cases.next().unwrap();
        for profile in [Profile::Avx2, Profile::Avx512] {
            let code = listing(hir, profile);
            assert!(code.contains(mnemonic), "{profile:?}: {code}");
            assert!(!code.contains(" call "), "{profile:?}: {code}");
        }
    }
    assert!(cases.next().is_none());
}

#[test]
fn avx512_dynamic_qword_extract_keeps_the_source_in_registers() {
    let code = listing(
        "fn main(src:ptr kept:ptr index:i32) -> i64
  input = load vec.i64 src
  one = literal i64 1
  ones = splat one
  values = add input ones
  last = const 7
  wrapped = and index last
  selected = extract values wrapped
  store kept values
  ret selected
",
        Profile::Avx512,
    );
    assert!(code.contains(" vpermq zmm"), "{code}");
    assert!(code.contains(" vmovq "), "{code}");
    assert!(
        !code
            .lines()
            .any(|line| line.contains("[rsp") && line.contains("zmm")),
        "{code}"
    );
}

#[test]
fn avx_code_clears_upper_vector_state_before_host_calls_and_return() {
    use Profile;
    // A Rust call and the numeric fallback (`sin`) both enter host code.
    let text = "fn main(x:f64 v:i32 fail:i32) -> f64
  p = call_scratch 0 8
  d = rust_call double p v p fail
  s = sin x
  f = cast f64 d
  r = add s f
  ret r
";
    for profile in [Profile::Avx2, Profile::Avx512] {
        let code = listing(text, profile);
        let lines: Vec<&str> = code.lines().collect();
        let calls: Vec<usize> = (0..lines.len())
            .filter(|&i| lines[i].contains(" call "))
            .collect();
        assert_eq!(calls.len(), 2, "{code}");
        for i in calls {
            assert!(lines[i - 1].ends_with("vzeroupper"), "{code}");
        }
        let last = lines
            .iter()
            .rposition(|l| l.ends_with("vzeroupper"))
            .unwrap();
        assert!(lines[last..].iter().any(|l| l.ends_with(" ret")), "{code}");
        assert!(
            !lines[last..]
                .iter()
                .any(|l| l.contains("ymm") || l.contains("zmm")),
            "{code}"
        );
    }
    assert!(!listing(text, Profile::Sse).contains("vzeroupper"));
}

/// Legacy SSE instructions in the code of `f` compiled for `profile`.
fn legacy(f: &Function, profile: Profile) -> Vec<String> {
    let target = Target::from_profile(profile).unwrap();
    let code =
        crate::lir::x64::emit::emit(&target, f.verified_module().unwrap(), false, &mut |_| {})
            .unwrap_or_else(|e| panic!("{e:?}"));
    let text = &code.bytes[..code.text_len];
    Decoder::new(64, text, DecoderOptions::NONE)
        .into_iter()
        .filter(|i| {
            i.code().op_code().encoding() == EncodingKind::Legacy
                && (0..i.op_count()).any(|n| i.op_register(n).is_xmm())
        })
        .map(|i| i.to_string())
        .collect()
}

/// With AVX every scalar and vector operation, its spills and the root's
/// saves use VEX or EVEX forms.
#[test]
fn avx_code_has_no_legacy_sse_instructions() {
    use crate::hir::Ternary;
    use crate::jit::tests::numeric_coverage::{BINARY, LANES, UNARY};
    let mut found = Vec::new();
    let mut check = |params: &[Type], make: &dyn Fn(&[Value]) -> Op| {
        let probe = Function::new(params, Type::I32);
        let op = make(probe.params(probe.entry()));
        let Some((_, _, output, _)) = crate::hir::operation::operation(op, |v| probe.value_type(v))
        else {
            return;
        };
        let mut f = Function::new(params, output);
        let b = f.entry();
        let Ok(v) = f.append(b, op) else { return };
        f.set_terminator(b, Terminator::Return(v));
        if f.verified_module().is_err() {
            return;
        }
        for profile in [Profile::Avx2, Profile::Avx512] {
            for i in legacy(&f, profile) {
                found.push(format!("{profile:?} {op:?} {params:?}: {i}"));
            }
        }
    };
    for lane in LANES {
        for ty in [lane.scalar(), Type::Vector(lane)] {
            for op in UNARY.into_iter().filter(|op| op.supports(ty)) {
                check(&[ty], &|p| Op::Unary(op, p[0]));
            }
            for op in BINARY.into_iter().filter(|op| op.supports(ty)) {
                check(&[ty, ty], &|p| Op::Bin(op, p[0], p[1]));
            }
            for op in [Ternary::Select, Ternary::BitSelect, Ternary::MulAdd] {
                let first = if op == Ternary::Select { Type::I32 } else { ty };
                check(&[first, ty, ty], &|p| Op::Ternary(op, p[0], p[1], p[2]));
            }
            for to in LANES {
                let to = if ty == lane.scalar() {
                    to.scalar()
                } else {
                    Type::Vector(to)
                };
                check(&[ty], &|p| Op::Cast(to, p[0]));
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// The workspace displacement of every spill or reload of a `kind`
/// register (`xmm`, `ymm` or `zmm`).
fn workspace_accesses(code: &str, kind: &str) -> Vec<i64> {
    code.lines()
        .filter(|l| l.contains(" vmovdqu") && l.contains(kind))
        .filter_map(|l| l.split_once("[r11")?.1.split_once(']'))
        .map(|(disp, _)| match disp.strip_prefix('+') {
            Some(hex) => i64::from_str_radix(hex.trim_end_matches('h'), 16).unwrap(),
            None => 0,
        })
        .collect()
}

/// Without vector values a vector register holds a scalar, so it spills and
/// moves 16 bytes even when the target's vectors are wider.
#[test]
fn scalar_functions_spill_and_move_sixteen_bytes() {
    let text = "fn main(a:f64 b:f64 c:f64 v:i32 fail:i32) -> f64
  p = call_scratch 0 8
  s = add a b
  t = mul s c
  d = rust_call double p v p fail
  u = add t s
  w = add u a
  ret w
";
    for profile in [Profile::Avx2, Profile::Avx512] {
        let code = listing(text, profile);
        assert!(!workspace_accesses(&code, "xmm").is_empty(), "{code}");
        assert!(!code.contains("ymm") && !code.contains("zmm"), "{code}");
    }
}

/// Equal constants share one pool entry, and entries are written widest
/// first, so each starts at a multiple of its size.
#[test]
fn the_constant_pool_shares_equal_entries_widest_first() {
    use iced_x86::code_asm::CodeAssembler;
    let mut a = CodeAssembler::new(64).unwrap();
    let mut pool = crate::lir::x64::emit::Constants::default();
    let [one, two] = [1u8, 2].map(|b| [b; 64]);
    let small = pool.label(&mut a, one, 16);
    let wide = pool.label(&mut a, two, 64);
    assert_eq!(pool.label(&mut a, one, 16), small);
    assert_eq!(pool.label(&mut a, two, 64), wide);
    // Bytes past the size are not part of the constant.
    let mut tail = one;
    tail[40] = 9;
    assert_eq!(pool.label(&mut a, tail, 16), small);
    assert_ne!(pool.label(&mut a, one, 32), small);
    a.nop().unwrap();
    assert_eq!(pool.emit(&mut a).unwrap(), 64 + 32 + 16);
    let bytes = a.assemble(0).unwrap();
    assert_eq!(bytes[1..65], [2; 64]);
    assert_eq!(bytes[65..113], [1; 48]);
}

/// A 64-byte paired shuffle loads its index table into a destination apart
/// from both inputs and permutes there with `vpermi2d`: no copy. A
/// destination that is an input keeps the table in the scratch register.
#[test]
fn wide_paired_shuffles_permute_in_the_destination_without_a_copy() {
    use crate::lir::x64::inst::simd::packed::rearrange::PairedShuffle;
    use iced_x86::code_asm::CodeAssembler;
    let listing = |regs: [usize; 3]| {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut pool = crate::lir::x64::emit::Constants::default();
        PairedShuffle::Interleave(false)
            .emit(&mut a, &mut pool, 64, regs)
            .unwrap();
        let data = pool.emit(&mut a).unwrap();
        let bytes = a.assemble(0).unwrap();
        let text = &bytes[..bytes.len() - data];
        Decoder::new(64, text, DecoderOptions::NONE)
            .into_iter()
            .map(|i| format!("{i}"))
            .collect::<Vec<_>>()
    };
    let apart = listing([1, 2, 3]);
    assert_eq!(apart.len(), 2, "{apart:?}");
    assert!(apart[0].starts_with("vmovdqu64 zmm1,"), "{apart:?}");
    assert_eq!(apart[1], "vpermi2d zmm1,zmm2,zmm3");
    let first = listing([2, 2, 3]);
    assert_eq!(first.len(), 2, "{first:?}");
    assert_eq!(first[1], "vpermt2d zmm2,zmm5,zmm3");
    let second = listing([3, 2, 3]);
    assert_eq!(
        second[1..],
        ["vpermi2d zmm5,zmm2,zmm3", "vmovaps zmm3,zmm5"]
    );
}

#[test]
fn packed_signed_qword_casts_have_no_avx2_call_or_stack_roundtrip() {
    use crate::lir::Stage;
    use iced_x86::{Mnemonic, Register};

    let fixture = include_str!("../../../../filetests/passes/packed-qword-casts.lancy");
    let directions = [("i64", Mnemonic::Vcvtqq2pd), ("f64", Mnemonic::Vcvttpd2qq)];
    for (case, (from, packed)) in fixture.split("---").zip(directions) {
        let text = case
            .lines()
            .filter(|line| !line.starts_with('@'))
            .collect::<Vec<_>>()
            .join("\n");
        let function = crate::hir::text::parse(&text, &[]).unwrap();

        for profile in [Profile::Avx2, Profile::Avx512] {
            let target = Target::from_profile(profile).unwrap();
            let mut selection = String::new();
            let code = crate::lir::x64::emit::emit(
                &target,
                function.verified_module().unwrap(),
                false,
                &mut |stage| {
                    if let Stage::Select(listing) = stage {
                        selection.push_str(&listing());
                    }
                },
            )
            .unwrap();
            assert!(
                selection.contains(&format!("native.vec.{from}.cast")),
                "{profile:?} {from}:\n{selection}"
            );
            let text = &code.bytes[..code.text_len];
            let instructions: Vec<_> = Decoder::new(64, text, DecoderOptions::NONE)
                .into_iter()
                .collect();
            let code = || super::disassembly::disassemble(text).unwrap();
            assert!(
                instructions
                    .iter()
                    .all(|inst| !inst.is_invalid() && inst.mnemonic() != Mnemonic::Call),
                "{profile:?} {from}:\n{}",
                code()
            );
            if profile == Profile::Avx2 {
                assert!(
                    instructions.iter().all(|inst| {
                        !matches!(inst.memory_base(), Register::RSP | Register::RBP)
                            || inst.memory_size().size() < target.vector_bytes()
                    }),
                    "{profile:?} {from}:\n{}",
                    code()
                );
            } else {
                assert!(
                    instructions.iter().any(|inst| inst.mnemonic() == packed),
                    "{profile:?} {from}:\n{}",
                    code()
                );
            }
        }
    }
}

#[test]
fn packed_bitmasks_use_native_instructions_without_calls() {
    let fixture = include_str!("../../../../filetests/passes/packed-bitmasks.lancy");
    let fixture = fixture.replace("\r\n", "\n");
    let cases: Vec<_> = fixture
        .split("\n---\n")
        .map(|case| {
            case.lines()
                .filter(|line| !line.starts_with('@'))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect();
    let [store, signs, comparison, byte_import, any, word_signs] = cases.as_slice() else {
        panic!("expected six mask fixtures");
    };

    for (text, instruction) in [
        (store, "kmovb"),
        (signs, "kmovb"),
        (comparison, "kmovq"),
        (byte_import, "kmovq"),
        (any, "kmovb"),
        (word_signs, "kmovd"),
    ] {
        let code = listing(text, Profile::Avx512);
        assert!(code.contains(instruction), "{code}");
        if text == store {
            assert!(code.contains("{k"), "{code}");
        }
        assert!(!code.contains(" call "), "{code}");
        assert!(!code.contains("pextr"), "{code}");
    }

    let target = Target::x86_64(
        splice_target::X86Features {
            avx512f: true,
            ..splice_target::X86Features::V3
        },
        64,
    )
    .unwrap();
    let code = target_listing(any, target);
    assert!(code.contains("kmovw"), "{code}");
    assert!(!code.contains("kmovb"), "{code}");
    if target.check_execution().is_ok() {
        let f = crate::hir::text::parse(any, &[]).unwrap();
        let kernel = crate::Kernel::compile(&f, &crate::CompileOptions::new(target)).unwrap();
        for (bits, expected) in [(0, 23), (1, 17), (0x100, 23), (0x101, 17)] {
            let mut result = [0];
            kernel.call_packed(&[bits], &mut result).unwrap();
            assert_eq!(result, [expected]);
        }
    }

    let avx2 = Target::x86_64(
        splice_target::X86Features {
            bmi2: false,
            ..splice_target::X86Features::V3
        },
        32,
    )
    .unwrap();
    let sse2 = Target::from_profile(Profile::Sse).unwrap();
    for target in [sse2, avx2] {
        for (lane, movemask) in [
            ("u8", "pmovmskb"),
            ("u16", "pmovmskb"),
            ("u32", "movmskps"),
            ("u64", "movmskpd"),
        ] {
            let import = format!(
                "fn main(bits:u64) -> vec.{lane}\n  result = maskfrombitmask {lane} bits\n  ret result\n"
            );
            let code = target_listing(&import, target);
            assert!(!code.contains("pdep"), "{code}");
            if target == sse2 {
                assert!(!code.contains("pshufb"), "{code}");
                assert!(!code.contains("pcmpeqq"), "{code}");
            } else {
                assert!(code.contains(" vmovd "), "{code}");
            }
            assert!(!code.contains(" call "), "{code}");
            let export = format!(
                "fn main(lanes:vec.{lane}) -> u64\n  result = masktobitmask lanes\n  ret result\n"
            );
            let code = target_listing(&export, target);
            assert!(!code.contains("pext"), "{code}");
            assert!(code.contains(movemask), "{code}");
            assert!(!code.contains(" call "), "{code}");
            if lane == "u16" {
                assert!(code.contains("packsswb"), "{code}");
            }
        }
    }
}

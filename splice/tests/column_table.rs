use splice::Function;
use splice::hir::{Constant, Instr, ScalarType, SimdOp};
use splice::lancy::Lancy;
use splice::{
    BufferArg, BufferKind, Codegen, Executable, TypedKernel, kernel, std::intrinsics::simd::Lane,
};

/// Whether staging left a call to the kernel function `name`.
fn calls(function: &Function, name: &str) -> bool {
    splice_testkit::instructions(function).any(|instruction| {
        matches!(instruction, Instr::Call { function, .. }
            if function.source().is_some_and(|source| source.name == name))
    })
}

enum Expr {
    Ge { col: usize, val: i32 },
    GeFloat { col: usize, val: f32 },
}

enum Plan {
    Filter { expr: Expr },
    Empty,
}

struct Schema(Vec<BufferKind>);

#[kernel]
fn filter_ge(col: &[i32], #[comptime] val: i32, out: &mut [i32]) -> i32 {
    let mut n = 0;
    for row in 0..col.len() as i32 {
        let value = col[row as usize];
        if value >= val {
            out[n as usize] = value;
            n += 1;
        }
    }
    n
}

#[kernel(print)]
#[allow(unused_variables, reason = "schema describes the staged column layout")]
fn query(
    #[comptime] schema: &Schema,
    #[comptime] plan: &Plan,
    out: &mut [i32],
    #[columns(&schema.0)] columns: &[BufferArg<'_>],
) -> i32 {
    match plan {
        Plan::Filter {
            expr: Expr::Ge { col, val },
        } => {
            let selected = columns[*col].as_slice::<i32>();
            filter_ge(selected, *val, out)
        }
        Plan::Filter {
            expr: Expr::GeFloat { col, val },
        } => any_ge_float(columns[*col].as_slice::<f32>(), *val),
        Plan::Empty => 0,
    }
}

#[kernel(print)]
fn any_ge_float(col: &[f32], #[comptime] val: f32) -> i32 {
    let width = Lane::<f32>::element_width() as i32;
    let mut row = 0;
    let end = col.len() as i32;
    while row < end {
        let active = Lane::<f32>::first_n((end - row) as usize);
        let values = Lane::<f32>::load_select(col, row as usize, active, Lane::<f32>::splat(0.0));
        if (values.simd_ge(Lane::<f32>::splat(val)) & active).any() {
            return 1;
        }
        row += width;
    }
    0
}

#[test]
fn float_column_matches_the_scalar_filter_including_nan_and_tail()
-> Result<(), Box<dyn std::error::Error>> {
    fn check<E: Executable>(
        code: TypedKernel<query::Signature, E>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        for values in [&[][..], &[f32::NAN, 0.0, -1.0], &[2.5, f32::NAN]] {
            let expected = i32::from(values.iter().any(|&x| x >= 2.5));
            let columns = [
                BufferArg::read::<i32>(&[99]),
                BufferArg::read::<f32>(values),
            ];
            assert_eq!(
                code.call(query::CallArgs {
                    out: &mut [],
                    columns: &columns
                })?,
                expected
            );
        }
        Ok(())
    }
    let schema = Schema(vec![
        BufferKind::READ_I32,
        BufferKind::new(ScalarType::F32, false),
    ]);
    let plan = Plan::Filter {
        expr: Expr::GeFloat { col: 1, val: 2.5 },
    };
    let ir = query::ir(&schema, &plan)?;
    assert!(
        splice_testkit::simd_ops(&ir)
            .iter()
            .any(|simd| simd.op == SimdOp::Ge && simd.element == ScalarType::F32)
    );
    assert!(!calls(&ir, "filter_ge"));
    let rust = query::print(&schema, &plan)?;
    assert!(rust.contains("fn query(out: &mut [i32], columns:"));
    assert!(rust.contains("2.5"));
    assert!(rust.contains("load_select"));
    assert!(rust.contains("fn any_ge_float_1(col: &[f32])"));
    assert!(!rust.contains("filter_ge"));
    assert!(!rust.contains("comptime"));
    assert!(!rust.contains("store out of bounds"));
    splice_testkit::each_backend!(B => {
        check(
            query::build::<B>(query::BuildArgs {
                schema: &schema,
                plan: &plan,
            })?,
        )?;
        check(B::compile(&ir)?)?;
    });
    Ok(())
}

fn check<E: Executable>(
    code: TypedKernel<query::Signature, E>,
    schema: &Schema,
    plan: &Plan,
    slot: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let aux = [9.0_f64];
    for values in [[-4, 7, 8, 3], [7, -1, 10, 22]] {
        let mut expected = [0; 4];
        let pair = if slot == 0 {
            [BufferArg::read(&values), BufferArg::read::<f64>(&aux)]
        } else {
            [BufferArg::read::<f64>(&aux), BufferArg::read(&values)]
        };
        let count = query(schema, plan, &mut expected, &pair);
        let mut actual = [0; 4];
        assert_eq!(
            code.call(query::CallArgs {
                out: &mut actual,
                columns: &pair
            })?,
            count
        );
        assert_eq!(actual, expected);
    }
    let mut out = [0];
    assert!(
        code.call(query::CallArgs {
            out: &mut out,
            columns: &[BufferArg::read::<f64>(&aux), BufferArg::read::<f64>(&aux)],
        })
        .is_err()
    );
    assert_eq!(out, [0]);
    let values = [100, 101];
    let columns = if slot == 0 {
        [BufferArg::read(&values), BufferArg::read::<f64>(&aux)]
    } else {
        [BufferArg::read::<f64>(&aux), BufferArg::read(&values)]
    };
    assert!(
        code.call(query::CallArgs {
            out: &mut out,
            columns: &columns
        })
        .is_err()
    );
    assert_eq!(out, [100]);
    Ok(())
}

#[test]
fn sql_specialization_reads_the_selected_column_from_each_batch()
-> Result<(), Box<dyn std::error::Error>> {
    let int = BufferKind::READ_I32;
    let float = BufferKind::new(ScalarType::F64, false);
    for (slot, val, layout) in [(0, 7, vec![int, float]), (1, 9, vec![float, int])] {
        let schema = Schema(layout);
        let plan = Plan::Filter {
            expr: Expr::Ge { col: slot, val },
        };
        let ir = query::ir(&schema, &plan)?;
        assert!(
            splice_testkit::instructions(&ir).any(|instruction| matches!(
                instruction, Instr::Const(_, constant) if *constant == Constant::from(val)
            )),
            "{ir:?}"
        );
        assert!(calls(&ir, "filter_ge"));
        assert!(!calls(&*query::ir(&schema, &Plan::Empty)?, "filter_ge"));
        splice_testkit::each_backend!(B => {
            check(
                query::build::<B>(query::BuildArgs {
                    schema: &schema,
                    plan: &plan,
                })?,
                &schema,
                &plan,
                slot,
            )?;
            check(B::compile(&ir)?, &schema, &plan, slot)?;
        });
    }
    Ok(())
}

#[kernel(print)]
fn unchecked_query(
    #[comptime] col: usize,
    #[columns([BufferKind::new(ScalarType::F64, false)])] columns: &[BufferArg<'_>],
) -> i32 {
    columns[col].as_slice::<i32>()[0]
}

#[test]
fn invalid_column_casts_return_build_errors() {
    let staging = |error: splice::BuildError, expected: &str| {
        assert!(
            matches!(&error, splice::BuildError::Staging(message) if message == expected),
            "{error:?}"
        );
    };
    staging(
        unchecked_query::ir(0).err().unwrap(),
        "column 0 expects i32 elements",
    );
    staging(
        unchecked_query::build::<Lancy>(unchecked_query::BuildArgs { col: 1 })
            .err()
            .unwrap(),
        "unknown column 1",
    );
    staging(
        unchecked_query::print(0).unwrap_err(),
        "column 0 expects i32 elements",
    );
    staging(unchecked_query::print(1).unwrap_err(), "unknown column 1");
}

#[kernel(print)]
#[allow(unused_variables, reason = "layout describes the staged column table")]
fn project_columns(
    #[comptime] layout: &[BufferKind],
    #[comptime] wide_slot: usize,
    fixed: &mut [i32],
    row: usize,
    #[columns(layout)] columns: &mut [BufferArg<'_>],
) -> i64 {
    let value = columns[1].as_slice::<i32>()[0];
    fixed[0] = value;
    let wide = columns[comptime!(wide_slot)].as_mut_slice::<i64>();
    wide[0] = value as i64 * 5;
    let fraction = columns[comptime!(2 - wide_slot)].as_mut_slice::<f64>();
    fraction[row] = value as f64 / 2.0;
    columns[wide_slot].as_slice::<i64>()[0]
}

fn projection_table<'a>(
    wide_slot: usize,
    input: &'a [i32],
    wide: &'a mut [i64],
    fraction: BufferArg<'a>,
) -> [BufferArg<'a>; 3] {
    let input = BufferArg::read(input);
    let wide = BufferArg::write(wide);
    if wide_slot == 0 {
        [wide, input, fraction]
    } else {
        [fraction, input, wide]
    }
}

#[derive(Clone, Copy, splice::KernelType)]
#[repr(transparent)]
struct FractionRecord(f64);

fn check_projection<E: Executable>(code: &TypedKernel<project_columns::Signature, E>, slot: usize) {
    use splice::{CallError, SignatureError, Trap, hir::Element};

    let call = |fixed: &mut [i32], row, columns: &mut [BufferArg<'_>]| {
        code.call(project_columns::CallArgs {
            fixed,
            row,
            columns,
        })
    };

    let input = [-9];
    let (mut fixed, mut wide, mut fraction) = ([99], [99], [99.0; 2]);
    {
        let mut columns =
            projection_table(slot, &input, &mut wide, BufferArg::write(&mut fraction));
        assert_eq!(
            call(&mut fixed, 0, &mut columns[..2]),
            Err(CallError::Signature(SignatureError::Buffers {
                expected: 4,
                actual: 3
            }))
        );
        assert_eq!(fixed, [99]);
        assert_eq!(columns[slot].as_slice::<i64>(), [99]);
        assert_eq!(columns[2 - slot].as_slice::<f64>(), [99.0; 2]);

        for row in 0..2 {
            assert_eq!(call(&mut fixed, row, &mut columns), Ok(-45));
        }
        assert_eq!(columns[2 - slot].as_slice::<f64>(), [-4.5; 2]);

        // The first two stores commit before the final access fails.
        fixed[0] = 99;
        columns[slot].as_mut_slice::<i64>()[0] = 99;
        assert_eq!(
            call(&mut fixed, 2, &mut columns),
            Err(CallError::Trap(Trap::Bounds))
        );
    }
    assert_eq!((fixed, wide, fraction), ([-9], [-45], [-4.5; 2]));

    let buffer = 1 + (2 - slot); // The fixed buffer precedes the dynamic table.
    let mut wrong_type = [99u64];
    let mut record = [FractionRecord(99.0)];
    for (fraction, error) in [
        (
            BufferArg::read(&[99.0]),
            SignatureError::ReadOnly { buffer },
        ),
        (
            BufferArg::records_mut(&mut record),
            SignatureError::ReadOnly { buffer },
        ),
        (
            BufferArg::write(&mut wrong_type),
            SignatureError::Element {
                buffer,
                expected: Element::Scalar(ScalarType::F64),
            },
        ),
    ] {
        let (mut fixed, mut wide) = ([99], [99]);
        let mut columns = projection_table(slot, &input, &mut wide, fraction);
        assert_eq!(
            call(&mut fixed, 0, &mut columns),
            Err(CallError::Signature(error))
        );
        assert_eq!(fixed, [99]);
        assert_eq!(columns[slot].as_slice::<i64>(), [99]);
    }
    assert_eq!(wrong_type, [99]);
    assert_eq!(record[0].0, 99.0);
}

#[test]
fn writable_columns_project_directly_into_separate_typed_slices() {
    use splice::{BuildOptions, Mode};

    let int = BufferKind::READ_I32;
    let wide = BufferKind::new(ScalarType::I64, true);
    let fraction = BufferKind::new(ScalarType::F64, true);
    for (slot, layout) in [(0, [wide, int, fraction]), (2, [fraction, int, wide])] {
        let (mut fixed, mut ints, mut doubles) = ([0], [0], [0.0]);
        let mut columns = projection_table(slot, &[-9], &mut ints, BufferArg::write(&mut doubles));
        assert_eq!(
            project_columns(&layout, slot, &mut fixed, 0, &mut columns),
            -45
        );
        assert_eq!((fixed, ints, doubles), ([-9], [-45], [-4.5]));

        let listing = project_columns::print(&layout, slot).unwrap();
        assert!(listing.contains("columns: &mut ["), "{listing}");
        assert!(
            listing.contains(&format!("columns[{slot}].as_mut_slice::<i64>()")),
            "{listing}"
        );
        assert!(!listing.contains("comptime"), "{listing}");
        for mode in [Mode::Release, Mode::Debug] {
            let options = BuildOptions::host(mode).unwrap();
            let ir = project_columns::ir_with_options(options, &layout, slot).unwrap();
            splice_testkit::each_backend!(B => {
                let direct = project_columns::build_with_options::<B>(
                    options,
                    project_columns::BuildArgs { layout: &layout, wide_slot: slot },
                ).unwrap();
                check_projection(&direct, slot);
                check_projection(&B::compile(&ir).unwrap(), slot);
            });
        }
    }
}

#[test]
fn writable_column_selection_checks_layout_during_specialization() {
    use splice::__private::ContextSignature;

    static CONTEXT: ContextSignature = ContextSignature::new(&[]);
    let read = BufferKind::READ_I32;
    let wide = BufferKind::new(ScalarType::I64, true);
    let fraction = BufferKind::new(ScalarType::F64, true);
    for (slot, layout, message) in [
        (
            0,
            [BufferKind::new(ScalarType::I64, false), read, fraction],
            "column 0 is read-only",
        ),
        (
            0,
            [fraction, read, fraction],
            "column 0 expects i64 elements",
        ),
        (3, [wide, read, fraction], "unknown column 3"),
        (
            0,
            [wide, read, BufferKind::context(&CONTEXT)],
            "column 2 cannot be a Rust context",
        ),
    ] {
        for error in [
            project_columns::build::<Lancy>(project_columns::BuildArgs {
                layout: &layout,
                wide_slot: slot,
            })
            .err()
            .unwrap(),
            project_columns::ir(&layout, slot).err().unwrap(),
            project_columns::print(&layout, slot).unwrap_err(),
        ] {
            assert!(
                matches!(&error, splice::BuildError::Staging(reason) if reason == message),
                "{error:?}"
            );
        }
    }

    let schema = Schema(vec![BufferKind::new(ScalarType::I32, true)]);
    let error = query::ir(&schema, &Plan::Empty).err().unwrap();
    assert!(
        matches!(&error, splice::BuildError::Staging(reason)
        if reason == "a shared column table cannot contain writable columns"),
        "{error:?}"
    );
}

#[test]
fn writable_column_tables_validate_trailing_slots() {
    use splice::__private::{ContextArguments, ContextSignature, RuntimeContext};
    use splice::{CallError, SignatureError, hir::Element};

    static CONTEXT: ContextSignature = ContextSignature::new(&[]);

    const COLUMN_COUNT: usize = 9;
    let mut layout = [BufferKind::READ_I32; COLUMN_COUNT];
    layout[0] = BufferKind::new(ScalarType::I64, true);
    layout[2] = BufferKind::new(ScalarType::F64, true);
    let ir = project_columns::ir(&layout, 0).unwrap();
    let direct = project_columns::build::<Lancy>(project_columns::BuildArgs {
        layout: &layout,
        wide_slot: 0,
    })
    .unwrap();
    let portable = Lancy::compile(&ir).unwrap();
    for code in [&direct, &portable] {
        let mut dispatcher = |_, _: ContextArguments<'_>| 0;
        let mut context = RuntimeContext::new(&CONTEXT, &mut dispatcher);
        for (last, result, outputs) in [
            (BufferArg::read(&[1i32]), Ok(-45), ([-9], [-45], [-4.5])),
            (
                BufferArg::read(&[1.0f64]),
                Err(CallError::Signature(SignatureError::Element {
                    // Each layout also has one fixed buffer in front of its columns.
                    buffer: COLUMN_COUNT,
                    expected: Element::Scalar(ScalarType::I32),
                })),
                ([99], [99], [99.0]),
            ),
            (
                BufferArg::context(&mut context),
                Err(CallError::Signature(SignatureError::Context {
                    buffer: COLUMN_COUNT,
                })),
                ([99], [99], [99.0]),
            ),
        ] {
            let input = [-9];
            let (mut fixed, mut wide, mut fraction) = ([99], [99], [99.0]);
            let mut columns = Vec::from(projection_table(
                0,
                &input,
                &mut wide,
                BufferArg::write(&mut fraction),
            ));
            columns.extend((3..COLUMN_COUNT - 1).map(|_| BufferArg::read(&input)));
            columns.push(last);
            assert_eq!(
                code.call(project_columns::CallArgs {
                    fixed: &mut fixed,
                    row: 0,
                    columns: &mut columns,
                }),
                result,
            );
            assert_eq!((fixed, wide, fraction), outputs);
        }
    }
}

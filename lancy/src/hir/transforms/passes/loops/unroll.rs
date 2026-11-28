//! Unroll small scalar heap loops after bounds-check removal. The old loop
//! handles the remainder in its original order.
use super::super::pipeline::{Analyses, Preserved};
use super::{CountedLoop, Facts, NaturalLoops};
use crate::hir::{Binary, Block, Function, Inst, IrError, Op, Terminator, Type, Value};
use std::collections::HashMap;

const FACTOR: i32 = 4;
const MAX_BODY: usize = 12;

struct Loop {
    counted: CountedLoop,
    body: Block,
    ops: Vec<Inst>,
}

impl Loop {
    fn find(f: &Function, facts: &Facts, counted: CountedLoop) -> Option<Self> {
        let (body, args) = f.edge(counted.body);
        let Terminator::Jump(back) = *f.terminator(body) else {
            return None;
        };
        if f.edge(back).0 != counted.header
            || !counted.strict_unit_step()
            || facts.constant(f, counted.start) != Some(0)
            || !f.is_slice_length(counted.bound)
        {
            return None;
        }
        let guard = facts.defs[counted.guard].inst;
        if !f.instructions(counted.header).eq([guard]) || args.contains(&counted.guard) {
            return None;
        }
        let mut heap = false;
        let mut ops = Vec::new();
        for inst in f.instructions(body) {
            if ops.len() == MAX_BODY {
                return None;
            }
            let access = match *f.op(inst) {
                Op::Load(ty, p) if !matches!(ty, Type::Vector(_)) => Some(p),
                Op::Store(p, v) if !matches!(f.value_type(v), Type::Vector(_)) => Some(p),
                Op::Const(_)
                | Op::Literal(..)
                | Op::Copy(_)
                | Op::Cast(..)
                | Op::Bitcast(..)
                | Op::PtrOffset(..)
                | Op::PtrOffsetWide(..)
                | Op::Bin(Binary::Add | Binary::Sub | Binary::And | Binary::Or | Binary::Xor, ..)
                    if f.result(inst)
                        .is_some_and(|v| !matches!(f.value_type(v), Type::Vector(_))) =>
                {
                    None
                }
                _ => return None,
            };
            // Header instructions other than the guard were excluded. The
            // guard itself is only needed for entering the normal body.
            let mut op = *f.op(inst);
            let mut uses_guard = false;
            op.map_operands(|v| {
                uses_guard |= v == counted.guard;
                v
            });
            if uses_guard {
                return None;
            }
            if let Some(ptr) = access {
                heap |= heap_address(f, facts, ptr);
            }
            ops.push(inst);
        }
        if !heap || f.edge(back).1.contains(&counted.guard) {
            return None;
        }
        Some(Self { counted, body, ops })
    }

    fn apply(self, f: &mut Function) {
        let lp = self.counted;
        let Terminator::Jump(enter) = *f.terminator(lp.preheader) else {
            unreachable!()
        };
        let Terminator::Jump(back) = *f.terminator(self.body) else {
            unreachable!()
        };
        let initial = f.edge(enter).1.to_vec();
        let body_args = f.edge(lp.body).1.to_vec();
        let updates = f.edge(back).1.to_vec();
        let index = f.param_index(lp.header, lp.iv).unwrap();
        let header = f.params(lp.header).to_vec();
        let body = f.params(self.body).to_vec();

        // A nonnegative slice length and a zero start let us round the
        // endpoint down and execute only full groups before the scalar tail.
        let mask = f.append(lp.preheader, Op::Const(-FACTOR)).unwrap();
        let end = f
            .append(lp.preheader, Op::Bin(Binary::And, lp.bound, mask))
            .unwrap();
        let packets = f.create_block();
        let unrolled = f.create_block();
        let params: Vec<_> = header
            .iter()
            .map(|&v| f.append_typed_param(packets, f.value_type(v)))
            .collect();
        f.jump(lp.preheader, packets, &initial);
        let more = f
            .append(packets, Op::Bin(Binary::Lt, params[index], end))
            .unwrap();
        let yes = f.add_edge(unrolled, &[]);
        let no = f.add_edge(lp.header, &params);
        f.set_terminator(
            packets,
            Terminator::Branch {
                cond: more,
                yes,
                no,
            },
        );

        let mut carry = params;
        let mut names = HashMap::with_capacity(header.len() + body.len() + self.ops.len());
        for _ in 0..FACTOR {
            names.clear();
            names.extend(header.iter().copied().zip(carry.iter().copied()));
            for (&param, &arg) in body.iter().zip(&body_args) {
                let arg = names.get(&arg).copied().unwrap_or(arg);
                names.insert(param, arg);
            }
            for &inst in &self.ops {
                let mut op = *f.op(inst);
                op.map_operands(|v| names.get(&v).copied().unwrap_or(v));
                let clone = f.append_inst(unrolled, op).unwrap();
                if let (Some(old), Some(new)) = (f.result(inst), f.result(clone)) {
                    names.insert(old, new);
                }
            }
            for (dst, &value) in carry.iter_mut().zip(&updates) {
                *dst = names.get(&value).copied().unwrap_or(value);
            }
        }
        f.jump(unrolled, packets, &carry);
    }
}

fn heap_address(f: &Function, facts: &Facts, ptr: Value) -> bool {
    let base = match facts.op(f, ptr) {
        Some(Op::PtrOffset(base, ..) | Op::PtrOffsetWide(base, ..)) => base,
        _ => ptr,
    };
    matches!(facts.op(f, base), Some(Op::HeapCall(call, _)) if call.returns_allocation())
}

pub(in crate::hir::transforms::passes) fn run(
    f: &mut Function,
    analyses: &mut Analyses<'_>,
) -> Result<Preserved, IrError> {
    if !f.has_slice_params()
        || !f
            .blocks()
            .flat_map(|b| f.instructions(b))
            .any(|i| matches!(*f.op(i), Op::HeapCall(..)))
    {
        return Ok(Preserved::All);
    }
    let s = analyses.all(f)?;
    let loops = NaturalLoops::discover(s.cfg, s.dom);
    let candidates: Vec<_> = loops
        .headers
        .iter()
        .filter_map(|&header| {
            if s.cfg.incoming_edges(header).count() != 2 {
                return None;
            }
            let counted = super::counted_loop(f, s.cfg, s.dom, &loops, s.facts, header)?;
            Loop::find(f, s.facts, counted)
        })
        .collect();
    if candidates.is_empty() {
        return Ok(Preserved::All);
    }
    for lp in candidates {
        lp.apply(f);
    }
    Ok(Preserved::Nothing)
}

//! Narrow unit-step slice loops that carry both the Rust `usize` index and
//! its clamped form for checked slice operations.
use super::{ControlFlowGraph, DomTree, Facts, NaturalLoops};
use crate::hir::{Binary, Block, Function, Inst, Lane, Op, Terminator, Type, Value};
use crate::support::slotmap::DenseMap;
use std::collections::HashMap;

struct Induction {
    header: Block,
    latch: Block,
    guard: Inst,
    bound: Value,
    index: Value,
    clamped: Value,
    clamped_slot: usize,
}

impl Induction {
    fn find(
        f: &Function,
        cfg: &ControlFlowGraph,
        dom: &DomTree,
        loops: &NaturalLoops,
        facts: &Facts,
        header: Block,
    ) -> Option<Self> {
        let preheader = loops.preheader[header];
        let Terminator::Jump(initial) = *f.terminator(preheader) else {
            return None;
        };
        let Terminator::Branch { cond, yes, no } = *f.terminator(header) else {
            return None;
        };
        let guard = facts.defs[facts.root(cond)].inst;
        let Op::Bin(Binary::Lt, index, limit) = facts.op(f, cond)? else {
            return None;
        };
        let index = facts.root(index);
        if f.value_type(index) != Type::Usize {
            return None;
        }
        let index_slot = f.param_index(header, index)?;
        let Op::Cast(Type::Usize, bound) = facts.op(f, limit)? else {
            return None;
        };
        let bound = facts.root(bound);
        if !f.is_slice_length(bound) {
            return None;
        }
        let initial = f.edge(initial).1;
        let start = i32::try_from(usize_literal(f, facts, initial[index_slot])?).ok()?;

        let mut backedges = cfg.incoming_edges(header).filter(|&(b, _)| b != preheader);
        let (latch, backedge) = backedges.next()?;
        let body = f.edge(yes).0;
        if backedges.next().is_some()
            || !matches!(f.terminator(latch), Terminator::Jump(_))
            || body == header
            || !loops.contains(header, body)
            || loops.contains(header, f.edge(no).0)
            || !dom.dominates(body, latch)
        {
            return None;
        }
        let updates = f.edge(backedge).1;
        let next = facts.root(updates[index_slot]);
        let Op::Bin(Binary::Add, a, b) = facts.op(f, next)? else {
            return None;
        };
        let one = other_operand(facts, index, a, b)?;
        if usize_literal(f, facts, one) != Some(1) {
            return None;
        }
        let clamped_slot = updates.iter().enumerate().find_map(|(slot, &update)| {
            if facts.constant(f, initial[slot]) != Some(start) {
                return None;
            }
            let Op::Cast(Type::I32, limit) = facts.op(f, update)? else {
                return None;
            };
            let Op::Bin(Binary::Min, a, b) = facts.op(f, limit)? else {
                return None;
            };
            let max = other_operand(facts, next, a, b)?;
            (usize_literal(f, facts, max) == Some(i32::MAX as u128)).then_some(slot)
        })?;

        Some(Self {
            header,
            latch,
            guard,
            bound,
            index,
            clamped: f.params(header)[clamped_slot],
            clamped_slot,
        })
    }

    fn rewrite(self, f: &mut Function) -> Value {
        // The initial index fits i32. The latch runs on the taken i < len
        // path, so adding one still fits and the clamp was an identity.
        let Terminator::Jump(edge) = *f.terminator(self.latch) else {
            unreachable!("an induction latch with a single successor");
        };
        let mut updates = f.edge(edge).1.to_vec();
        let one = f.append(self.latch, Op::Const(1)).unwrap();
        updates[self.clamped_slot] = f
            .append(self.latch, Op::Bin(Binary::Add, self.clamped, one))
            .unwrap();
        f.jump(self.latch, self.header, &updates);
        f.replace_op_preserving_type(self.guard, Op::Bin(Binary::Lt, self.clamped, self.bound));
        // Other uses can still observe the exact Rust usize value.
        let wide = f
            .insert_after(self.header, None, Op::Cast(Type::Usize, self.clamped))
            .unwrap();
        f.result(wide).unwrap()
    }
}

fn usize_literal(f: &Function, facts: &Facts, value: Value) -> Option<u128> {
    match facts.op(f, value)? {
        Op::Literal(Lane::Usize, bits) => Some(bits),
        _ => None,
    }
}

fn other_operand(facts: &Facts, known: Value, a: Value, b: Value) -> Option<Value> {
    let (a, b) = (facts.root(a), facts.root(b));
    if a == known {
        Some(b)
    } else {
        (b == known).then_some(a)
    }
}

pub(super) fn run(
    f: &mut Function,
    cfg: &ControlFlowGraph,
    dom: &DomTree,
    loops: &NaturalLoops,
    facts: &Facts,
) -> bool {
    let inductions: Vec<_> = loops
        .headers
        .iter()
        .filter_map(|&header| {
            (loops.preheader[header] != Block::INVALID)
                .then(|| Induction::find(f, cfg, dom, loops, facts, header))
                .flatten()
        })
        .collect();
    if inductions.is_empty() {
        return false;
    }
    let narrow: HashMap<_, _> = inductions.iter().map(|lp| (lp.index, lp.clamped)).collect();
    let offsets: Vec<_> = f
        .blocks()
        .flat_map(|block| f.instructions(block))
        .filter_map(|inst| {
            let Op::PtrOffsetWide(base, index, scale) = *f.op(inst) else {
                return None;
            };
            let narrow = *narrow.get(&facts.root(index))?;
            Some((inst, Op::PtrOffset(base, narrow, scale)))
        })
        .collect();
    for (inst, op) in offsets {
        f.replace_op_preserving_type(inst, op);
    }
    let rewritten: Vec<_> = inductions
        .into_iter()
        .map(|lp| {
            let index = lp.index;
            (index, lp.rewrite(f))
        })
        .collect();
    let mut aliases = DenseMap::from_fn(f.value_count(), |v| v);
    for (old, new) in rewritten {
        aliases[old] = new;
    }
    f.substitute_values(&aliases);
    f.retain_block_params(|p| aliases[p] == p);
    true
}

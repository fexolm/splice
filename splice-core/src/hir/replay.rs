//! Replay a portable function into any kernel builder. A backend's portable
//! path is this replay over the builder that stages kernels directly.
use super::{ContextSlice, Function, Instr, Intrinsic, Label, Reg, RustTarget, Slice};
use crate::frontend::KernelBuilder;

/// Issue the operations of `function` to `builder`, in order.
///
/// A function recorded by [`super::FunctionBuilder`] replays as the same
/// stream of operations, with the same register and label numbers, so a
/// builder observes the same kernel through either build path.
pub fn replay(function: &Function, builder: &mut dyn KernelBuilder) -> crate::Result<()> {
    Replay::new(function, builder)?.run()
}

struct Replay<'f, 'b> {
    f: &'f Function,
    b: &'b mut dyn KernelBuilder,
    /// The builder's register for each register of the function.
    regs: Vec<Option<Reg>>,
    /// Locals that a single value-producing instruction writes. The builder
    /// allocates such a register when it emits the instruction.
    results: Vec<bool>,
    /// The next local of the function the builder has not yet allocated.
    next: usize,
    labels: Vec<Label>,
    /// The instruction being replayed.
    pc: usize,
}

impl<'f, 'b> Replay<'f, 'b> {
    fn new(f: &'f Function, b: &'b mut dyn KernelBuilder) -> crate::Result<Self> {
        let count = f.register_count();
        let params = f.signature().registers();
        let mut writes = vec![0u32; count];
        let mut copied = vec![false; count];
        for instruction in f.instructions() {
            for r in instruction.written() {
                if let Some(n) = writes.get_mut(r.0 as usize) {
                    *n += 1;
                    copied[r.0 as usize] |= matches!(instruction, Instr::Copy(..));
                }
            }
        }
        let results = (0..count)
            .map(|r| r >= params && writes[r] == 1 && !copied[r])
            .collect();
        let mut regs = vec![None; count];
        for (r, slot) in regs.iter_mut().enumerate().take(params) {
            *slot = Some(b.arg(r)?);
        }
        if let Some(source) = f.source() {
            b.set_source(source);
        }
        let labels = (0..f.label_count())
            .map(|_| b.label())
            .collect::<crate::Result<_>>()?;
        Ok(Self {
            f,
            b,
            regs,
            results,
            next: params,
            labels,
            pc: 0,
        })
    }

    /// Allocate the function's locals below `end` that the builder lacks.
    fn allocate_below(&mut self, end: usize) -> crate::Result<()> {
        while self.next < end.min(self.regs.len()) {
            let r = self.next;
            if self.regs[r].is_none() {
                self.regs[r] = Some(self.b.local(self.f.reg_type(Reg(r as u32)))?);
                self.results[r] = false;
            }
            self.next += 1;
        }
        Ok(())
    }

    /// A register out of range stays invalid for the builder to reject.
    fn reg(&mut self, r: Reg) -> crate::Result<Reg> {
        let index = r.0 as usize;
        if index >= self.regs.len() {
            return Ok(Reg(u32::MAX));
        }
        self.allocate_below(index + 1)?;
        Ok(self.regs[index].expect("allocated register"))
    }

    fn regs(&mut self, rs: &[Reg]) -> crate::Result<Vec<Reg>> {
        rs.iter().map(|&r| self.reg(r)).collect()
    }

    fn slice(&mut self, s: Slice) -> crate::Result<Slice> {
        Ok(Slice {
            ptr: self.reg(s.ptr)?,
            len: self.reg(s.len)?,
        })
    }

    fn slices(&mut self, slices: &[Slice]) -> crate::Result<Vec<Slice>> {
        slices.iter().map(|&s| self.slice(s)).collect()
    }

    fn label(&self, l: Label) -> Label {
        self.labels
            .get(l.0 as usize)
            .copied()
            .unwrap_or(Label(u32::MAX))
    }

    /// Bind the result of a value-producing operation to `dst`.
    fn define(
        &mut self,
        dst: Reg,
        emit: impl FnOnce(&mut dyn KernelBuilder) -> crate::Result<Reg>,
    ) -> crate::Result<()> {
        let index = dst.0 as usize;
        if index >= self.regs.len() {
            return Err(crate::BuildError::verify_at(
                self.pc,
                "invalid result register",
            ));
        }
        if self.results[index] {
            self.allocate_below(index)?;
            if self.next == index {
                let value = emit(&mut *self.b)?;
                if self.b.reg_type(value) != Some(self.f.reg_type(dst)) {
                    return Err(crate::BuildError::verify_at(
                        self.pc,
                        "result register type mismatch",
                    ));
                }
                self.regs[index] = Some(value);
                self.next += 1;
                return Ok(());
            }
        }
        let value = emit(&mut *self.b)?;
        let dst = self.reg(dst)?;
        self.b.assign(dst, value)
    }

    /// Bind the pair a [`Instr::SliceRange`] or [`Instr::LoadSlice`] produces to `dst`: two fresh
    /// registers in order, since a slice's registers have no other
    /// definition (the verifier rejects an assignment to either).
    fn define_slice(
        &mut self,
        dst: Slice,
        emit: impl FnOnce(&mut dyn KernelBuilder) -> crate::Result<Slice>,
    ) -> crate::Result<()> {
        let index = dst.ptr.0 as usize;
        let fresh = |r: Reg| self.results.get(r.0 as usize) == Some(&true);
        if dst.len.0 as usize != index + 1 || !fresh(dst.ptr) || !fresh(dst.len) {
            return Err(crate::BuildError::verify_at(
                self.pc,
                "a slice operation defines a fresh register pair",
            ));
        }
        self.allocate_below(index)?;
        let value = emit(&mut *self.b)?;
        for (r, v) in [(dst.ptr, value.ptr), (dst.len, value.len)] {
            if self.b.reg_type(v) != Some(self.f.reg_type(r)) {
                return Err(crate::BuildError::verify_at(
                    self.pc,
                    "result register type mismatch",
                ));
            }
            self.regs[r.0 as usize] = Some(v);
        }
        self.next = index + 2;
        Ok(())
    }

    fn run(mut self) -> crate::Result<()> {
        use crate::debug::{Value, Variable};
        for (pc, instruction) in self.f.instructions().iter().enumerate() {
            self.pc = pc;
            match instruction {
                Instr::Debug(point) => {
                    let variables = point
                        .variables
                        .iter()
                        .map(|&var| {
                            Ok(match var.value {
                                Value::Register(r) => Variable {
                                    value: Value::Register(self.reg(r)?),
                                    ..var
                                },
                                Value::Slice(s) => Variable {
                                    value: Value::Slice(self.slice(s)?),
                                    ..var
                                },
                                _ => var,
                            })
                        })
                        .collect::<crate::Result<Vec<_>>>()?;
                    self.b.debug_point(point.location, &variables)?;
                }
                Instr::RawMemory { dst, op, args } => {
                    let args = self.regs(args)?;
                    match dst {
                        Some(dst) => self.define(*dst, |b| {
                            b.raw_memory(*op, &args)?.ok_or_else(|| {
                                crate::BuildError::verify_at(pc, "invalid raw memory result type")
                            })
                        })?,
                        None => {
                            if self.b.raw_memory(*op, &args)?.is_some() {
                                return Err(crate::BuildError::verify_at(
                                    pc,
                                    "invalid raw memory result type",
                                ));
                            }
                        }
                    }
                }
                Instr::CallIntrinsic {
                    dst,
                    intrinsic,
                    args,
                } => {
                    let args = self.regs(args)?;
                    let intrinsic = &match *intrinsic {
                        Intrinsic::Simd(mut inst) => {
                            inst.op = inst.op.map_slice(|s| self.slice(s))?;
                            Intrinsic::Simd(inst)
                        }
                        other => other,
                    };
                    match dst {
                        Some(dst) => self.define(*dst, |b| {
                            b.call_intrinsic(*intrinsic, &args)?.ok_or_else(|| {
                                crate::BuildError::verify_at(pc, "invalid intrinsic result type")
                            })
                        })?,
                        None => {
                            if self.b.call_intrinsic(*intrinsic, &args)?.is_some() {
                                return Err(crate::BuildError::verify_at(
                                    pc,
                                    "invalid intrinsic result type",
                                ));
                            }
                        }
                    }
                }
                &Instr::Const(dst, value) => self.define(dst, |b| b.constant(value))?,
                &Instr::Cast { dst, src } => {
                    let src = self.reg(src)?;
                    let to = match self.f.checked_reg_type(dst) {
                        Some(super::ValueType::Scalar(ty)) => ty,
                        // `define` rejects an invalid register.
                        None => super::ScalarType::I32,
                        Some(_) => {
                            return Err(crate::BuildError::verify_at(
                                pc,
                                "a cast produces a scalar register",
                            ));
                        }
                    };
                    self.define(dst, |b| b.cast(src, to))?;
                }
                &Instr::Copy(dst, src) => {
                    let (dst, src) = (self.reg(dst)?, self.reg(src)?);
                    self.b.assign(dst, src)?;
                }
                &Instr::Bin(dst, op, a, z) => {
                    let (a, z) = (self.reg(a)?, self.reg(z)?);
                    self.define(dst, |b| b.binary(op, a, z))?;
                }
                &Instr::SliceRange {
                    dst,
                    slice,
                    start,
                    end,
                } => {
                    let slice = self.slice(slice)?;
                    let (start, end) = (self.reg(start)?, self.reg(end)?);
                    self.define_slice(dst, |b| b.slice_range(slice, start, end))?;
                }
                &Instr::LoadSlice { dst, slice, index } => {
                    let (slice, index) = (self.slice(slice)?, self.reg(index)?);
                    self.define_slice(dst, |b| b.load_slice(slice, index))?;
                }
                &Instr::Load { dst, slice, index } => {
                    let (slice, index) = (self.slice(slice)?, self.reg(index)?);
                    self.define(dst, |b| b.load(slice, index))?;
                }
                &Instr::LoadField {
                    dst,
                    slice,
                    index,
                    field,
                } => {
                    let (slice, index) = (self.slice(slice)?, self.reg(index)?);
                    self.define(dst, |b| b.load_field(slice, index, field as usize))?;
                }
                &Instr::StoreField {
                    slice,
                    index,
                    field,
                    value,
                } => {
                    let slice = self.slice(slice)?;
                    let (index, value) = (self.reg(index)?, self.reg(value)?);
                    self.b.store_field(slice, index, field as usize, value)?;
                }
                &Instr::Store {
                    slice,
                    index,
                    value,
                } => {
                    let slice = self.slice(slice)?;
                    let (index, value) = (self.reg(index)?, self.reg(value)?);
                    self.b.store(slice, index, value)?;
                }
                &Instr::Label(l) => self.b.mark(self.label(l))?,
                &Instr::Jump(l) => self.b.jump(self.label(l))?,
                &Instr::Branch { cond, yes, no } => {
                    let cond = self.reg(cond)?;
                    self.b.branch(cond, self.label(yes), self.label(no))?;
                }
                &Instr::Return(value) => {
                    let value = self.reg(value)?;
                    self.b.ret(value)?;
                }
                Instr::TrapBounds => self.b.trap_bounds()?,
                Instr::RustCall {
                    dst,
                    target,
                    args,
                    slices,
                    result,
                } => {
                    let args = self.regs(args)?;
                    let target = match *target {
                        RustTarget::Context { context, operation } => RustTarget::Context {
                            context: self.slice(context)?,
                            operation,
                        },
                        target => target,
                    };
                    let slices = slices
                        .iter()
                        .map(|&ContextSlice { slice, writable }| {
                            Ok(ContextSlice {
                                slice: self.slice(slice)?,
                                writable,
                            })
                        })
                        .collect::<crate::Result<Vec<_>>>()?;
                    self.define(*dst, |b| b.rust_call(target, &args, &slices, *result))?;
                }
                Instr::Call {
                    dst,
                    function,
                    args,
                    buffers,
                } => {
                    let args = self.regs(args)?;
                    let buffers = self.slices(buffers)?;
                    self.define(*dst, |b| b.call_function(function, &args, &buffers))?;
                }
            }
        }
        self.allocate_below(self.regs.len())
    }
}

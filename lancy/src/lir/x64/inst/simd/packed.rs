//! Multi-instruction packed operations. Additional live intermediates are
//! explicit regalloc temporaries. Constants in installed kernels are RIP-relative.
use super::*;
use crate::lir::x64::isel::packed_half;
pub(in crate::lir::x64) mod compact;
pub(in crate::lir::x64) mod float;
pub(in crate::lir::x64) mod integer;
pub(in crate::lir::x64) mod rearrange;

type Result = std::result::Result<(), IcedError>;
#[derive(Clone, Copy, Debug)]
pub(in crate::lir::x64) enum Recipe {
    /// AVX-512F without BW: small-lane integer operations run as two AVX2 halves.
    Halves,
    Int(integer::Rule),
    Float(float::Rule),
    Rearrange(rearrange::Rule),
}
impl Recipe {
    pub(crate) fn temporaries(self, action: Action, input: Type, output: Type, c: Cpu) -> usize {
        match self {
            Self::Halves => {
                packed_half(action, input, output, c).unwrap().temporaries()
                    + match action {
                        Action::Unary(_) => 2,
                        _ => 3,
                    }
            }
            Self::Int(r) => r.temps(input),
            Self::Float(r) => r.temps(input),
            Self::Rearrange(r) => r.temps(action, input, c),
        }
    }
    pub(crate) fn emit(
        self,
        a: &mut CodeAssembler,
        native: Native,
        regs: &[usize],
        temps: &[usize],
        pool: &mut emit::Constants,
    ) -> Result {
        let Native {
            action,
            input,
            output,
            cpu,
            ..
        } = native;
        let mut v = Vector {
            a,
            width: cpu.bytes,
            cpu,
            pool,
        };
        match self {
            Self::Halves => emit_halves(&mut v, native, regs, temps),
            Self::Int(r) => r.emit(&mut v, input, regs, temps),
            Self::Float(r) => r.emit(&mut v, input, output, regs, temps),
            Self::Rearrange(r) => r.emit(&mut v, action, input, output, regs, temps),
        }
    }
}

fn emit_halves(v: &mut Vector, native: Native, r: &[usize], temps: &[usize]) -> Result {
    let half = packed_half(native.action, native.input, native.output, v.cpu)
        .expect("selected packed half");
    let (d, inputs) = r.split_last().unwrap();
    let (held, inner) = temps.split_at(inputs.len() + 1);
    let high = held[inputs.len()];
    let emit_part = |v: &mut Vector, inputs: &[usize], dest| {
        let mut regs = [0; 3];
        regs[..inputs.len()].copy_from_slice(inputs);
        if half.tied() && regs[0] != dest {
            copy(v.a, dest, regs[0], v.width / 2)?;
            regs[0] = dest;
        }
        regs[inputs.len()] = dest;
        half.emit_allocated(v.a, &regs[..inputs.len() + 1], inner, v.pool)
    };
    for (&src, &tmp) in inputs.iter().zip(held) {
        v.a.vextracti64x4(YMM[tmp], ZMM[src], 1)?;
    }
    emit_part(v, &held[..inputs.len()], high)?;
    emit_part(v, inputs, *d)?;
    v.a.vinserti64x4(ZMM[*d], ZMM[*d], YMM[high], 1)
}

struct Vector<'a> {
    a: &'a mut CodeAssembler,
    width: usize,
    cpu: Cpu,
    pool: &'a mut emit::Constants,
}

// SSE2 encodes a destructive first operand. Preserve any live second operand
// when an intermediate reuses it; the allocator reserves SCRATCH at every site.
macro_rules! binary {
    ($v:expr,$d:expr,$x:expr,$y:expr,$s:ident,$vex:ident,$evex:ident) => {{
        let (d, x, y) = ($d, $x, $y);
        match $v.width {
            16 => {
                let tmp = if d == y && x != y {
                    crate::lir::x64::inst::SCRATCH
                } else {
                    d
                };
                $v.mov(tmp, x)?;
                $v.a.$s(XMM[tmp], XMM[y])?;
                $v.mov(d, tmp)
            }
            32 => $v.a.$vex(YMM[d], YMM[x], YMM[y]),
            _ => $v.a.$evex(ZMM[d], ZMM[x], ZMM[y]),
        }
    }};
}
use binary;
macro_rules! immediate {
    ($v:expr,$d:expr,$x:expr,$i:expr,$s:ident,$op:ident) => {{
        let (d, x, i) = ($d, $x, $i);
        match $v.width {
            16 => {
                $v.mov(d, x)?;
                $v.a.$s(XMM[d], i)
            }
            32 => $v.a.$op(YMM[d], YMM[x], i),
            _ => $v.a.$op(ZMM[d], ZMM[x], i),
        }
    }};
}
use immediate;
impl Vector<'_> {
    fn mov(&mut self, d: usize, x: usize) -> Result {
        if d == x {
            return Ok(());
        }
        copy(self.a, d, x, self.width)
    }
    fn and(&mut self, d: usize, x: usize, y: usize) -> Result {
        binary!(self, d, x, y, andps, vandps, vpandd)
    }
    fn andnot(&mut self, d: usize, x: usize, y: usize) -> Result {
        binary!(self, d, x, y, andnps, vandnps, vpandnd)
    }
    fn or(&mut self, d: usize, x: usize, y: usize) -> Result {
        binary!(self, d, x, y, orps, vorps, vpord)
    }
    fn xor(&mut self, d: usize, x: usize, y: usize) -> Result {
        binary!(self, d, x, y, xorps, vxorps, vpxord)
    }
    fn zero(&mut self, d: usize) -> Result {
        self.xor(d, d, d)
    }
    fn ones(&mut self, d: usize) -> Result {
        match self.width {
            64 => self.a.vpternlogd(ZMM[d], ZMM[d], ZMM[d], 0xff),
            32 => self.a.vpcmpeqd(YMM[d], YMM[d], YMM[d]),
            _ => self.a.pcmpeqd(XMM[d], XMM[d]),
        }
    }
    fn invert(&mut self, d: usize, x: usize) -> Result {
        if self.width == 64 {
            return self.a.vpternlogd(ZMM[d], ZMM[x], ZMM[x], 0x33);
        }
        let t = crate::lir::x64::inst::SCRATCH;
        self.ones(t)?;
        self.xor(d, x, t)
    }
    fn splat(&mut self, d: usize, size: usize, bits: u64) -> Result {
        let mut bytes = [0; 64];
        for slot in bytes[..self.width].chunks_exact_mut(size) {
            slot.copy_from_slice(&bits.to_le_bytes()[..size]);
        }
        let word = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if word == 0 {
            return self.zero(d);
        }
        if word == u64::MAX {
            return self.ones(d);
        }
        let label = self.pool.label(self.a, bytes, self.width);
        load(self.a, d, ptr(label), self.width)
    }
    fn sign_mask(&mut self, size: usize, src: usize) -> Result {
        mask_from_signs(self.a, self.cpu, size, src)
    }
    fn materialize_mask(&mut self, d: usize, size: usize) -> Result {
        materialize_zmm_mask(self.a, d, size)
    }
}

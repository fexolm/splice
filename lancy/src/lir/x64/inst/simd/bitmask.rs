//! Packed mask conversions for SSE2 and AVX2 without predicate registers.
use super::{
    XMM, YMM,
    emit::{Constants, R32},
};
use crate::lir::x64::inst::SCRATCH;
use iced_x86::{IcedError, code_asm::*};

pub(in crate::lir::x64) fn from_bits(
    a: &mut CodeAssembler,
    constants: &mut Constants,
    width: usize,
    size: usize,
    dst: usize,
    src: usize,
) -> Result<(), IcedError> {
    // Each comparison lane tests one bit. Repeat the same bit for both
    // dwords of a qword, so even SSE2 produces a full-width predicate.
    let compare_size = size.min(4);
    let mut mask = [0; 64];
    for (i, elem) in mask[..width].chunks_exact_mut(compare_size).enumerate() {
        let lane = i * compare_size / size;
        let bit = 1u32 << (lane % (8 * compare_size));
        elem.copy_from_slice(&bit.to_le_bytes()[..compare_size]);
    }
    let one_hot = ptr(constants.label(a, mask, width));
    if width == 32 {
        let (d, mask) = (YMM[dst], YMM[SCRATCH]);
        a.vmovd(XMM[dst], R32[src])?;
        if size == 2 {
            a.vpbroadcastw(d, XMM[dst])?;
        } else {
            a.vpbroadcastd(d, XMM[dst])?;
        }
        if size == 1 {
            // VPSHUFB indexes within each 128-bit half of the broadcast.
            let mut indices = [0; 64];
            for (i, index) in indices[..width].iter_mut().enumerate() {
                *index = (i / 8) as u8;
            }
            let order = ptr(constants.label(a, indices, width));
            a.vpshufb(d, d, order)?;
        }
        a.vmovdqu(mask, one_hot)?;
        a.vpand(d, d, mask)?;
        return match compare_size {
            1 => a.vpcmpeqb(d, d, mask),
            2 => a.vpcmpeqw(d, d, mask),
            _ => a.vpcmpeqd(d, d, mask),
        };
    }

    let d = XMM[dst];
    a.movd(d, R32[src])?;
    if size == 1 {
        // Duplicate each of the low two input bytes across its eight lanes.
        a.punpcklbw(d, d)?;
        a.punpcklwd(d, d)?;
        a.punpckldq(d, d)?;
    } else {
        if size == 2 {
            a.pshuflw(d, d, 0)?;
        }
        a.pshufd(d, d, 0)?;
    }
    let mask = XMM[SCRATCH];
    a.movdqu(mask, one_hot)?;
    a.pand(d, mask)?;
    match compare_size {
        1 => a.pcmpeqb(d, mask),
        2 => a.pcmpeqw(d, mask),
        _ => a.pcmpeqd(d, mask),
    }
}

pub(in crate::lir::x64) fn to_bits(
    a: &mut CodeAssembler,
    width: usize,
    size: usize,
    dst: usize,
    src: usize,
) -> Result<(), IcedError> {
    let d = R32[dst];
    match (width, size) {
        (16, 1) => a.pmovmskb(d, XMM[src]),
        (16, 2) => {
            let mask = XMM[SCRATCH];
            a.movdqa(mask, XMM[src])?;
            // Saturation preserves the sign, including for noncanonical masks.
            a.packsswb(mask, mask)?;
            a.pmovmskb(d, mask)?;
            a.and(d, 0xff)
        }
        (16, 4) => a.movmskps(d, XMM[src]),
        (16, 8) => a.movmskpd(d, XMM[src]),
        (32, 1) => a.vpmovmskb(d, YMM[src]),
        (32, 2) => {
            let mask = YMM[SCRATCH];
            a.vpacksswb(mask, YMM[src], YMM[src])?;
            // Each half contains two copies of its eight packed lanes.
            a.vpermq(mask, mask, 0xd8)?;
            a.vpmovmskb(d, XMM[SCRATCH])
        }
        (32, 4) => a.vmovmskps(d, YMM[src]),
        (32, 8) => a.vmovmskpd(d, YMM[src]),
        _ => unreachable!("unsupported vector bitmask"),
    }
}

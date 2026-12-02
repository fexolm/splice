//! `KernelData` is an unsafe trait, but crates that forbid unsafe code
//! still derive it: the `unsafe impl` comes from the derive.
#![forbid(unsafe_code)]

use splice::{KernelData, KernelType};

#[derive(Clone, Copy, KernelType)]
struct Pair {
    a: u8,
    b: u32,
}

#[derive(Clone, Copy, KernelType)]
#[repr(transparent)]
struct Id(u32);

#[test]
fn derives_in_a_crate_that_forbids_unsafe_code() {
    assert_eq!(<Pair as KernelData>::TYPE.bytes(), size_of::<Pair>());
    assert_eq!(<Id as KernelData>::TYPE.bytes(), 4);
}

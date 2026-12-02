// A layout written by hand is unchecked, so `KernelData` is an unsafe
// trait: a safe impl that claims a misaligned field does not compile.
use splice::KernelData;
use splice::hir::{DataType, Field, ScalarType, StructType};

#[derive(Clone, Copy)]
struct Claimed {
    word: u32,
}

impl KernelData for Claimed {
    const TYPE: DataType = DataType::Struct(&StructType {
        name: "Claimed",
        size: 4,
        align: 1,
        fields: &[Field {
            name: "word",
            offset: 0,
            ty: DataType::Scalar(ScalarType::U32),
        }],
    });
}

fn main() {}

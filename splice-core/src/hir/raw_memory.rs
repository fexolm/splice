use super::{ScalarType, ValueType};

pub use splice_target::heap::HeapCall;

/// Raw memory operations. Pointer operands are distinct from borrowed slices.
/// Allocation follows the contract of the corresponding functions in
/// `std::alloc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawMemory {
    Alloc,
    Realloc,
    Dealloc,
    Add(ScalarType),
    Read(ScalarType),
    Write(ScalarType),
    StoreI32Vector,
    GatherI32Vector,
    Address,
}

impl RawMemory {
    pub const fn operands(self) -> &'static [ValueType] {
        use ValueType::RawPtr;
        const INDEX: ValueType = ValueType::Scalar(ScalarType::Index);
        match self {
            Self::Alloc => &[INDEX, INDEX],
            Self::Realloc => &[RawPtr, INDEX, INDEX, INDEX],
            Self::Dealloc => &[RawPtr, INDEX, INDEX],
            Self::Add(_) => &[RawPtr, INDEX],
            Self::Address | Self::Read(_) => &[RawPtr],
            Self::Write(ty) => ty.raw_store_operands(),
            Self::StoreI32Vector | Self::GatherI32Vector => {
                &[RawPtr, ValueType::Vector(ScalarType::I32)]
            }
        }
    }

    pub const fn output(self) -> Option<ValueType> {
        match self {
            Self::Alloc | Self::Realloc | Self::Add(_) => Some(ValueType::RawPtr),
            Self::Read(ty) => Some(ValueType::Scalar(ty)),
            Self::Address => Some(ValueType::Scalar(ScalarType::Index)),
            Self::GatherI32Vector => Some(ValueType::Vector(ScalarType::I32)),
            Self::Dealloc | Self::Write(_) | Self::StoreI32Vector => None,
        }
    }

    pub const fn heap_call(self) -> Option<HeapCall> {
        match self {
            Self::Alloc => Some(HeapCall::Alloc),
            Self::Realloc => Some(HeapCall::Realloc),
            Self::Dealloc => Some(HeapCall::Dealloc),
            _ => None,
        }
    }
}

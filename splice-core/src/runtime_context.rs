//! A synchronous Rust dispatcher borrowed for one native invocation.
use splice_target::abi::{RustFunction, Trap, rust_entry, rust_entry_status};
pub(crate) mod drops;
use std::{
    fmt,
    hash::{Hash, Hasher},
};

/// The operations of a kernel and of methods that use the same runtime object.
/// The generated kernel owns one static root, whose identity is part of linking.
pub struct ContextSignature {
    local: &'static [u32],
    borrows: &'static [u32],
    children: &'static [&'static Self],
    size: u32,
    depth: u32,
}

impl fmt::Debug for ContextSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextSignature")
            .field("local_operations", &self.local.len())
            .field("children", &self.children.len())
            .field("size", &self.size)
            .finish()
    }
}

/// An operation relative to one descriptor. Child operations belong to a
/// contiguous range after the local operations and the earlier children.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextOperation {
    Local(u32),
    Child { index: u32, operation: u32 },
}

/// A range of Rust operations in an active kernel specialization.
#[derive(Clone, Copy)]
pub struct ContextFrame {
    signature: &'static ContextSignature,
    base: u32,
}

const MAX_CONTEXT_DEPTH: u32 = 64;

impl ContextSignature {
    pub const fn new(arities: &'static [u32]) -> Self {
        Self::with_children(arities, &[])
    }

    pub const fn with_children(local: &'static [u32], children: &'static [&'static Self]) -> Self {
        Self::with_borrows(local, &[], children)
    }

    /// # Panics
    ///
    /// On an invalid layout, which is a compile error when this initializes
    /// a `static`: `borrows` must be empty or name one slice count per local
    /// operation, every packet must fit `i32`, and nesting is limited to 64
    /// levels and `u32::MAX` operations.
    ///
    /// ```compile_fail,E0080
    /// # use splice_core::__private::ContextSignature;
    /// // Four billion words do not fit an i32 packet.
    /// static HUGE: ContextSignature = ContextSignature::new(&[u32::MAX]);
    /// ```
    /// ```compile_fail,E0080
    /// # use splice_core::__private::ContextSignature;
    /// // Two operations, but slice counts for one.
    /// static MISMATCH: ContextSignature = ContextSignature::with_borrows(&[1, 1], &[0], &[]);
    /// ```
    /// ```compile_fail,E0080
    /// # use splice_core::__private::ContextSignature;
    /// macro_rules! double {
    ///     ($previous:ident;) => {};
    ///     ($previous:ident; $next:ident $(, $rest:ident)*) => {
    ///         static $next: ContextSignature = ContextSignature::with_children(&[], &[&$previous; 2]);
    ///         double!($next; $($rest),*);
    ///     };
    /// }
    /// static LEAF: ContextSignature = ContextSignature::new(&[2]);
    /// // 2^32 operations.
    /// double!(LEAF; N1, N2, N3, N4, N5, N6, N7, N8, N9, N10, N11, N12, N13, N14, N15, N16,
    ///     N17, N18, N19, N20, N21, N22, N23, N24, N25, N26, N27, N28, N29, N30, N31, N32);
    /// ```
    /// ```
    /// # use splice_core::__private::ContextSignature;
    /// static VALID: ContextSignature = ContextSignature::with_borrows(&[1, 2], &[0, 1], &[]);
    /// assert_eq!(VALID.shape(1), Some((2, 1)));
    /// ```
    pub const fn with_borrows(
        local: &'static [u32],
        borrows: &'static [u32],
        children: &'static [&'static Self],
    ) -> Self {
        assert!(
            local.len() <= u32::MAX as usize && children.len() <= u32::MAX as usize,
            "too many Rust context operations"
        );
        assert!(
            borrows.is_empty() || borrows.len() == local.len(),
            "Rust context slice counts must match its operations"
        );
        let mut i = 0;
        while i < local.len() {
            let slices = if borrows.is_empty() { 0 } else { borrows[i] };
            assert!(
                ContextArguments::packet_layout(local[i], slices).is_some(),
                "Rust context operation packet exceeds i32::MAX bytes"
            );
            i += 1;
        }
        let mut size = local.len() as u32;
        let mut depth = 1;
        i = 0;
        while i < children.len() {
            let child = children[i];
            let Some(next) = size.checked_add(child.size) else {
                panic!("Rust context has more than u32::MAX operations");
            };
            assert!(
                child.depth < MAX_CONTEXT_DEPTH,
                "Rust contexts nest more than 64 levels"
            );
            if depth <= child.depth {
                depth = child.depth + 1;
            }
            size = next;
            i += 1;
        }
        Self {
            local,
            borrows,
            children,
            size,
            depth,
        }
    }

    pub fn operation_at(&self, mut operation: u32) -> Option<ContextOperation> {
        if operation >= self.size {
            return None;
        }
        let local = self.local.len() as u32;
        if operation < local {
            return Some(ContextOperation::Local(operation));
        }
        operation -= local;
        for (index, child) in self.children.iter().enumerate() {
            let size = child.size;
            if operation < size {
                return Some(ContextOperation::Child {
                    index: index as u32,
                    operation,
                });
            }
            operation -= size;
        }
        None
    }

    pub fn shape(&self, mut operation: u32) -> Option<(usize, u32)> {
        let mut signature = self;
        loop {
            match signature.operation_at(operation)? {
                ContextOperation::Local(index) => {
                    let index = index as usize;
                    return Some((
                        signature.local[index] as usize,
                        signature.borrows.get(index).copied().unwrap_or(0),
                    ));
                }
                ContextOperation::Child {
                    index,
                    operation: local,
                } => {
                    signature = signature.children[index as usize];
                    operation = local;
                }
            }
        }
    }
}

impl ContextFrame {
    pub fn root(signature: &'static ContextSignature) -> Self {
        Self { signature, base: 0 }
    }

    pub fn child(self, index: u32) -> crate::Result<Self> {
        let (previous, remaining) = self
            .signature
            .children
            .split_at_checked(index as usize)
            .ok_or_else(|| crate::BuildError::staging("unknown child Rust context"))?;
        let signature = *remaining
            .first()
            .ok_or_else(|| crate::BuildError::staging("unknown child Rust context"))?;
        let mut base = self.base + self.signature.local.len() as u32;
        for child in previous {
            // Root construction validated all counts, and their sum fits u32.
            base += child.size;
        }
        Ok(Self { signature, base })
    }

    pub fn operation(self, local: u32) -> crate::Result<u32> {
        if local as usize >= self.signature.local.len() {
            return Err(crate::BuildError::staging(
                "unknown local Rust context operation",
            ));
        }
        Ok(self.base + local)
    }
}

impl PartialEq for ContextSignature {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for ContextSignature {}

impl Hash for ContextSignature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::ptr::from_ref(self).hash(state);
    }
}

/// The Rust side of a kernel's context operations for one call: native
/// code passes every operation's words and slices in a packet.
pub struct RuntimeContext<'a> {
    signature: &'static ContextSignature,
    invoke: &'a mut dyn FnMut(u32, ContextArguments<'_>) -> u64,
}

impl<'a> RuntimeContext<'a> {
    pub fn new(
        signature: &'static ContextSignature,
        invoke: &'a mut dyn FnMut(u32, ContextArguments<'_>) -> u64,
    ) -> Self {
        Self { signature, invoke }
    }

    pub fn signature(&self) -> &'static ContextSignature {
        self.signature
    }
}

#[repr(C)]
struct SliceView {
    data: *const u8,
    len: u64,
    element: u32,
}

/// Scalars and slice reborrows valid during one opaque Rust operation. Each
/// scalar is an 8-byte word holding the value at its low end; the
/// operation's `u64` result goes back the same way (see
/// [`crate::frontend::scalar::ImportWord`]).
pub struct ContextArguments<'a> {
    words: &'a [PacketWord],
    slices: std::slice::Iter<'a, SliceView>,
}

#[derive(Clone, Copy)]
#[repr(C)]
union PacketWord {
    bits: u64,
    pointer: *mut u8,
}

/// Layout of a native callback packet. Words start at byte zero, and the
/// result overwrites the first eight bytes.
pub struct ContextPacketLayout {
    pub slices_at: u32,
    pub bytes: u32,
}

/// A Rust operation selected when the kernel is staged, with its packet shape.
#[derive(Debug)]
pub struct StaticRustSymbol {
    name: &'static str,
    words: u32,
    slices: u32,
    operation: StaticOperation,
}

#[derive(Debug)]
enum StaticOperation {
    Call(fn(ContextArguments<'_>) -> u64),
    RegisterDrop {
        raw: &'static [bool],
        destructor: fn(ContextArguments<'_>),
    },
    DropLast,
}

pub(crate) static DROP_LAST: StaticRustSymbol = StaticRustSymbol {
    name: "drop",
    words: 0,
    slices: 0,
    operation: StaticOperation::DropLast,
};

impl StaticRustSymbol {
    /// # Panics
    /// If the packet of `words` and `slices` does not fit `i32`, which is a
    /// compile error in a constant.
    ///
    /// ```compile_fail,E0080
    /// # use splice_core::{ContextArguments, StaticRustSymbol};
    /// fn never(_: ContextArguments<'_>) -> u64 { 0 }
    /// static OVERSIZE: StaticRustSymbol = StaticRustSymbol::new("oversize", u32::MAX, 0, never);
    /// ```
    pub const fn new(
        name: &'static str,
        words: u32,
        slices: u32,
        invoke: fn(ContextArguments<'_>) -> u64,
    ) -> Self {
        assert!(
            ContextArguments::packet_layout(words, slices).is_some(),
            "Rust operation packet exceeds i32::MAX bytes"
        );
        Self {
            name,
            words,
            slices,
            operation: StaticOperation::Call(invoke),
        }
    }

    #[doc(hidden)]
    pub const fn new_drop(raw: &'static [bool], destructor: fn(ContextArguments<'_>)) -> Self {
        assert!(raw.len() <= (i32::MAX as usize - STATIC_HEADER as usize) / 8);
        Self {
            name: "register_drop",
            words: raw.len() as u32,
            slices: 0,
            operation: StaticOperation::RegisterDrop { raw, destructor },
        }
    }

    pub(crate) fn registers_drop(&self) -> bool {
        matches!(
            self.operation,
            StaticOperation::RegisterDrop { .. } | StaticOperation::DropLast
        )
    }

    pub(crate) fn raw_operand(&self, i: usize) -> bool {
        matches!(self.operation, StaticOperation::RegisterDrop { raw, .. } if raw[i])
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn shape(&self) -> (u32, u32) {
        (self.words, self.slices)
    }
}

impl<'a> ContextArguments<'a> {
    /// Bytes of one scalar word.
    pub const WORD_BYTES: u32 = 8;
    pub const SLICE_BYTES: u32 = 24;
    pub const LENGTH_OFFSET: u32 = 8;
    pub const ELEMENT_OFFSET: u32 = 16;
    const WRITABLE: u32 = 1 << 31;

    pub const fn view_tag(element: crate::hir::ScalarType, writable: bool) -> u32 {
        element as u32 | if writable { Self::WRITABLE } else { 0 }
    }

    pub const fn packet_layout(words: u32, slices: u32) -> Option<ContextPacketLayout> {
        let slices_at = words as u64 * Self::WORD_BYTES as u64;
        let bytes = slices_at + slices as u64 * Self::SLICE_BYTES as u64;
        if bytes > i32::MAX as u64 {
            return None;
        }
        Some(ContextPacketLayout {
            slices_at: slices_at as u32,
            bytes: bytes as u32,
        })
    }

    /// The bits of operand `index`; only those of its type are meaningful.
    pub fn word(&self, index: usize) -> u64 {
        // SAFETY: all eight bytes of every word are initialized.
        unsafe { self.words[index].bits }
    }

    pub(crate) fn pointer(&self, index: usize) -> *mut u8 {
        // SAFETY: native code writes this typed pointer as an entire word.
        unsafe { self.words[index].pointer }
    }

    fn next<T: crate::BufferElement>(&mut self) -> &'a SliceView {
        let view = self.slices.next().expect("missing Rust slice operand");
        assert_eq!(
            view.element & !Self::WRITABLE,
            T::TYPE as u32,
            "wrong Rust slice element type"
        );
        view
    }

    pub fn read<T: crate::BufferElement>(&mut self) -> &'a [T] {
        let view = self.next::<T>();
        // SAFETY: the caller constructed each view from a verified slice
        // descriptor. Native execution is paused during this callback. The
        // shared views can overlap each other and are disjoint from writable
        // views. The returned borrow cannot outlive this packet.
        unsafe { std::slice::from_raw_parts(view.data.cast(), view.len as usize) }
    }

    pub fn write<T: crate::BufferElement>(&mut self) -> &'a mut [T] {
        let view = self.next::<T>();
        assert_ne!(
            view.element & Self::WRITABLE,
            0,
            "Rust slice operand is read-only"
        );
        // SAFETY: a writable view is derived from a validated exclusive
        // buffer and disjoint from every other view in this packet. The
        // iterator consumes the descriptor and has no cloning interface.
        // Native code does not resume until the returned borrow ends.
        unsafe { std::slice::from_raw_parts_mut(view.data.cast_mut().cast(), view.len as usize) }
    }
}

const _: () = {
    assert!(std::mem::size_of::<SliceView>() == ContextArguments::SLICE_BYTES as usize);
    assert!(std::mem::offset_of!(SliceView, len) == ContextArguments::LENGTH_OFFSET as usize);
    assert!(std::mem::offset_of!(SliceView, element) == ContextArguments::ELEMENT_OFFSET as usize);
};

impl fmt::Debug for RuntimeContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuntimeContext")
            .field("signature", &self.signature)
            .finish_non_exhaustive()
    }
}

/// The Rust function of every context operation: `invoke_context(context,
/// operation, packet, 0)`, where `context` is the [`RuntimeContext`].
pub(crate) static CONTEXT_CALL: RustFunction = RustFunction {
    name: "invoke_context",
    entry: invoke_context,
};

/// The Rust function of every static operation: `invoke_static(_, 0, packet,
/// 0)`, where the packet starts with the [`StaticRustSymbol`].
pub(crate) static STATIC_CALL: RustFunction = RustFunction {
    name: "invoke_static",
    entry: invoke_static,
};

pub(crate) static REGISTER_DROP_CALL: RustFunction = RustFunction {
    name: "register_drop",
    entry: invoke_static,
};

/// The entry of a context operation.
///
/// # Safety
/// `raw` must hold the live, exclusive [`RuntimeContext`] borrow provided by
/// the verified invocation's `BufferArg::context`. `packet` points to
/// aligned, initialized native call workspace for this operation. Its
/// descriptors must point to validated live slices. Every descriptor tagged
/// writable must grant exclusive access and be disjoint from the other views.
/// Neither pointer nor the temporary borrows may be retained.
unsafe extern "C" fn invoke_context(
    raw: *mut u8,
    operation: u32,
    packet: *mut u8,
    _unused: i32,
) -> i64 {
    // SAFETY: The backend verifies the context descriptor and borrows it for
    // this synchronous call. Every context, regardless of the captured Rust
    // types, contains the same erased Rust dispatcher representation.
    let context = unsafe { &mut *raw.cast::<RuntimeContext<'_>>() };
    let Some((words, slices)) = context.signature.shape(operation) else {
        return Trap::Abi.status();
    };
    rust_entry(|| {
        // SAFETY: the native caller supplies initialized, disjoint views and
        // the validated context signature gives the exact packet shape.
        let arguments = unsafe { arguments(packet, words as u32, slices) };
        let result = (context.invoke)(operation, arguments);
        // SAFETY: the packet is at least 8 aligned, writable bytes, and the
        // operands read from it are no longer borrowed.
        unsafe { packet.cast::<u64>().write(result) };
        0
    })
}

/// Bytes before the operands of a static operation's packet: the address of
/// its [`StaticRustSymbol`].
pub const STATIC_HEADER: u32 = 8;

/// The entry of a static operation. Its packet starts with the
/// address of the [`StaticRustSymbol`]; the operands follow at
/// [`STATIC_HEADER`] in the layout of [`ContextArguments`].
///
/// # Safety
/// `packet` holds the address of the live symbol the call was verified
/// against, followed by its operands, as for [`invoke_context`].
unsafe extern "C" fn invoke_static(
    _receiver: *mut u8,
    _operation: u32,
    packet: *mut u8,
    _unused: i32,
) -> i64 {
    // SAFETY: native lowering stores the static descriptor's address at the
    // start of the aligned packet.
    let symbol = unsafe { &*packet.cast::<*const StaticRustSymbol>().read() };
    rust_entry_status(|| {
        // SAFETY: the checked native caller supplies live, aligned,
        // initialized operands of the symbol's shape and the verified slice
        // views for the duration of this call.
        let arguments = unsafe {
            arguments(
                packet.add(STATIC_HEADER as usize),
                symbol.words,
                symbol.slices,
            )
        };
        let result = match symbol.operation {
            StaticOperation::Call(operate) => operate(arguments),
            StaticOperation::RegisterDrop { destructor, .. } => {
                if let Err(trap) = drops::register(destructor, arguments) {
                    return trap.status();
                }
                0
            }
            StaticOperation::DropLast => {
                if let Err(trap) = drops::pop() {
                    return trap.status();
                }
                0
            }
        };
        // SAFETY: the result overwrites the header, which was read above;
        // the packet is at least 8 aligned, writable bytes.
        unsafe { packet.cast::<u64>().write(result) };
        0
    })
}

/// The operands of a packet of `words` and `slices`. The arguments are
/// built where the operation is called: passing them by value through
/// further frames costs a store-forwarding stall on every call.
///
/// # Safety
/// `packet` is a live, aligned packet of that shape, whose views satisfy
/// the aliasing contract of [`ContextArguments`]. Every caller's shape was
/// checked to fit `i32` when its symbol or signature was built.
#[inline(always)]
unsafe fn arguments<'a>(packet: *mut u8, words: u32, slices: u32) -> ContextArguments<'a> {
    let slices_at = words as usize * ContextArguments::WORD_BYTES as usize;
    // SAFETY: the caller's contract.
    unsafe {
        ContextArguments {
            words: std::slice::from_raw_parts(packet.cast::<PacketWord>(), words as usize),
            slices: std::slice::from_raw_parts(packet.add(slices_at).cast(), slices as usize)
                .iter(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ContextFrame, ContextOperation, ContextSignature};

    #[test]
    fn routes_each_child_and_preserves_repeated_and_empty_ranges() {
        static LEAF: ContextSignature = ContextSignature::new(&[2, 1]);
        static EMPTY: ContextSignature = ContextSignature::new(&[]);
        static CHILD: ContextSignature = ContextSignature::with_children(&[0], &[&LEAF]);
        static ROOT: ContextSignature =
            ContextSignature::with_children(&[1], &[&CHILD, &EMPTY, &CHILD]);

        let frame = ContextFrame::root(&ROOT);
        assert_eq!(frame.operation(0).unwrap(), 0);
        assert!(frame.operation(1).is_err());
        assert_eq!(frame.child(0).unwrap().operation(0).unwrap(), 1);
        assert_eq!(
            frame
                .child(0)
                .unwrap()
                .child(0)
                .unwrap()
                .operation(1)
                .unwrap(),
            3
        );
        assert!(frame.child(1).unwrap().operation(0).is_err());
        assert_eq!(
            frame
                .child(2)
                .unwrap()
                .child(0)
                .unwrap()
                .operation(0)
                .unwrap(),
            5
        );
        assert!(frame.child(3).is_err());

        assert_eq!(ROOT.operation_at(0), Some(ContextOperation::Local(0)));
        assert_eq!(
            ROOT.operation_at(3),
            Some(ContextOperation::Child {
                index: 0,
                operation: 2
            })
        );
        assert_eq!(
            ROOT.operation_at(4),
            Some(ContextOperation::Child {
                index: 2,
                operation: 0
            })
        );
        assert_eq!(
            (0..8)
                .map(|i| ROOT.shape(i).map(|(words, _)| words))
                .collect::<Vec<_>>(),
            [
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                None
            ]
        );
    }

    #[test]
    fn expanded_operation_count_must_fit_the_native_operand() {
        macro_rules! double {
            ($previous:ident;) => {};
            ($previous:ident; $next:ident $(, $rest:ident)*) => {
                static $next: ContextSignature =
                    ContextSignature::with_children(&[], &[&$previous; 2]);
                double!($next; $($rest),*);
            };
        }
        static LEAF: ContextSignature = ContextSignature::new(&[2]);
        double!(LEAF;
            N1, N2, N3, N4, N5, N6, N7, N8, N9, N10, N11, N12, N13, N14, N15, N16,
            N17, N18, N19, N20, N21, N22, N23, N24, N25, N26, N27, N28, N29, N30, N31
        );
        assert_eq!(N31.shape((1 << 31) - 1), Some((2, 0)));
        assert_eq!(N31.shape(1 << 31), None);
    }
}

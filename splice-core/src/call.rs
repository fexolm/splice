//! The one call path of every compiled kernel: the checks of a call's
//! arguments, the slice descriptors native code reads, the native entry
//! and the decoding of its status. A backend provides only
//! [`Executable::enter`].
use crate::hir::{BufferArg, BufferKind, Constant, ScalarType};
use crate::{CallError, Target, TargetError, frontend::Signature};

use splice_target::abi::decode_status;

/// A compiled kernel. Scalars and slices have separate argument lists, each
/// following declaration order. Each scalar argument and the result is one
/// word holding the value's [`Constant::bits`]: see [`KernelScalar`](crate::KernelScalar) for
/// the encoding. An error stops execution; completed stores remain visible
/// to the caller.
///
/// # Safety
/// [`enter`](Self::enter) must run code compiled for
/// [`interface`](Self::interface), so that arguments that match the
/// interface are all the code needs to be sound.
pub unsafe trait Executable {
    /// What a call must pass.
    fn interface(&self) -> &Interface;

    /// Run the code on arguments [`call`](Self::call) has checked; the
    /// result's bits above its type may be undefined.
    ///
    /// # Safety
    /// `words` holds one word per parameter of the interface with exactly
    /// its value, and `slices` one descriptor per buffer of the buffer's
    /// kind: a live slice, exclusively borrowed when writable, or an
    /// exclusively borrowed Rust context, for the whole call. If
    /// `interface.requires_unsafe()`, the caller also guarantees the raw
    /// memory operations' preconditions.
    #[doc(hidden)]
    unsafe fn enter(
        &self,
        words: &[u64],
        slices: &[SliceDescriptor],
    ) -> std::result::Result<u64, CallError>;

    /// Call the kernel. Every backend shares this one path: it checks the
    /// arguments against the interface and the calling thread, describes
    /// the slices, enters the code and decodes the trap.
    fn call(
        &self,
        args: &[u64],
        buffers: &mut [BufferArg<'_>],
    ) -> std::result::Result<u64, CallError> {
        // SAFETY: `false` rejects entries with unchecked raw operations.
        unsafe { call::<_, false>(self, args, buffers) }
    }

    /// Call a kernel with raw memory operations and check its arguments.
    ///
    /// # Safety
    /// During this call, every unchecked operation must satisfy its Rust
    /// preconditions, including pointer validity and allocation ownership.
    unsafe fn call_unchecked(
        &self,
        args: &[u64],
        buffers: &mut [BufferArg<'_>],
    ) -> std::result::Result<u64, CallError> {
        // SAFETY: the caller covers the raw operations, and call validates the ABI.
        unsafe { call::<_, true>(self, args, buffers) }
    }
}

// SAFETY: both forward to the kernel they refer to.
unsafe impl<E: Executable + ?Sized> Executable for &E {
    fn interface(&self) -> &Interface {
        (**self).interface()
    }
    unsafe fn enter(
        &self,
        words: &[u64],
        slices: &[SliceDescriptor],
    ) -> std::result::Result<u64, CallError> {
        // SAFETY: the caller's contract, for the same interface.
        unsafe { (**self).enter(words, slices) }
    }
}

// SAFETY: as for `&E`.
unsafe impl<E: Executable + ?Sized> Executable for Box<E> {
    fn interface(&self) -> &Interface {
        (**self).interface()
    }
    unsafe fn enter(
        &self,
        words: &[u64],
        slices: &[SliceDescriptor],
    ) -> std::result::Result<u64, CallError> {
        // SAFETY: the caller's contract, for the same interface.
        unsafe { (**self).enter(words, slices) }
    }
}

/// A slice as native code receives it. A Rust context is a descriptor
/// whose `data` is the context and whose `len` is zero.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SliceDescriptor {
    pub data: *mut u8,
    /// The element count; a backend may limit it (see
    /// [`Interface::with_longest_slice`]).
    pub len: u64,
}

const _: () =
    assert!(size_of::<SliceDescriptor>() == 16 && std::mem::offset_of!(SliceDescriptor, len) == 8);

// A slice element (`hir::Element::Slice`) is read in place from the
// caller's `&[&[T]]` or `&[&str]`: Rust's slice reference must be laid out
// as a descriptor, pointer first and the element count second.
#[allow(unsafe_code)]
const _: () = {
    assert!(size_of::<&[u8]>() == size_of::<SliceDescriptor>());
    assert!(align_of::<&[u8]>() == align_of::<SliceDescriptor>());
    assert!(size_of::<&str>() == size_of::<&[u8]>());
    let fat = std::ptr::slice_from_raw_parts(std::ptr::null::<u64>(), 3);
    // SAFETY: a `*const [u64]` is two words; the null pointer carries no
    // provenance, so both read as integers at compile time.
    let words: [usize; 2] = unsafe { std::mem::transmute(fat) };
    assert!(words[0] == 0 && words[1] == 3);
};

/// The entry LLVM and Cranelift emit: one scalar word per parameter, one
/// descriptor per buffer and the result word, which the caller zeroes. It
/// returns a status ([`crate::Trap::status`]); the result travels in memory.
pub type Entry = unsafe extern "C" fn(
    words: *const u64,
    slices: *const SliceDescriptor,
    result: *mut u64,
) -> i64;

/// Run a native [`Entry`] and decode its status.
///
/// # Safety
/// `entry` must be live code compiled for the interface `words` and
/// `slices` were checked against (see [`Executable::enter`]).
#[inline]
pub unsafe fn enter_native(
    entry: Entry,
    words: &[u64],
    slices: &[SliceDescriptor],
) -> Result<u64, CallError> {
    let mut result = 0;
    // SAFETY: the caller's contract: the arrays match the compiled code,
    // which writes at most the result word.
    let status = unsafe { entry(words.as_ptr(), slices.as_ptr(), &mut result) };
    decode_status(status)
        .map(|_| result)
        .map_err(CallError::from)
}

/// What a compiled kernel expects of a call: the scalar and buffer
/// parameters, the result, and the vector length of the calling thread.
#[derive(Clone, Debug)]
pub struct Interface {
    params: Box<[ScalarType]>,
    result: ScalarType,
    requires_unsafe: bool,
    requires_drop_scope: bool,
    buffers: Box<[BufferKind]>,
    sve: Option<Sve>,
    /// The most elements of a slice argument the code handles.
    longest_slice: usize,
}

/// SVE code depends on the vector length of the thread that runs it, which
/// each thread can set: it is checked on every call, not once at the build.
#[derive(Clone, Copy, Debug)]
struct Sve {
    target: Target,
    /// The code assumes a power-of-two vector length (LLVM's scalable
    /// vectors do).
    power_of_two: bool,
}

impl Interface {
    pub fn new(signature: Signature<'_>) -> Self {
        Self {
            params: signature.params.into(),
            result: signature.result,
            requires_unsafe: false,
            requires_drop_scope: false,
            buffers: signature.buffers.into(),
            sve: None,
            longest_slice: usize::MAX,
        }
    }

    /// The code was compiled for `target` and reads the calling thread's
    /// SVE vector length; with `power_of_two`, it also assumes that the
    /// length is a power of two.
    pub fn with_thread_vector_length(self, target: Target, power_of_two: bool) -> Self {
        Self {
            sve: target.sve().then_some(Sve {
                target,
                power_of_two,
            }),
            ..self
        }
    }

    /// The code handles slices of at most `elements` elements: a longer
    /// argument is rejected with [`crate::SignatureError::Length`] before
    /// the call. Without it, every Rust slice is accepted.
    pub fn with_longest_slice(self, elements: usize) -> Self {
        Self {
            longest_slice: elements,
            ..self
        }
    }

    pub fn signature(&self) -> Signature<'_> {
        Signature::new(&self.params, self.result, &self.buffers)
    }

    pub fn with_unsafe_entry(mut self, required: bool) -> Self {
        self.requires_unsafe = required;
        self
    }

    pub fn requires_unsafe(&self) -> bool {
        self.requires_unsafe
    }

    pub fn with_drop_scope(mut self, required: bool) -> Self {
        self.requires_drop_scope = required;
        self
    }

    #[inline]
    fn check_thread(&self) -> Result<(), TargetError> {
        match self.sve {
            None => Ok(()),
            Some(sve) => sve.check(),
        }
    }
}

impl Sve {
    fn check(self) -> Result<(), TargetError> {
        self.target.check_execution()?;
        if self.power_of_two
            && !splice_target::thread_sve_bytes().is_some_and(usize::is_power_of_two)
        {
            return Err(TargetError::VectorLengthNotPowerOfTwo);
        }
        Ok(())
    }
}

/// Descriptors of this many buffers live on the stack of a call.
const INLINE_SLICES: usize = 8;

/// [`Executable::call`]: check the arguments against the interface, describe
/// the slices, enter the code and keep only the result's bits.
#[inline]
unsafe fn call<E: Executable + ?Sized, const UNCHECKED: bool>(
    kernel: &E,
    args: &[u64],
    buffers: &mut [BufferArg<'_>],
) -> Result<u64, CallError> {
    let interface = kernel.interface();
    if !UNCHECKED && interface.requires_unsafe() {
        return Err(crate::SignatureError::UnsafeKernel.into());
    }
    interface.check_thread()?;
    crate::validate_scalars(&interface.params, args)?;
    crate::validate_buffers(&interface.buffers, buffers, interface.longest_slice)?;
    let enter = |slices: &[SliceDescriptor]| {
        let run = || {
            // SAFETY: descriptors match the compiled interface and unchecked
            // entries' raw operations are covered by the caller.
            unsafe { kernel.enter(args, slices) }
        };
        let word = if interface.requires_drop_scope {
            crate::runtime_context::drops::scope(run)
        } else {
            run()
        }?;
        Ok(Constant::new(interface.result, word).bits())
    };
    if buffers.is_empty() {
        return enter(&[]);
    }
    let describe = |buffer: &mut BufferArg<'_>| SliceDescriptor {
        data: buffer.data(),
        len: buffer.len() as u64,
    };
    let empty = SliceDescriptor {
        data: std::ptr::null_mut(),
        len: 0,
    };
    let mut inline = [empty; INLINE_SLICES];
    let heap: Vec<SliceDescriptor>;
    let slices = if buffers.len() <= INLINE_SLICES {
        for (slot, buffer) in inline.iter_mut().zip(buffers.iter_mut()) {
            *slot = describe(buffer);
        }
        &inline[..buffers.len()]
    } else {
        heap = buffers.iter_mut().map(describe).collect();
        &heap
    };
    // SAFETY: the words and descriptors match the interface the kernel
    // was compiled for: one word per parameter that holds exactly its
    // value, and one descriptor per buffer of its kind, of a live slice
    // (exclusive when writable) or Rust context borrowed for this call.
    enter(slices)
}

/// Identify the native Rust entry whose kernel must create a cleanup scope.
#[doc(hidden)]
pub fn is_drop_registration(entry: &splice_target::abi::RustFunction) -> bool {
    std::ptr::eq(entry, &crate::runtime_context::REGISTER_DROP_CALL)
}

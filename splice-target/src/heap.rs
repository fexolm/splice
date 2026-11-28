//! Calls to the application's Rust global allocator from native kernels.
use std::alloc::{Layout, alloc, dealloc, realloc};

/// Native allocator calls share one signature and use the host C ABI.
pub type Entry = unsafe extern "C" fn(*mut u8, usize, usize, usize) -> *mut u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeapCall {
    Alloc,
    Realloc,
    Dealloc,
}

impl HeapCall {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Alloc => "alloc",
            Self::Realloc => "realloc",
            Self::Dealloc => "dealloc",
        }
    }

    /// Any successful result is a new allocation. A successful realloc
    /// invalidates the old allocation even when it returns the same address.
    pub const fn returns_allocation(self) -> bool {
        !matches!(self, Self::Dealloc)
    }

    pub const fn entry(self) -> Entry {
        match self {
            Self::Alloc => allocate,
            Self::Realloc => reallocate,
            Self::Dealloc => release,
        }
    }
}

unsafe extern "C" fn allocate(
    _ptr: *mut u8,
    size: usize,
    align: usize,
    _new_size: usize,
) -> *mut u8 {
    // SAFETY: the unsafe kernel operation supplies a valid, nonzero layout.
    unsafe { alloc(Layout::from_size_align_unchecked(size, align)) }
}

unsafe extern "C" fn reallocate(
    ptr: *mut u8,
    size: usize,
    align: usize,
    new_size: usize,
) -> *mut u8 {
    // SAFETY: the kernel supplies a live global allocation with the original
    // layout and a nonzero new size valid for its alignment.
    unsafe {
        realloc(
            ptr,
            Layout::from_size_align_unchecked(size, align),
            new_size,
        )
    }
}

unsafe extern "C" fn release(ptr: *mut u8, size: usize, align: usize, _new_size: usize) -> *mut u8 {
    // SAFETY: the kernel supplies a live global allocation and its layout.
    unsafe { dealloc(ptr, Layout::from_size_align_unchecked(size, align)) };
    std::ptr::null_mut()
}

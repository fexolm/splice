//! Pending kernel destructors, scoped to a single synchronous native call.
use super::{ContextArguments, PacketWord};
use crate::{CallError, Trap};
use std::{cell::Cell, ptr};

const INLINE: usize = 4;

thread_local! {
    static ACTIVE: Cell<*mut Stack> = const { Cell::new(ptr::null_mut()) };
}

type Destructor = fn(ContextArguments<'_>);

struct Pending {
    drop_value: Destructor,
    words: Words,
}

enum Words {
    Inline {
        len: usize,
        data: [PacketWord; INLINE],
    },
    Heap(Vec<PacketWord>),
}

impl Pending {
    fn run(self) {
        let words = match &self.words {
            Words::Inline { len, data } => &data[..*len],
            Words::Heap(words) => words,
        };
        (self.drop_value)(ContextArguments {
            words,
            slices: [].iter(),
        });
    }
}

#[derive(Default)]
struct Stack {
    len: usize,
    inline: [Option<Pending>; INLINE],
    heap: Vec<Pending>,
}

impl Stack {
    fn push(&mut self, pending: Pending) -> Result<(), Pending> {
        if self.len < INLINE {
            self.inline[self.len] = Some(pending);
        } else {
            if self.heap.try_reserve(1).is_err() {
                return Err(pending);
            }
            self.heap.push(pending);
        }
        self.len += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<Pending> {
        self.len = self.len.checked_sub(1)?;
        if self.len < INLINE {
            self.inline[self.len].take()
        } else {
            self.heap.pop()
        }
    }
}

fn active<T>(f: impl FnOnce(&mut Stack) -> T) -> Option<T> {
    let stack = ACTIVE.get();
    if stack.is_null() {
        return None;
    }
    // SAFETY: scope stores a pointer to its live stack for this thread.
    // The short borrow ends before any destructor or callback can reenter.
    Some(f(unsafe { &mut *stack }))
}

pub(super) fn register(drop_value: Destructor, args: ContextArguments<'_>) -> Result<(), Trap> {
    let len = args.words.len();
    let words = if len <= INLINE {
        let mut data = [PacketWord { bits: 0 }; INLINE];
        data[..len].copy_from_slice(args.words);
        Words::Inline { len, data }
    } else {
        let mut data = Vec::new();
        if data.try_reserve_exact(len).is_err() {
            drop_value(args);
            return Err(Trap::Allocation);
        }
        data.extend_from_slice(args.words);
        Words::Heap(data)
    };
    let pending = Pending { drop_value, words };
    if ACTIVE.get().is_null() {
        pending.run();
        return Err(Trap::Abi);
    }
    if let Err(pending) = active(|stack| stack.push(pending)).expect("active drop scope") {
        pending.run();
        return Err(Trap::Allocation);
    }
    Ok(())
}

pub(super) fn pop() -> Result<(), Trap> {
    let pending = active(Stack::pop).flatten().ok_or(Trap::Abi)?;
    pending.run();
    Ok(())
}

#[inline(never)]
pub(crate) fn scope<T>(call: impl FnOnce() -> Result<T, CallError>) -> Result<T, CallError> {
    struct Restore(*mut Stack);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
        }
    }

    let mut stack = Stack::default();
    let _restore = Restore(ACTIVE.replace(&raw mut stack));
    let mut result = call();
    while let Some(pending) = active(Stack::pop).flatten() {
        let code = splice_target::abi::rust_entry(|| {
            pending.run();
            0
        });
        if let Err(trap) = splice_target::abi::decode_status(code) {
            let error = CallError::from(trap);
            if result.is_ok() {
                result = Err(error);
            }
        }
    }
    result
}

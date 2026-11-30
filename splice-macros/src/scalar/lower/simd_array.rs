//! Fixed local SIMD arrays are specialization-time collections of register
//! handles. Each mutable slot owns its register, as a named local would.
use super::{Binding, Lower, Scalar, Stage, Value, err, ungroup};
use proc_macro2::TokenStream;
use syn::{Expr, ExprIndex, Local, Pat, Result, Type};

/// An empty literal has no operands to identify a typed SIMD array as runtime.
pub(crate) fn empty_initializer(pat: &Pat, expr: &Expr) -> bool {
    matches!(ungroup(expr), Expr::Array(array) if array.elems.is_empty())
        && matches!(pat, Pat::Type(typed)
            if matches!(&*typed.ty, Type::Array(array)
                if super::simd::vector_type_segment(&array.elem).is_some()))
}

struct Place {
    kind: Scalar,
    mutable: bool,
    register: TokenStream,
}

impl Lower<'_> {
    pub(super) fn simd_array_local(
        &mut self,
        local: &Local,
        init: &Expr,
    ) -> Result<Option<TokenStream>> {
        let init = ungroup(init);
        if !matches!(init, Expr::Array(_) | Expr::Repeat(_)) {
            return Ok(None);
        }
        let (pat, annotation) = match &local.pat {
            Pat::Type(typed) => match &*typed.ty {
                Type::Array(array) => (&*typed.pat, Some(&*array.elem)),
                _ => return Ok(None),
            },
            pat => (pat, None),
        };
        let annotated = annotation.and_then(|ty| Scalar::from_type(ty, self.types));
        let is_simd = |kind| matches!(kind, Scalar::Vector(_) | Scalar::Mask(_));
        if annotated.is_some_and(|kind| !is_simd(kind)) {
            return Ok(None);
        }
        let discover = |expr| match self.expr(expr).ok()?.stage {
            Stage::Reg(kind) if is_simd(kind) => Some(kind),
            _ => None,
        };
        let kind = annotated.or_else(|| match init {
            Expr::Array(array) => array.elems.iter().find_map(discover),
            Expr::Repeat(repeat) => discover(&repeat.expr),
            _ => unreachable!("checked array initializer"),
        });
        let Some(kind) = kind else {
            return Ok(None);
        };
        let name = super::super::named(pat)?;
        let id = &name.ident;
        let root = self.root;
        let mutable = name.mutability.is_some();
        let witness = annotation.and_then(|ty| kind.vector_witness(ty, root, self.types));
        let storage = match init {
            Expr::Array(array) => {
                let values = array
                    .elems
                    .iter()
                    .map(|expr| self.operand(expr, kind))
                    .collect::<Result<Vec<_>>>()?;
                let copy = mutable.then(|| {
                    emit!(for __splice_slot in &mut __splice_slots {
                        *__splice_slot = __splice_builder.copy(*__splice_slot)?;
                    })
                });
                let mutable = mutable.then(|| emit!(mut));
                emit!({
                    let #mutable __splice_slots = ::std::vec![#(#values),*];
                    #copy
                    __splice_slots
                })
            }
            Expr::Repeat(repeat) => {
                let value = self.operand(&repeat.expr, kind)?;
                let len = &repeat.len;
                let element = if mutable {
                    emit!(__splice_builder.copy(__splice_value)?)
                } else {
                    emit!(__splice_value)
                };
                // Do not reserve based on the source's constant length.
                // The existing iteration budget bounds allocation and IR work.
                emit!({
                    let __splice_value = #value;
                    let mut __splice_slots = ::std::vec::Vec::new();
                    for _ in 0..#len {
                        #root::frontend::scalar::specialization_step()?;
                        __splice_slots.push(#element);
                    }
                    __splice_slots
                })
            }
            _ => unreachable!("checked array initializer"),
        };
        self.declare(name, Binding::SimdArray(kind, mutable));
        Ok(Some(emit! {
            #witness
            let #id: ::std::vec::Vec<#root::hir::Reg> = #storage;
        }))
    }

    fn simd_array_place(&self, index: &ExprIndex) -> Result<Option<Place>> {
        let Expr::Path(array) = ungroup(&index.expr) else {
            return Ok(None);
        };
        let Some(Binding::SimdArray(kind, mutable)) = self.binding(array) else {
            return Ok(None);
        };
        let at = &*index.index;
        if !self.body.known(at) {
            return err(at, "SIMD array index must be known at kernel build time");
        }
        let at = self.known_operand(at, Some(Scalar::Index))?;
        let root = self.root;
        let register = emit!({
            let __splice_index: usize = #at;
            #array.get(__splice_index).copied().ok_or_else(||
                #root::BuildError::staging("SIMD array index is out of bounds"))?
        });
        Ok(Some(Place {
            kind,
            mutable,
            register,
        }))
    }

    pub(super) fn simd_array_read(&self, index: &ExprIndex) -> Result<Option<Value>> {
        let Some(Place {
            kind,
            mutable,
            register,
        }) = self.simd_array_place(index)?
        else {
            return Ok(None);
        };
        let code = if mutable {
            emit!({
                let __splice_slot = #register;
                __splice_builder.copy(__splice_slot)?
            })
        } else {
            register
        };
        Ok(Some(Value::new(Stage::Reg(kind), code)))
    }

    pub(super) fn simd_array_write(
        &self,
        index: &ExprIndex,
        right: &Expr,
        op: Option<&str>,
    ) -> Result<Option<Value>> {
        let Some(Place {
            kind,
            mutable,
            register,
        }) = self.simd_array_place(index)?
        else {
            return Ok(None);
        };
        if !mutable {
            return err(index, "assignment requires a mutable local SIMD array");
        }
        let rhs = self.operand(right, kind)?;
        let operands = if let Some(op) = op {
            // Unlike plain assignment and primitive compound assignment,
            // the overloaded SIMD operator evaluates its place first.
            let value = self.simd_compound(kind, op, emit!(__splice_slot), rhs, index)?;
            emit!(let __splice_slot = #register; let __splice_assigned_value = #value;)
        } else {
            emit!(let __splice_assigned_value = #rhs; let __splice_slot = #register;)
        };
        Ok(Some(Value::unit(emit!({
            #operands
            __splice_builder.assign(__splice_slot, __splice_assigned_value)?;
        }))))
    }
}

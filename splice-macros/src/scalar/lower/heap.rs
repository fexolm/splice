use super::{Binding, Lower, Scalar, Stage, Value, err};
use crate::kast::types::Primitive;
use proc_macro2::{Ident, TokenStream};
use syn::{ExprCall, ExprMethodCall, ExprPath, GenericArgument, Result};

pub(crate) fn heap_path(path: &ExprPath) -> bool {
    operation(path).is_some() || layout_constructor(path).is_some()
}

fn operation(path: &ExprPath) -> Option<(&'static str, &'static str)> {
    if path.qself.is_some() || path.path.segments.len() != 3 {
        return None;
    }
    let mut segments = path.path.segments.iter();
    let crate_name = &segments.next()?.ident;
    if !(crate_name == "std" || crate_name == "alloc") || segments.next()?.ident != "alloc" {
        return None;
    }
    match segments.next()?.ident.to_string().as_str() {
        "alloc" => Some(("Alloc", "alloc")),
        "realloc" => Some(("Realloc", "realloc")),
        "dealloc" => Some(("Dealloc", "dealloc")),
        _ => None,
    }
}

fn layout_constructor(path: &ExprPath) -> Option<&syn::PathSegment> {
    if path.qself.is_some() || path.path.segments.len() != 4 {
        return None;
    }
    let mut segments = path.path.segments.iter();
    let root = &segments.next()?.ident;
    if !(root == "std" || root == "core" || root == "alloc")
        || segments.next()?.ident != "alloc"
        || segments.next()?.ident != "Layout"
    {
        return None;
    }
    let method = segments.next()?;
    matches!(
        method.ident.to_string().as_str(),
        "new" | "from_size_align_unchecked" | "from_size_align" | "array"
    )
    .then_some(method)
}

impl Lower<'_> {
    pub(super) fn raw(&self, op: TokenStream, operands: &[TokenStream], stage: Stage) -> Value {
        let root = self.root;
        let result = if stage == Stage::Unit {
            emit!(let _ = __splice_builder.raw_memory(#root::hir::RawMemory::#op, &operands)?;)
        } else {
            emit!(__splice_builder.raw_memory(#root::hir::RawMemory::#op, &operands)?
                .ok_or_else(|| #root::BuildError::verify("raw memory operation has no result"))?)
        };
        Value::new(stage, emit!({let operands = [#(#operands),*]; #result}))
    }

    pub(super) fn heap_call(&self, call: &ExprCall, path: &ExprPath) -> Result<Option<Value>> {
        if let Some(constructor) = layout_constructor(path) {
            if constructor.ident == "new" {
                let generics = &constructor.arguments;
                let size = self.constant(emit!(layout.size()));
                let align = self.constant(emit!(layout.align()));
                return Ok(Some(Value::new(
                    Stage::Layout,
                    emit!({
                        let mut standard = ::core::alloc::Layout::new #generics;
                        standard = #path;
                        let layout = standard();
                        (#size, #align)
                    }),
                )));
            }
            if constructor.ident != "from_size_align_unchecked" {
                return Ok(None);
            }
            if call.args.len() != 2 {
                return err(
                    call,
                    "Layout::from_size_align_unchecked expects size and alignment",
                );
            }
            let size = self.operand(&call.args[0], Scalar::Index)?;
            let align = self.operand(&call.args[1], Scalar::Index)?;
            return Ok(Some(Value::new(
                Stage::Layout,
                emit!({
                    #[allow(unused_assignments)]
                    let mut standard = ::core::alloc::Layout::from_size_align_unchecked;
                    standard = #path;
                    let _ = standard;
                    (#size, #align)
                }),
            )));
        }
        let Some((op, name)) = operation(path) else {
            return Ok(None);
        };
        let op_ident = Ident::new(op, path.path.segments.last().unwrap().ident.span());
        let name = Ident::new(name, op_ident.span());
        let pointer = Scalar::RawPtr(Primitive::U8);
        let (stage, n, layout_index) = match op {
            "Alloc" => (Stage::Reg(pointer), 1, 0),
            "Realloc" => (Stage::Reg(pointer), 3, 1),
            _ => (Stage::Unit, 2, 1),
        };
        if call.args.len() != n {
            return err(call, "invalid raw allocator operands");
        }
        let layout = self.expr(&call.args[layout_index])?;
        let fields = match layout.stage {
            Stage::Layout => layout.code,
            Stage::Host => {
                let size = self.constant(emit!(layout.size()));
                let align = self.constant(emit!(layout.align()));
                emit!({let layout: ::core::alloc::Layout = #layout; (#size, #align)})
            }
            _ => {
                return err(
                    &call.args[layout_index],
                    "use a known Layout or Layout::from_size_align_unchecked for a runtime layout",
                );
            }
        };
        let ptr = (layout_index != 0)
            .then(|| self.operand(&call.args[0], pointer))
            .transpose()?;
        let receiver = ptr.map(|ptr| emit!(let __splice_raw_ptr = #ptr;));
        let mut operands = Vec::new();
        if layout_index != 0 {
            operands.push(emit!(__splice_raw_ptr));
        }
        operands.extend([emit!(__splice_size), emit!(__splice_align)]);
        if n == 3 {
            operands.push(self.operand(&call.args[2], Scalar::Index)?);
        }
        let value = self.raw(emit!(#op_ident), &operands, stage);
        Ok(Some(Value::new(
            stage,
            emit!({
                #[allow(unused_assignments)]
                let mut standard = ::std::alloc::#name;
                standard = #path;
                let _ = standard;
                #receiver
                let (__splice_size, __splice_align) = #fields;
                #value
            }),
        )))
    }

    pub(super) fn checked_layout(&self, method: &ExprMethodCall) -> Result<Option<Value>> {
        use syn::Expr;
        if method.method != "unwrap" || !method.args.is_empty() {
            return Ok(None);
        }
        let Expr::Call(call) = &*method.receiver else {
            return Ok(None);
        };
        let Expr::Path(path) = &*call.func else {
            return Ok(None);
        };
        let Some(constructor) = layout_constructor(path) else {
            return Ok(None);
        };
        let root = self.root;
        let body = match constructor.ident.to_string().as_str() {
            "from_size_align" if call.args.len() == 2 => {
                let size = self.operand(&call.args[0], Scalar::Index)?;
                let align = self.operand(&call.args[1], Scalar::Index)?;
                emit!({
                    #[allow(unused_assignments)]
                    let mut standard = ::core::alloc::Layout::from_size_align;
                    standard = #path;
                    let _ = standard;
                    let (size, align) = (#size, #align);
                    #root::frontend::scalar::check_layout(__splice_builder, size, align)?;
                    (size, align)
                })
            }
            "array" if call.args.len() == 1 => {
                let generics = &constructor.arguments;
                let syn::PathArguments::AngleBracketed(types) = generics else {
                    return err(
                        call,
                        "use Layout::array::<T>(count).unwrap() with an explicit element type",
                    );
                };
                let Some(GenericArgument::Type(ty)) =
                    types.args.first().filter(|_| types.args.len() == 1)
                else {
                    return err(call, "Layout::array expects one element type");
                };
                let count = self.operand(&call.args[0], Scalar::Index)?;
                emit!({
                    #[allow(unused_assignments)]
                    let mut standard = ::core::alloc::Layout::array::<#ty>;
                    standard = #path;
                    let _ = standard;
                    let count = #count;
                    #root::frontend::scalar::array_layout::<#ty>(__splice_builder, count)?
                })
            }
            _ => return Ok(None),
        };
        Ok(Some(Value::new(Stage::Layout, body)))
    }

    pub(super) fn raw_method(
        &self,
        call: &ExprMethodCall,
        receiver: Value,
        ty: Primitive,
    ) -> Result<Value> {
        let pointee = Scalar::of(ty).expect("a supported raw element");
        let scalar = self.scalar_type(pointee);
        let pointer = receiver.code;
        match call.method.to_string().as_str() {
            "add" if call.args.len() == 1 => {
                let index = self.operand(&call.args[0], Scalar::Index)?;
                Ok(self.raw(
                    emit!(Add(#scalar)),
                    &[pointer, index],
                    Stage::Reg(Scalar::RawPtr(ty)),
                ))
            }
            "read" if call.args.is_empty() => {
                Ok(self.raw(emit!(Read(#scalar)), &[pointer], Stage::Reg(pointee)))
            }
            "write" if call.args.len() == 1 => {
                let value = self.operand(&call.args[0], pointee)?;
                Ok(self.raw(emit!(Write(#scalar)), &[pointer, value], Stage::Unit))
            }
            "is_null" if call.args.is_empty() => {
                let address = self.raw(emit!(Address), &[pointer], Stage::Reg(Scalar::Index));
                let result = self.bin("Eq", address.code, self.constant(emit!(0usize)));
                Ok(Value::new(Stage::Reg(Scalar::Bool), result))
            }
            "cast" if call.args.is_empty() => {
                let ty = call.turbofish.as_ref().and_then(|args| {
                    let GenericArgument::Type(ty) = args.args.first()? else {
                        return None;
                    };
                    Primitive::of(ty).filter(|ty| ty.is_kernel_scalar())
                });
                let Some(ty) = ty else {
                    return err(call, "cast::<T> needs a kernel scalar pointee");
                };
                Ok(Value::new(Stage::Reg(Scalar::RawPtr(ty)), pointer))
            }
            _ => err(
                call,
                "raw pointer method is not supported in a Splice kernel",
            ),
        }
    }

    pub(super) fn local_layout(&mut self, pat: &syn::Pat, value: Value) -> Result<TokenStream> {
        let name = super::super::named(pat)?;
        if name.mutability.is_some() {
            return err(pat, "a runtime Layout binding must be immutable");
        }
        self.declare(name, Binding::Layout);
        let id = &name.ident;
        Ok(emit!(let #id = #value;))
    }
}

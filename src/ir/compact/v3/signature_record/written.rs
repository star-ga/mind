// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The strict reader of the written form of a type: the texts that `render_type`
//! gives and no other one. A source parser is no substitute: it takes blanks and
//! other spellings, and it cannot read `&[T; N]`, which an alias target gives.

use std::collections::BTreeMap;
use std::mem::size_of;

use crate::ast::{SparseLayout, TypeAnn};
use crate::types::ShapeDim;
use crate::types::intern::try_intern_str;

use super::read::Charge;

/// The most types inside of each other, as the parser limit of the instructions.
const MAX_DEPTH: usize = 256;
/// The names of the form `q64` that are types.
const SCALARS: [&str; 12] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64", "q16",
];

pub(super) enum Refused {
    /// The text is no written type.
    Form,
    /// The type would take more than the budget of this parse.
    Size,
}

/// The type of `text`, which must be one written type and nothing else.
pub(super) fn read(
    text: &str,
    structs: &BTreeMap<String, Vec<String>>,
    charge: Charge,
) -> Result<TypeAnn, Refused> {
    let mut r = Reader {
        rest: text,
        structs,
        charge,
    };
    let ty = r.ty(0)?;
    if r.rest.is_empty() {
        Ok(ty)
    } else {
        Err(Refused::Form)
    }
}

struct Reader<'a> {
    rest: &'a str,
    structs: &'a BTreeMap<String, Vec<String>>,
    charge: Charge,
}

impl<'a> Reader<'a> {
    fn eat(&mut self, token: &str) -> bool {
        let rest = self.rest.strip_prefix(token);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn need(&mut self, token: &str) -> Result<(), Refused> {
        if self.eat(token) {
            Ok(())
        } else {
            Err(Refused::Form)
        }
    }

    fn pay(&self, bytes: usize) -> Result<(), Refused> {
        (self.charge)(bytes).map_err(|_| Refused::Size)
    }

    fn owned(&self, text: &str) -> Result<String, Refused> {
        self.pay(size_of::<String>() + text.len())?;
        Ok(text.to_string())
    }

    fn at_digit(&self) -> bool {
        self.rest.starts_with(|c: char| c.is_ascii_digit())
    }

    /// The longest start of the rest whose bytes all satisfy `of`.
    fn span(&mut self, of: fn(u8) -> bool) -> &'a str {
        let end = self.rest.bytes().position(|b| !of(b));
        let (head, rest) = self.rest.split_at(end.unwrap_or(self.rest.len()));
        self.rest = rest;
        head
    }

    fn word(&mut self) -> Result<&'a str, Refused> {
        if self.at_digit() {
            return Err(Refused::Form);
        }
        let word = self.span(|b| b.is_ascii_alphanumeric() || b == b'_');
        if word.is_empty() {
            Err(Refused::Form)
        } else {
            Ok(word)
        }
    }

    fn digits(&mut self) -> Result<&'a str, Refused> {
        let digits = self.span(|b| b.is_ascii_digit());
        if digits.is_empty() {
            Err(Refused::Form)
        } else {
            Ok(digits)
        }
    }

    /// A number as a writer prints it: no leading zero.
    fn number<T: std::str::FromStr>(&mut self) -> Result<T, Refused> {
        let digits = self.digits()?;
        if digits.len() > 1 && digits.starts_with('0') {
            return Err(Refused::Form);
        }
        digits.parse().map_err(|_| Refused::Form)
    }

    /// `a`, or a module path `a.b.c`.
    fn path(&mut self) -> Result<&'a str, Refused> {
        let start = self.rest;
        self.word()?;
        while self.eat(".") {
            self.word()?;
        }
        Ok(&start[..start.len() - self.rest.len()])
    }

    /// The items up to `close`, separated by `, `.
    fn list<T>(
        &mut self,
        close: &str,
        mut item: impl FnMut(&mut Self) -> Result<T, Refused>,
    ) -> Result<Vec<T>, Refused> {
        let mut items = Vec::new();
        if self.eat(close) {
            return Ok(items);
        }
        loop {
            items.push(item(self)?);
            if !self.eat(", ") {
                self.need(close)?;
                return Ok(items);
            }
        }
    }

    fn inner(&mut self, depth: usize) -> Result<Box<TypeAnn>, Refused> {
        self.ty(depth + 1).map(Box::new)
    }

    fn types(&mut self, close: &str, depth: usize) -> Result<Vec<TypeAnn>, Refused> {
        self.list(close, |r| r.ty(depth + 1))
    }

    /// After `&[`: a slice `&[T]`, or a reference to an array `&[T; N]`.
    fn bracket(&mut self, mutable: bool, depth: usize) -> Result<TypeAnn, Refused> {
        let element = self.inner(depth)?;
        if self.eat("]") {
            return Ok(TypeAnn::Slice { mutable, element });
        }
        let target = Box::new(self.array(element)?);
        Ok(TypeAnn::Ref { mutable, target })
    }

    /// After the element of an array: `; N]`.
    fn array(&mut self, element: Box<TypeAnn>) -> Result<TypeAnn, Refused> {
        self.pay(size_of::<TypeAnn>())?;
        self.need("; ")?;
        let length = self.number()?;
        self.need("]")?;
        Ok(TypeAnn::Array { element, length })
    }

    /// After `(`: `()`, `(T,)` or `(T, U)`.
    fn tuple(&mut self, depth: usize) -> Result<TypeAnn, Refused> {
        let mut elements = Vec::new();
        if !self.eat(")") {
            elements.push(self.ty(depth + 1)?);
            if !self.eat(",)") {
                self.need(", ")?;
                loop {
                    elements.push(self.ty(depth + 1)?);
                    if !self.eat(", ") {
                        self.need(")")?;
                        break;
                    }
                }
            }
        }
        Ok(TypeAnn::Tuple { elements })
    }

    /// `dtype[dims]>` of a tensor.
    fn tensor(&mut self) -> Result<(String, Vec<String>), Refused> {
        let dtype = self.path()?;
        let dtype = self.owned(dtype)?;
        self.need("[")?;
        let dims = self.list("]", |r| {
            let dim = if r.at_digit() { r.digits() } else { r.word() }?;
            r.owned(dim)
        })?;
        self.need(">")?;
        Ok((dtype, dims))
    }

    /// After `tensor<sparse[`.
    fn sparse(&mut self, depth: usize) -> Result<TypeAnn, Refused> {
        let layout = match self.word()? {
            "csr" => SparseLayout::Csr,
            "csc" => SparseLayout::Csc,
            "coo" => SparseLayout::Coo,
            "bsr" => SparseLayout::Bsr,
            _ => return Err(Refused::Form),
        };
        self.need("], ")?;
        let element = self.inner(depth)?;
        self.need("[")?;
        let shape = self.list("]", |r| {
            r.pay(size_of::<ShapeDim>())?;
            if r.at_digit() {
                return r.number().map(ShapeDim::Known);
            }
            let symbol = try_intern_str(r.word()?).ok_or(Refused::Size)?;
            Ok(ShapeDim::Sym(symbol))
        })?;
        self.need(">")?;
        Ok(TypeAnn::SparseTensor {
            layout,
            element,
            shape,
        })
    }

    /// A scalar, or a name of the module or of a module path, with its arguments.
    fn named(&mut self, depth: usize) -> Result<TypeAnn, Refused> {
        let name = self.path()?;
        let scalar = match name {
            "i32" => Some(TypeAnn::ScalarI32),
            "i64" => Some(TypeAnn::ScalarI64),
            "f32" => Some(TypeAnn::ScalarF32),
            "f64" => Some(TypeAnn::ScalarF64),
            "bool" => Some(TypeAnn::ScalarBool),
            "u32" => Some(TypeAnn::ScalarU32),
            _ => None,
        };
        if let Some(scalar) = scalar {
            return Ok(scalar);
        }
        if self.eat("<") {
            let name = self.owned(name)?;
            let args = self.types(">", depth)?;
            return Ok(TypeAnn::Generic { name, args });
        }
        // `bytes[32]`: the size is a part of the name. Any other `[` opens the shape of a
        // sparse tensor.
        let behind = self.rest;
        if self.eat("[") {
            let size = self.span(|b| b.is_ascii_digit());
            if !size.is_empty() && self.eat("]") {
                self.pay(name.len() + size.len())?;
                return Ok(TypeAnn::Named(format!("{name}[{size}]")));
            }
            self.rest = behind;
        }
        if no_scalar(name) && !self.structs.contains_key(name) {
            return Err(Refused::Form);
        }
        self.owned(name).map(TypeAnn::Named)
    }

    fn ty(&mut self, depth: usize) -> Result<TypeAnn, Refused> {
        if depth >= MAX_DEPTH {
            return Err(Refused::Form);
        }
        self.pay(size_of::<TypeAnn>())?;
        if self.eat("extern \"C\" fn(") {
            let params = self.types(")", depth)?;
            let ret = match self.eat(" -> ") {
                true => Some(self.inner(depth)?),
                false => None,
            };
            return Ok(TypeAnn::FnPtr { params, ret });
        }
        for (token, mutable) in [("*const ", false), ("*mut ", true)] {
            if self.eat(token) {
                let pointee = self.inner(depth)?;
                return Ok(TypeAnn::RawPtr { mutable, pointee });
            }
        }
        for (token, mutable) in [("&mut [", true), ("&[", false)] {
            if self.eat(token) {
                return self.bracket(mutable, depth);
            }
        }
        for (token, mutable) in [("&mut ", true), ("&", false)] {
            if self.eat(token) {
                let target = self.inner(depth)?;
                return Ok(TypeAnn::Ref { mutable, target });
            }
        }
        if self.eat("[") {
            let element = self.inner(depth)?;
            return self.array(element);
        }
        if self.eat("(") {
            return self.tuple(depth);
        }
        if self.eat("diff tensor<") {
            let (dtype, dims) = self.tensor()?;
            return Ok(TypeAnn::DiffTensor { dtype, dims });
        }
        if self.eat("tensor<sparse[") {
            return self.sparse(depth);
        }
        if self.eat("tensor<") {
            let (dtype, dims) = self.tensor()?;
            return Ok(TypeAnn::Tensor {
                dtype,
                dims,
                angle_bracket_form: false,
            });
        }
        self.named(depth)
    }
}

/// `q64`, `u7`, `f128`: the name of a scalar that the language does not have.
fn no_scalar(name: &str) -> bool {
    let shaped = name.strip_prefix(['i', 'u', 'f', 'q']);
    let shaped = shaped.is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    shaped && !SCALARS.contains(&name)
}

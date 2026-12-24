//! Proc macros for the spec plane.
//!
//! The spec plane requires every schema leaf to register an enforcer symbol at
//! build time. This
//! crate generates the boilerplate that connects Rust struct names to registry
//! entries — platform-critical code where an under-enumeration bug would make
//! coverage lie.
//!
//! # Usage
//!
//! Derive [`SpecLeaf`] on a spec struct defined in `golem_core::spec` or a consumer
//! crate. The macro adds a `LEAF_NAME` constant matching the type name for the
//! enforcer registry to reference:
//!
//! ```
//! use golem_core_macros::SpecLeaf;
//!
//! #[derive(SpecLeaf)]
//! struct ExampleLeaf {
//!     max_items: u32,
//! }
//!
//! assert_eq!(ExampleLeaf::LEAF_NAME, "ExampleLeaf");
//! ```
//!
//! # Status
//!
//! Only [`SpecLeaf`] exists today. Two-sided consumption reconciliation and
//! golden leaf-list snapshots described in the design docs are not generated
//! here yet.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, DeriveInput};

/// Derive spec-plane leaf metadata for a struct.
///
/// Adds an inherent `LEAF_NAME` constant equal to the struct's identifier.
/// Intended for types that appear in the closed schema union and must register
/// an enforcer in CI.
#[proc_macro_derive(SpecLeaf)]
pub fn spec_leaf(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let name = input.ident;
    TokenStream::from(quote! {
        impl #name {
            /// Registry name for this schema leaf (`stringify!(#name)`).
            pub const LEAF_NAME: &'static str = stringify!(#name);
        }
    })
}

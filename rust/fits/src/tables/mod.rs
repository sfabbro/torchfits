//! Tables: which rows and columns are where, and what they hold.

pub mod arrow;
mod cells;
pub mod filter;
mod formula;
pub mod layout;
pub mod packed;
mod passing;
pub mod read;
mod text;

pub(crate) use cells::copy_cells;
pub use filter::{Literal, Op, Part, Plan, Step, Subject, Terms, Test};
pub use formula::{Function, Term};
pub use layout::{Column, Table};
pub use read::{Choice, Parts, Reader, Values};

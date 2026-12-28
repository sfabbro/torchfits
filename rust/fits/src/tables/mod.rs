//! Tables: which rows and columns are where, and what they hold.

pub mod arrow;
mod cells;
pub mod filter;
pub mod layout;
pub mod packed;
mod passing;
pub mod read;
mod text;

pub(crate) use cells::copy_cells;
pub use filter::{Literal, Op, Plan, Step, Terms, Test};
pub use layout::{Column, Table};
pub use read::{Choice, Parts, Reader, Values};

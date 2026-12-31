//! Stand-in for the `proof` module in builds without `std`.
//!
//! DRAT and LRAT proofs are written to files, so they need `std`. The solver
//! keeps its writers in an `Option` that only `enable_drat_proof` and
//! `enable_lrat_proof` fill, and those do not exist here. The types below have
//! no values, which makes the compiler prove that the `Option`s stay `None`,
//! and the search code needs no `cfg` of its own.

use crate::literal::Lit;
use core::convert::Infallible;

/// A DRAT writer that cannot exist.
#[derive(Debug)]
pub(crate) enum DratWriter {}

impl DratWriter {
    pub(crate) fn add_clause(&mut self, _lits: &[Lit]) -> Result<(), Infallible> {
        match *self {}
    }

    pub(crate) fn delete_clause(&mut self, _lits: &[Lit]) -> Result<(), Infallible> {
        match *self {}
    }

    pub(crate) fn disable(&mut self) {
        match *self {}
    }
}

/// An LRAT writer that cannot exist.
#[derive(Debug)]
pub(crate) enum LratWriter {}

impl LratWriter {
    pub(crate) fn add_clause(&mut self, _lits: &[Lit], _hints: &[u64]) -> Result<u64, Infallible> {
        match *self {}
    }

    pub(crate) fn reserve_original_id(&mut self) -> u64 {
        match *self {}
    }

    pub(crate) fn delete_clause(&mut self, _clause_id: u64) -> Result<(), Infallible> {
        match *self {}
    }

    pub(crate) fn add_empty_clause(&mut self, _hints: &[u64]) -> Result<u64, Infallible> {
        match *self {}
    }

    pub(crate) fn flush(&mut self) -> Result<(), Infallible> {
        match *self {}
    }
}

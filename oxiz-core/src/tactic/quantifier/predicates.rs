//! Quantifier-presence queries over terms and goals.
//!
//! Split out of the former single-file `tactic/quantifier.rs`; see
//! [`super`] for the module layout. Pure code motion.

use crate::ast::TermManager;
pub use crate::ast::traversal::contains_quantifier;
#[allow(unused_imports)]
use crate::prelude::*;

use crate::tactic::Goal;

/// Check if a goal contains any quantifiers
#[must_use]
pub fn goal_has_quantifiers(goal: &Goal, manager: &TermManager) -> bool {
    goal.assertions
        .iter()
        .any(|&a| contains_quantifier(a, manager))
}

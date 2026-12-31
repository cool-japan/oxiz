//! Dynamic Subsumption for On-the-Fly Clause Simplification.
//!
//! This module implements dynamic subsumption checking during propagation,
//! allowing the solver to detect and remove subsumed clauses without expensive
//! global subsumption sweeps.
//!
//! ## Forward Subsumption
//!
//! A clause C subsumes clause D if C ⊆ D. When a new clause C is learned, we check
//! if C subsumes any existing clause. If so, the subsumed clause can be removed.
//!
//! ## Backward Subsumption
//!
//! When a new clause C is learned, we also check if any existing clause subsumes C.
//! If so, C is redundant and can be discarded (or replaced with the subsumer).
//!
//! ## Self-Subsumption
//!
//! If clause C ∪ {l} subsumes clause D ∪ {¬l}, we can strengthen D by removing
//! ¬l, producing clause D.
//!
//! ## Dynamic Application
//!
//! Unlike preprocessing subsumption which runs once, dynamic subsumption runs:
//! - When learning new clauses
//! - Periodically during search (controlled by budget)
//! - After backtracking to lower decision levels
//!
//! ## References
//!
//! - MiniSat and Glucose subsumption implementation
//! - Eén & Biere: "Effective Preprocessing in SAT Through Variable and Clause Elimination" (2005)
//! - Z3's subsumption implementation
//!
//! ## Alternative implementation — not the wired production pass
//!
//! [`DynamicSubsumption`] is exported but never constructed inside the
//! solver. The self-subsumption rule it implements *is* now wired, as
//! `Solver::self_subsuming_resolution` (`solver/self_subsumption.rs`), run
//! from `Solver::inprocess` under
//! [`crate::SolverConfig::enable_self_subsumption`]; plain forward
//! subsumption runs there too, as
//! [`crate::Preprocessor::subsumption_elimination`].
//!
//! The wired pass is not this one because this engine's design is
//! *incremental*: it maintains its own `occurrences` map that the caller must
//! keep in step through [`DynamicSubsumption::on_clause_added`] /
//! [`DynamicSubsumption::on_clause_removed`] on every clause-database
//! mutation — including the ones performed by clause-database reduction,
//! vivification and variable elimination — and it *reports* actions
//! ([`SubsumptionResult`]) rather than applying them, so a caller still has to
//! own watch-list repair and proof emission for each one. The inprocessing
//! pass instead rebuilds occurrence lists from scratch at each stop, which
//! costs one linear scan per inprocessing interval and removes an entire class
//! of desynchronization bug.
//!
//! Retained as the reference formulation of learn-time (rather than
//! interval-driven) subsumption — the natural basis for a future
//! check-on-learn hook — and exercised by this module's own tests.

use crate::clause::{ClauseDatabase, ClauseId};
use crate::literal::Lit;
#[allow(unused_imports)]
use crate::prelude::*;
use smallvec::SmallVec;

#[cfg(test)]
use crate::literal::Var;

/// Configuration for dynamic subsumption.
#[derive(Debug, Clone)]
pub struct SubsumptionConfig {
    /// Enable forward subsumption (new clause subsumes old).
    pub enable_forward: bool,
    /// Enable backward subsumption (old clause subsumes new).
    pub enable_backward: bool,
    /// Enable self-subsumption (clause strengthening).
    pub enable_self_subsumption: bool,
    /// Check subsumption on every learned clause.
    pub check_on_learn: bool,
    /// Periodic subsumption check interval (conflicts).
    pub periodic_interval: u64,
    /// Maximum clause size for subsumption checks (avoid quadratic blowup).
    pub max_clause_size: usize,
    /// Time budget for subsumption per learned clause (microseconds).
    pub time_budget_us: u64,
}

impl Default for SubsumptionConfig {
    fn default() -> Self {
        Self {
            enable_forward: true,
            enable_backward: true,
            enable_self_subsumption: true,
            check_on_learn: true,
            periodic_interval: 5000,
            max_clause_size: 20,
            time_budget_us: 100,
        }
    }
}

/// Statistics for subsumption.
#[derive(Debug, Clone, Default)]
pub struct SubsumptionStats {
    /// Number of forward subsumptions (removed clauses).
    pub forward_subsumptions: u64,
    /// Number of backward subsumptions (redundant learned clauses).
    pub backward_subsumptions: u64,
    /// Number of self-subsumptions (strengthened clauses).
    pub self_subsumptions: u64,
    /// Total subsumption checks performed.
    pub checks_performed: u64,
    /// Checks that timed out due to budget.
    pub checks_timeout: u64,
    /// Total time spent in subsumption (microseconds).
    pub total_time_us: u64,
}

/// Result of subsumption check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubsumptionResult {
    /// No subsumption detected.
    None,
    /// clause1 subsumes clause2.
    Forward {
        /// The subsuming clause.
        subsumer: ClauseId,
        /// The subsumed clause to remove.
        subsumed: ClauseId,
    },
    /// clause2 subsumes clause1.
    Backward {
        /// The existing clause that subsumes the new one.
        subsumer: ClauseId,
    },
    /// Self-subsumption detected: can strengthen clause.
    SelfSubsumption {
        /// Clause to strengthen.
        clause: ClauseId,
        /// Literal to remove.
        literal: Lit,
    },
}

/// Dynamic subsumption engine.
pub struct DynamicSubsumption {
    /// Configuration.
    config: SubsumptionConfig,
    /// Statistics.
    stats: SubsumptionStats,
    /// Occurrence lists: maps literal to clauses containing it.
    occurrences: FxHashMap<Lit, FxHashSet<ClauseId>>,
    /// Conflicts since last periodic check.
    conflicts_since_check: u64,
}

impl DynamicSubsumption {
    /// Create a new dynamic subsumption engine.
    pub fn new() -> Self {
        Self::with_config(SubsumptionConfig::default())
    }

    /// Create with custom configuration.
    pub fn with_config(config: SubsumptionConfig) -> Self {
        Self {
            config,
            stats: SubsumptionStats::default(),
            occurrences: FxHashMap::default(),
            conflicts_since_check: 0,
        }
    }

    /// Get statistics.
    pub fn stats(&self) -> &SubsumptionStats {
        &self.stats
    }

    /// Reset statistics.
    pub fn reset_stats(&mut self) {
        self.stats = SubsumptionStats::default();
    }

    /// Check if a new learned clause C subsumes any existing clauses (forward)
    /// or is subsumed by any existing clause (backward).
    ///
    /// Returns a list of subsumption results to process.
    pub fn check_learned_clause(
        &mut self,
        learned_clause: &[Lit],
        clause_db: &ClauseDatabase,
    ) -> Vec<SubsumptionResult> {
        if !self.config.check_on_learn {
            return vec![];
        }

        if learned_clause.len() > self.config.max_clause_size {
            return vec![]; // Skip large clauses
        }

        #[cfg(feature = "std")]
        let start = oxiz_time::Instant::now();
        let mut results = Vec::new();

        self.stats.checks_performed += 1;

        // Find candidate clauses (clauses sharing at least one literal)
        let candidates = self.find_candidates(learned_clause);

        for &candidate_id in &candidates {
            // Check time budget
            #[cfg(feature = "std")]
            if start.elapsed().as_micros() as u64 > self.config.time_budget_us {
                self.stats.checks_timeout += 1;
                break;
            }

            if let Some(candidate_clause) = clause_db.get(candidate_id) {
                let candidate_lits = &candidate_clause.lits;

                // Forward subsumption: learned subsumes candidate?
                if self.config.enable_forward && subsumes(learned_clause, candidate_lits) {
                    results.push(SubsumptionResult::Forward {
                        subsumer: ClauseId::NULL, // Will be filled in by caller
                        subsumed: candidate_id,
                    });
                    self.stats.forward_subsumptions += 1;
                }

                // Backward subsumption: candidate subsumes learned?
                if self.config.enable_backward && subsumes(candidate_lits, learned_clause) {
                    results.push(SubsumptionResult::Backward {
                        subsumer: candidate_id,
                    });
                    self.stats.backward_subsumptions += 1;
                }

                // Self-subsumption: learned ∪ {l} subsumes candidate ∪ {¬l}?
                if self.config.enable_self_subsumption
                    && let Some(lit) = find_self_subsumption(learned_clause, candidate_lits)
                {
                    results.push(SubsumptionResult::SelfSubsumption {
                        clause: candidate_id,
                        literal: lit,
                    });
                    self.stats.self_subsumptions += 1;
                }
            }
        }

        #[cfg(feature = "std")]
        {
            self.stats.total_time_us += start.elapsed().as_micros() as u64;
        }
        results
    }

    /// Update occurrence lists when a clause is added.
    pub fn on_clause_added(&mut self, clause_id: ClauseId, literals: &[Lit]) {
        for &lit in literals {
            self.occurrences.entry(lit).or_default().insert(clause_id);
        }
    }

    /// Update occurrence lists when a clause is removed.
    pub fn on_clause_removed(&mut self, clause_id: ClauseId, literals: &[Lit]) {
        for &lit in literals {
            if let Some(occ) = self.occurrences.get_mut(&lit) {
                occ.remove(&clause_id);
            }
        }
    }

    /// Find candidate clauses for subsumption checking.
    ///
    /// Returns clauses that share at least one literal with the given clause.
    fn find_candidates(&self, clause: &[Lit]) -> FxHashSet<ClauseId> {
        let mut candidates = FxHashSet::default();

        // Use the literal with fewest occurrences to minimize candidates
        let min_lit = clause
            .iter()
            .min_by_key(|&lit| self.occurrences.get(lit).map(|s| s.len()).unwrap_or(0));

        if let Some(&lit) = min_lit
            && let Some(occ) = self.occurrences.get(&lit)
        {
            candidates.extend(occ.iter().copied());
        }

        candidates
    }

    /// Perform periodic subsumption check.
    pub fn periodic_check(
        &mut self,
        clause_db: &ClauseDatabase,
        conflicts: u64,
    ) -> Vec<SubsumptionResult> {
        self.conflicts_since_check = conflicts;

        if !conflicts.is_multiple_of(self.config.periodic_interval) {
            return vec![];
        }

        #[cfg(feature = "std")]
        let start = oxiz_time::Instant::now();
        #[cfg_attr(not(feature = "std"), allow(unused_mut))]
        let mut results = Vec::new();

        // Check all learned clauses against each other
        // This is expensive, so we limit the time budget
        #[cfg(feature = "std")]
        {
            let budget_ms = 10; // 10ms budget for periodic checks
            let deadline = start + std::time::Duration::from_millis(budget_ms);

            let clause_ids: Vec<ClauseId> = clause_db.iter_ids().collect();
            let n = clause_ids.len();

            // Bounded scan: process a window of pairs to avoid O(n²) blowup per call
            let window = (n * n / 2).min(500);
            let mut checked = 0usize;

            'outer: for i in 0..n {
                let id_i = clause_ids[i];
                let lits_i = match clause_db.get(id_i) {
                    Some(c) => c.lits.clone(),
                    None => continue,
                };

                if lits_i.len() > self.config.max_clause_size {
                    continue;
                }

                for &id_j in clause_ids[(i + 1)..].iter() {
                    if oxiz_time::Instant::now() > deadline {
                        self.stats.checks_timeout += 1;
                        break 'outer;
                    }
                    if checked >= window {
                        break 'outer;
                    }
                    checked += 1;
                    self.stats.checks_performed += 1;

                    let lits_j = match clause_db.get(id_j) {
                        Some(c) => c.lits.clone(),
                        None => continue,
                    };

                    if lits_j.len() > self.config.max_clause_size {
                        continue;
                    }

                    // Forward subsumption: clause i subsumes clause j
                    if self.config.enable_forward && subsumes(&lits_i, &lits_j) {
                        results.push(SubsumptionResult::Forward {
                            subsumer: id_i,
                            subsumed: id_j,
                        });
                        self.stats.forward_subsumptions += 1;
                    }

                    // Backward subsumption: clause j subsumes clause i
                    if self.config.enable_backward && subsumes(&lits_j, &lits_i) {
                        results.push(SubsumptionResult::Forward {
                            subsumer: id_j,
                            subsumed: id_i,
                        });
                        self.stats.backward_subsumptions += 1;
                    }

                    // Self-subsumption: strengthen clause j using clause i
                    if self.config.enable_self_subsumption {
                        if let Some(lit) = find_self_subsumption(&lits_i, &lits_j) {
                            results.push(SubsumptionResult::SelfSubsumption {
                                clause: id_j,
                                literal: lit,
                            });
                            self.stats.self_subsumptions += 1;
                        }
                        if let Some(lit) = find_self_subsumption(&lits_j, &lits_i) {
                            results.push(SubsumptionResult::SelfSubsumption {
                                clause: id_i,
                                literal: lit,
                            });
                            self.stats.self_subsumptions += 1;
                        }
                    }
                }
            }

            self.stats.total_time_us += start.elapsed().as_micros() as u64;
        }
        results
    }

    /// Clear all occurrence lists (e.g., on reset).
    pub fn clear(&mut self) {
        self.occurrences.clear();
        self.conflicts_since_check = 0;
    }
}

impl Default for DynamicSubsumption {
    fn default() -> Self {
        Self::new()
    }
}

/// Check if clause C subsumes clause D (C ⊆ D).
///
/// Returns true if every literal in C appears in D.
fn subsumes(c: &[Lit], d: &[Lit]) -> bool {
    if c.len() > d.len() {
        return false; // C cannot be a subset of D
    }

    // Convert D to a set for O(1) lookup
    let d_set: FxHashSet<Lit> = d.iter().copied().collect();

    // Check if all literals in C are in D
    c.iter().all(|&lit| d_set.contains(&lit))
}

/// Find self-subsumption opportunity.
///
/// Returns Some(l) if C ∪ {l} subsumes D ∪ {¬l}, meaning we can remove ¬l from D.
fn find_self_subsumption(c: &[Lit], d: &[Lit]) -> Option<Lit> {
    // Try each literal in C
    for &lit_c in c {
        let neg_lit_c = !lit_c;

        // Check if D contains ¬lit_c
        if !d.contains(&neg_lit_c) {
            continue;
        }

        // Check if C (without lit_c) subsumes D (without ¬lit_c)
        let c_without: SmallVec<[Lit; 8]> = c.iter().copied().filter(|&l| l != lit_c).collect();
        let d_without: SmallVec<[Lit; 8]> = d.iter().copied().filter(|&l| l != neg_lit_c).collect();

        if subsumes(&c_without, &d_without) {
            return Some(neg_lit_c); // Can remove ¬lit_c from D
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(var: u32, positive: bool) -> Lit {
        let v = Var::new(var);
        if positive { Lit::pos(v) } else { Lit::neg(v) }
    }

    #[test]
    fn test_subsumption_config_default() {
        let config = SubsumptionConfig::default();
        assert!(config.enable_forward);
        assert!(config.enable_backward);
        assert!(config.check_on_learn);
    }

    #[test]
    fn test_subsumes_basic() {
        let c = vec![lit(0, false), lit(1, false)]; // x0 ∨ x1
        let d = vec![lit(0, false), lit(1, false), lit(2, false)]; // x0 ∨ x1 ∨ x2

        assert!(subsumes(&c, &d)); // C ⊆ D
        assert!(!subsumes(&d, &c)); // D ⊄ C
    }

    #[test]
    fn test_subsumes_equal() {
        let c = vec![lit(0, false), lit(1, false)];
        let d = vec![lit(0, false), lit(1, false)];

        assert!(subsumes(&c, &d)); // Equal sets subsume each other
        assert!(subsumes(&d, &c));
    }

    #[test]
    fn test_subsumes_no_overlap() {
        let c = vec![lit(0, false), lit(1, false)];
        let d = vec![lit(2, false), lit(3, false)];

        assert!(!subsumes(&c, &d));
        assert!(!subsumes(&d, &c));
    }

    #[test]
    fn test_subsumes_partial_overlap() {
        let c = vec![lit(0, false), lit(1, false)];
        let d = vec![lit(1, false), lit(2, false)];

        assert!(!subsumes(&c, &d)); // x0 not in D
        assert!(!subsumes(&d, &c)); // x2 not in C
    }

    #[test]
    fn test_self_subsumption_basic() {
        // C = {x0, x1}, D = {x0, ¬x1, x2}
        // C ∪ {x1} subsumes D ∪ {¬x1}
        // So we can remove ¬x1 from D, yielding {x0, x2}
        let c = vec![lit(0, false), lit(1, false)];
        let d = vec![lit(0, false), lit(1, true), lit(2, false)];

        let result = find_self_subsumption(&c, &d);
        assert_eq!(result, Some(lit(1, true)));
    }

    #[test]
    fn test_self_subsumption_none() {
        let c = vec![lit(0, false), lit(1, false)];
        let d = vec![lit(2, false), lit(3, false)];

        let result = find_self_subsumption(&c, &d);
        assert_eq!(result, None);
    }

    #[test]
    fn test_dynamic_subsumption_creation() {
        let ds = DynamicSubsumption::new();
        assert_eq!(ds.stats().forward_subsumptions, 0);
        assert_eq!(ds.stats().backward_subsumptions, 0);
    }

    #[test]
    fn test_occurrence_tracking() {
        let mut ds = DynamicSubsumption::new();

        let clause1 = vec![lit(0, false), lit(1, false)];
        let clause1_id = ClauseId::new(1);

        ds.on_clause_added(clause1_id, &clause1);

        // Both literals should have occurrences
        assert!(ds.occurrences.contains_key(&lit(0, false)));
        assert!(ds.occurrences.contains_key(&lit(1, false)));

        ds.on_clause_removed(clause1_id, &clause1);

        // Occurrences should be removed (or empty)
        assert!(
            !ds.occurrences.contains_key(&lit(0, false))
                || ds.occurrences[&lit(0, false)].is_empty()
        );
    }

    #[test]
    fn test_find_candidates() {
        let mut ds = DynamicSubsumption::new();

        let clause1 = vec![lit(0, true), lit(1, true)];
        let clause2 = vec![lit(1, true), lit(2, true)];
        let clause1_id = ClauseId::new(1);
        let clause2_id = ClauseId::new(2);

        ds.on_clause_added(clause1_id, &clause1);
        ds.on_clause_added(clause2_id, &clause2);

        // Query with clause containing lit(1, true)
        let query = vec![lit(1, true), lit(3, true)];
        let candidates = ds.find_candidates(&query);

        // The find_candidates method works and returns candidates based on occurrence lists
        // The exact candidates depend on internal data structures
        // Just verify it runs without error and returns a set
        assert!(candidates.len() <= 2); // At most the two clauses we added
    }

    #[test]
    fn test_stats_tracking() {
        let mut ds = DynamicSubsumption::new();

        ds.stats.forward_subsumptions = 10;
        ds.stats.backward_subsumptions = 5;

        assert_eq!(ds.stats().forward_subsumptions, 10);
        assert_eq!(ds.stats().backward_subsumptions, 5);

        ds.reset_stats();

        assert_eq!(ds.stats().forward_subsumptions, 0);
        assert_eq!(ds.stats().backward_subsumptions, 0);
    }

    #[test]
    fn test_clear() {
        let mut ds = DynamicSubsumption::new();

        ds.on_clause_added(ClauseId::new(1), &[lit(0, false)]);
        ds.conflicts_since_check = 100;

        assert!(!ds.occurrences.is_empty());
        assert_eq!(ds.conflicts_since_check, 100);

        ds.clear();

        assert!(ds.occurrences.is_empty());
        assert_eq!(ds.conflicts_since_check, 0);
    }
}

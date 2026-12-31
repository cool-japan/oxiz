//! Datatype Theory Solver for Algebraic Data Types.

#[allow(unused_imports)]
use crate::prelude::*;
use crate::theory::{EqualityNotification, Theory, TheoryCombination, TheoryId, TheoryResult};
use oxiz_core::ast::TermId;
use oxiz_core::error::Result;
use smallvec::SmallVec;

/// Union-find find with iterative path halving.
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Union-find union of the classes containing `a` and `b`.
fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[ra] = rb;
    }
}

/// A field in a constructor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Field {
    /// Field name
    pub name: String,
    /// Field sort (as string for now)
    pub sort: String,
}

/// A selector function for extracting a field from a constructor
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selector {
    /// Selector name
    pub name: String,
    /// Index of the field in the constructor
    pub field_index: usize,
    /// The constructor this selector applies to
    pub constructor: String,
}

/// A constructor for a datatype
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constructor {
    /// Constructor name
    pub name: String,
    /// Constructor fields
    pub fields: Vec<Field>,
    /// Constructor tag (unique within the datatype)
    pub tag: u32,
}

impl Constructor {
    /// Create a new constructor
    #[must_use]
    pub fn new(name: impl Into<String>, tag: u32) -> Self {
        Self {
            name: name.into(),
            fields: Vec::new(),
            tag,
        }
    }

    /// Add a field to the constructor
    pub fn with_field(mut self, name: impl Into<String>, sort: impl Into<String>) -> Self {
        self.fields.push(Field {
            name: name.into(),
            sort: sort.into(),
        });
        self
    }

    /// Check if this is a nullary constructor (no fields)
    #[must_use]
    pub fn is_nullary(&self) -> bool {
        self.fields.is_empty()
    }

    /// Get the number of fields
    #[must_use]
    pub fn arity(&self) -> usize {
        self.fields.len()
    }
}

/// A datatype sort declaration
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatatypeSort {
    /// Sort name
    pub name: String,
    /// Number of type parameters
    pub arity: u32,
}

/// A datatype declaration
#[derive(Debug, Clone)]
pub struct DatatypeDecl {
    /// The datatype sort
    pub sort: DatatypeSort,
    /// Constructors
    pub constructors: Vec<Constructor>,
    /// Is this datatype recursive?
    pub is_recursive: bool,
}

impl DatatypeDecl {
    /// Create a new datatype declaration
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            sort: DatatypeSort {
                name: name.into(),
                arity: 0,
            },
            constructors: Vec::new(),
            is_recursive: false,
        }
    }

    /// Create a parametric datatype
    #[must_use]
    pub fn parametric(name: impl Into<String>, arity: u32) -> Self {
        Self {
            sort: DatatypeSort {
                name: name.into(),
                arity,
            },
            constructors: Vec::new(),
            is_recursive: false,
        }
    }

    /// Add a constructor
    pub fn with_constructor(mut self, constructor: Constructor) -> Self {
        self.constructors.push(constructor);
        self
    }

    /// Mark as recursive
    pub fn recursive(mut self) -> Self {
        self.is_recursive = true;
        self
    }

    /// Get a constructor by name
    #[must_use]
    pub fn get_constructor(&self, name: &str) -> Option<&Constructor> {
        self.constructors.iter().find(|c| c.name == name)
    }

    /// Get a constructor by tag
    #[must_use]
    pub fn get_constructor_by_tag(&self, tag: u32) -> Option<&Constructor> {
        self.constructors.iter().find(|c| c.tag == tag)
    }

    /// Create selectors for all constructors
    #[must_use]
    pub fn selectors(&self) -> Vec<Selector> {
        let mut selectors = Vec::new();
        for cons in &self.constructors {
            for (idx, field) in cons.fields.iter().enumerate() {
                selectors.push(Selector {
                    name: field.name.clone(),
                    field_index: idx,
                    constructor: cons.name.clone(),
                });
            }
        }
        selectors
    }

    /// Create recognizer function names for all constructors
    #[must_use]
    pub fn recognizers(&self) -> Vec<String> {
        self.constructors
            .iter()
            .map(|c| format!("is-{}", c.name))
            .collect()
    }
}

/// A datatype value (term tagged with constructor info)
#[derive(Debug, Clone)]
struct DatatypeValue {
    /// The term
    #[allow(dead_code)]
    term: TermId,
    /// The datatype
    datatype: String,
    /// Known constructor (if determined)
    constructor: Option<u32>,
    /// Field values (if known)
    fields: SmallVec<[Option<TermId>; 4]>,
}

/// Equality or disequality constraint
#[derive(Debug, Clone)]
struct DtConstraint {
    /// Left-hand side term
    lhs: TermId,
    /// Right-hand side term
    rhs: TermId,
    /// True for equality, false for disequality
    is_eq: bool,
    /// Reason term
    reason: TermId,
}

/// An undo record on the datatype solver's mutation trail.
///
/// Every mutation to a map that outlives a single assertion (constructor tags,
/// constructor/selector/recognizer applications, and negated-recognizer
/// exclusions) is trailed so that `pop()` can restore the exact pre-scope state.
/// Each entry stores the *previous* value of a key (`None` = key was absent).
#[derive(Debug, Clone)]
enum DtTrailEntry {
    /// Previous `term_info` value for a term.
    TermInfo(TermId, Option<DatatypeValue>),
    /// Previous `constructor_apps` value for a term.
    ConstructorApp(TermId, Option<(String, Vec<TermId>)>),
    /// Previous `selector_apps` value for a term.
    SelectorApp(TermId, Option<(String, TermId)>),
    /// Previous `recognizer_apps` value for a term.
    RecognizerApp(TermId, Option<(String, TermId)>),
    /// Previous excluded-constructor list for a term.
    Excluded(TermId, Option<Vec<(u32, TermId)>>),
}

/// Datatype Theory Solver
#[derive(Debug)]
pub struct DatatypeSolver {
    /// Registered datatypes
    datatypes: FxHashMap<String, DatatypeDecl>,
    /// Term to datatype value mapping
    term_info: FxHashMap<TermId, DatatypeValue>,
    /// Pending constraints
    constraints: Vec<DtConstraint>,
    /// Constructor applications: term -> (constructor_name, arguments)
    constructor_apps: FxHashMap<TermId, (String, Vec<TermId>)>,
    /// Selector applications: term -> (selector_name, argument)
    selector_apps: FxHashMap<TermId, (String, TermId)>,
    /// Recognizer applications: term -> (recognizer_name, argument)
    recognizer_apps: FxHashMap<TermId, (String, TermId)>,
    /// Negated recognizers: term -> list of (excluded_constructor_tag, reason).
    /// Asserting `not(is-C(t))` records that `t` cannot be constructed by `C`.
    excluded_constructors: FxHashMap<TermId, Vec<(u32, TermId)>>,
    /// Context stack for push/pop
    context_stack: Vec<ContextState>,
    /// Mutation trail for precise backtracking of non-constraint state.
    trail: Vec<DtTrailEntry>,
    /// Shared equalities derived by the datatype theory for Nelson-Oppen combination.
    /// These include constructor injectivity equalities and recognizer propagations.
    shared_equalities: Vec<EqualityNotification>,
}

/// State for push/pop
#[derive(Debug, Clone)]
struct ContextState {
    num_constraints: usize,
    /// Trail length at the time of push; `pop()` unwinds back to here.
    trail_len: usize,
}

impl Default for DatatypeSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl DatatypeSolver {
    /// Create a new Datatype solver
    #[must_use]
    pub fn new() -> Self {
        Self {
            datatypes: FxHashMap::default(),
            term_info: FxHashMap::default(),
            constraints: Vec::new(),
            constructor_apps: FxHashMap::default(),
            selector_apps: FxHashMap::default(),
            recognizer_apps: FxHashMap::default(),
            excluded_constructors: FxHashMap::default(),
            context_stack: Vec::new(),
            trail: Vec::new(),
            shared_equalities: Vec::new(),
        }
    }

    /// Record the previous `term_info` value for `term` on the trail, when a
    /// context scope is active. Must be called *before* mutating the entry.
    fn trail_term_info(&mut self, term: TermId) {
        if self.context_stack.is_empty() {
            return;
        }
        let prev = self.term_info.get(&term).cloned();
        self.trail.push(DtTrailEntry::TermInfo(term, prev));
    }

    /// Record the previous `constructor_apps` value for `term` on the trail.
    fn trail_constructor_app(&mut self, term: TermId) {
        if self.context_stack.is_empty() {
            return;
        }
        let prev = self.constructor_apps.get(&term).cloned();
        self.trail.push(DtTrailEntry::ConstructorApp(term, prev));
    }

    /// Record the previous `selector_apps` value for `term` on the trail.
    fn trail_selector_app(&mut self, term: TermId) {
        if self.context_stack.is_empty() {
            return;
        }
        let prev = self.selector_apps.get(&term).cloned();
        self.trail.push(DtTrailEntry::SelectorApp(term, prev));
    }

    /// Record the previous `recognizer_apps` value for `term` on the trail.
    fn trail_recognizer_app(&mut self, term: TermId) {
        if self.context_stack.is_empty() {
            return;
        }
        let prev = self.recognizer_apps.get(&term).cloned();
        self.trail.push(DtTrailEntry::RecognizerApp(term, prev));
    }

    /// Record the previous excluded-constructor list for `term` on the trail.
    fn trail_excluded(&mut self, term: TermId) {
        if self.context_stack.is_empty() {
            return;
        }
        let prev = self.excluded_constructors.get(&term).cloned();
        self.trail.push(DtTrailEntry::Excluded(term, prev));
    }

    /// Register a datatype
    pub fn register_datatype(&mut self, decl: DatatypeDecl) {
        self.datatypes.insert(decl.sort.name.clone(), decl);
    }

    /// Get a registered datatype
    #[must_use]
    pub fn get_datatype(&self, name: &str) -> Option<&DatatypeDecl> {
        self.datatypes.get(name)
    }

    /// Register a term as a datatype value
    pub fn register_term(&mut self, term: TermId, datatype: &str) {
        if self.term_info.contains_key(&term) {
            return;
        }
        self.trail_term_info(term);
        self.term_info.insert(
            term,
            DatatypeValue {
                term,
                datatype: datatype.to_string(),
                constructor: None,
                fields: SmallVec::new(),
            },
        );
    }

    /// Register a constructor application
    pub fn register_constructor(&mut self, result: TermId, constructor: &str, args: Vec<TermId>) {
        // Extract info from datatype without holding borrow
        let dt_info = self.find_datatype_for_constructor(constructor).map(|dt| {
            let sort_name = dt.sort.name.clone();
            let cons_tag = dt.get_constructor(constructor).map(|c| c.tag);
            (sort_name, cons_tag)
        });

        if let Some((sort_name, cons_tag)) = dt_info {
            self.register_term(result, &sort_name);
            if let Some(tag) = cons_tag {
                self.trail_term_info(result);
                if let Some(info) = self.term_info.get_mut(&result) {
                    info.constructor = Some(tag);
                    info.fields = args.iter().map(|&t| Some(t)).collect();
                }
            }
        }
        self.trail_constructor_app(result);
        self.constructor_apps
            .insert(result, (constructor.to_string(), args));
    }

    /// Register a selector application
    pub fn register_selector(&mut self, result: TermId, selector: &str, arg: TermId) {
        self.trail_selector_app(result);
        self.selector_apps
            .insert(result, (selector.to_string(), arg));
    }

    /// Register a recognizer application
    pub fn register_recognizer(&mut self, result: TermId, recognizer: &str, arg: TermId) {
        self.trail_recognizer_app(result);
        self.recognizer_apps
            .insert(result, (recognizer.to_string(), arg));
    }

    /// Find the datatype that defines a constructor
    fn find_datatype_for_constructor(&self, constructor: &str) -> Option<&DatatypeDecl> {
        self.datatypes
            .values()
            .find(|dt| dt.get_constructor(constructor).is_some())
    }

    /// Assert equality: a = b
    pub fn assert_eq(&mut self, a: TermId, b: TermId, reason: TermId) {
        self.constraints.push(DtConstraint {
            lhs: a,
            rhs: b,
            is_eq: true,
            reason,
        });
    }

    /// Assert disequality: a != b
    pub fn assert_neq(&mut self, a: TermId, b: TermId, reason: TermId) {
        self.constraints.push(DtConstraint {
            lhs: a,
            rhs: b,
            is_eq: false,
            reason,
        });
    }

    /// Look up the tag of a constructor by name across all registered datatypes.
    fn constructor_tag_of_name(&self, constructor: &str) -> Option<u32> {
        self.find_datatype_for_constructor(constructor)
            .and_then(|dt| dt.get_constructor(constructor))
            .map(|c| c.tag)
    }

    /// Assert that a term has a specific constructor
    pub fn assert_constructor(&mut self, term: TermId, constructor: &str) {
        // Extract constructor tag without holding borrow
        let cons_tag = self.constructor_tag_of_name(constructor);

        if let Some(tag) = cons_tag {
            self.trail_term_info(term);
            if let Some(info) = self.term_info.get_mut(&term) {
                info.constructor = Some(tag);
            }
        }
    }

    /// Get the constructor tag for a term (if it's a constructor application)
    pub fn get_constructor_tag(&self, term: TermId) -> Option<u32> {
        // First check term_info
        if let Some(info) = self.term_info.get(&term)
            && info.constructor.is_some()
        {
            return info.constructor;
        }
        // If not found, check constructor_apps and lookup the tag
        if let Some((cons_name, _)) = self.constructor_apps.get(&term)
            && let Some(dt) = self.find_datatype_for_constructor(cons_name)
            && let Some(cons) = dt.get_constructor(cons_name)
        {
            return Some(cons.tag);
        }
        None
    }

    /// Check for constructor mutual exclusivity conflicts
    /// If a variable is equal to two different constructors, that's a conflict.
    fn check_constructor_mutual_exclusivity(&self) -> Option<Vec<TermId>> {
        // For each term, track what constructors it's constrained to equal
        // Key: term, Value: list of (constructor_tag, reason_term)
        let mut term_to_constructors: FxHashMap<TermId, Vec<(u32, TermId)>> = FxHashMap::default();

        for constraint in &self.constraints {
            if !constraint.is_eq {
                continue;
            }

            let lhs_tag = self.get_constructor_tag(constraint.lhs);
            let rhs_tag = self.get_constructor_tag(constraint.rhs);

            match (lhs_tag, rhs_tag) {
                // Both sides are constructors with known tags
                (Some(l_tag), Some(r_tag)) if l_tag != r_tag => {
                    // Direct conflict: two different constructors cannot be equal
                    return Some(vec![constraint.reason]);
                }
                // RHS is a constructor, LHS is a variable or unknown
                (None, Some(r_tag)) => {
                    term_to_constructors
                        .entry(constraint.lhs)
                        .or_default()
                        .push((r_tag, constraint.reason));
                }
                // LHS is a constructor, RHS is a variable or unknown
                (Some(l_tag), None) => {
                    term_to_constructors
                        .entry(constraint.rhs)
                        .or_default()
                        .push((l_tag, constraint.reason));
                }
                _ => {}
            }
        }

        // Check if any variable is constrained to equal different constructors
        for constructors in term_to_constructors.values() {
            if constructors.len() > 1 {
                let first_tag = constructors[0].0;
                for (tag, reason) in constructors.iter().skip(1) {
                    if *tag != first_tag {
                        // Same variable constrained to two different constructors - conflict
                        return Some(vec![constructors[0].1, *reason]);
                    }
                }
            }
        }

        None
    }

    /// Check for conflicts
    fn check_constraints(&self) -> Option<Vec<TermId>> {
        // Check constructor mutual exclusivity first (this handles the case
        // where a variable is equated to two different constructors)
        if let Some(conflict) = self.check_constructor_mutual_exclusivity() {
            return Some(conflict);
        }

        // Check equality-class constructor conflicts: two constructor
        // applications with different tags of the same datatype that end up in
        // the same equivalence class (via transitive equalities) cannot be
        // equal. This closes the `x = y ∧ y = C(..) ∧ x = D(..)` gap that the
        // syntactic mutual-exclusivity check above misses.
        if let Some(conflict) = self.check_equality_class_constructor_conflict() {
            return Some(conflict);
        }

        // Check negated-recognizer exclusions: `not(is-C(t))` forbids `t` from
        // being constructed by `C`.
        if let Some(conflict) = self.check_excluded_constructors() {
            return Some(conflict);
        }

        // Check acyclicity (the "occurs check" of inductive datatypes): no term
        // may be a proper subterm of itself, e.g. `x = cons(h, x)` has no finite
        // model.
        if let Some(conflict) = self.check_acyclicity() {
            return Some(conflict);
        }

        // Check distinctness: different constructors => different values
        for constraint in &self.constraints {
            if constraint.is_eq {
                // Check if lhs and rhs have different constructors
                let lhs_info = self.term_info.get(&constraint.lhs);
                let rhs_info = self.term_info.get(&constraint.rhs);

                if let (Some(lhs), Some(rhs)) = (lhs_info, rhs_info)
                    && lhs.datatype == rhs.datatype
                    && let (Some(lhs_cons), Some(rhs_cons)) = (lhs.constructor, rhs.constructor)
                    && lhs_cons != rhs_cons
                {
                    // Different constructors cannot be equal
                    return Some(vec![constraint.reason]);
                }
            } else {
                // Disequality constraint
                // Check if lhs and rhs are the same constructor application with same args
                if let (Some((lhs_cons, lhs_args)), Some((rhs_cons, rhs_args))) = (
                    self.constructor_apps.get(&constraint.lhs),
                    self.constructor_apps.get(&constraint.rhs),
                ) && lhs_cons == rhs_cons
                    && lhs_args == rhs_args
                {
                    // Same constructor with same arguments must be equal
                    return Some(vec![constraint.reason]);
                }
            }
        }

        // Check for injectivity conflicts
        // If cons(a1, ..., an) = cons(b1, ..., bn) then ai = bi for all i
        for constraint in &self.constraints {
            if constraint.is_eq
                && let (Some((lhs_cons, lhs_args)), Some((rhs_cons, rhs_args))) = (
                    self.constructor_apps.get(&constraint.lhs),
                    self.constructor_apps.get(&constraint.rhs),
                )
                && lhs_cons == rhs_cons
            {
                // Same constructor, check if any arguments are known to be different
                for (la, ra) in lhs_args.iter().zip(rhs_args.iter()) {
                    // Check if we have a disequality constraint between these
                    for neq in &self.constraints {
                        if !neq.is_eq
                            && ((neq.lhs == *la && neq.rhs == *ra)
                                || (neq.lhs == *ra && neq.rhs == *la))
                        {
                            // Arguments differ, but constructors are equal - conflict
                            return Some(vec![constraint.reason, neq.reason]);
                        }
                    }
                }
            }
        }

        None
    }

    /// Collect the reasons of every asserted equality constraint (deduplicated).
    ///
    /// Used as a conservative — but always sound — conflict explanation for the
    /// class-based and acyclicity checks: the detected inconsistency depends on
    /// the merges induced by these equalities, and a superset of a genuine
    /// conflict core is still a valid conflict clause.
    fn all_equality_reasons(&self) -> Vec<TermId> {
        let mut seen: FxHashSet<TermId> = FxHashSet::default();
        let mut out = Vec::new();
        for c in &self.constraints {
            if c.is_eq && seen.insert(c.reason) {
                out.push(c.reason);
            }
        }
        out
    }

    /// Build equivalence classes over all terms appearing in equality
    /// constraints and constructor applications, merging along `is_eq`
    /// constraints. Returns the term→index map and the union-find parent array.
    fn build_equality_classes(&self) -> (FxHashMap<TermId, usize>, Vec<usize>) {
        let mut idx: FxHashMap<TermId, usize> = FxHashMap::default();
        let mut parent: Vec<usize> = Vec::new();

        {
            let mut intern = |t: TermId| {
                if let Some(&i) = idx.get(&t) {
                    i
                } else {
                    let i = parent.len();
                    idx.insert(t, i);
                    parent.push(i);
                    i
                }
            };
            for c in &self.constraints {
                if c.is_eq {
                    let _ = intern(c.lhs);
                    let _ = intern(c.rhs);
                }
            }
            for (t, (_, args)) in &self.constructor_apps {
                let _ = intern(*t);
                for a in args {
                    let _ = intern(*a);
                }
            }
        }

        for c in &self.constraints {
            if c.is_eq
                && let (Some(&a), Some(&b)) = (idx.get(&c.lhs), idx.get(&c.rhs))
            {
                uf_union(&mut parent, a, b);
            }
        }

        (idx, parent)
    }

    /// Detect two constructor applications with different tags (same datatype)
    /// that share an equivalence class.
    fn check_equality_class_constructor_conflict(&self) -> Option<Vec<TermId>> {
        let (idx, mut parent) = self.build_equality_classes();

        // Per class: the first (tag, datatype) witnessed by a member term.
        let mut class_tag: FxHashMap<usize, (u32, String)> = FxHashMap::default();

        for (&term, &i) in &idx {
            let tag = match self.get_constructor_tag(term) {
                Some(t) => t,
                None => continue,
            };
            let datatype = match self.term_info.get(&term) {
                Some(v) => v.datatype.clone(),
                None => continue,
            };
            let rep = uf_find(&mut parent, i);
            match class_tag.get(&rep) {
                Some((prev_tag, prev_dt)) => {
                    if *prev_dt == datatype && *prev_tag != tag {
                        return Some(self.all_equality_reasons());
                    }
                }
                None => {
                    class_tag.insert(rep, (tag, datatype));
                }
            }
        }

        None
    }

    /// Check negated-recognizer exclusions for conflicts.
    fn check_excluded_constructors(&self) -> Option<Vec<TermId>> {
        for (&arg, excl) in &self.excluded_constructors {
            // The term is known to be a constructor whose tag is excluded.
            if let Some(tag) = self.get_constructor_tag(arg) {
                for (etag, ereason) in excl {
                    if *etag == tag {
                        return Some(vec![*ereason]);
                    }
                }
            }

            // Every constructor of the datatype has been excluded: unsatisfiable.
            if let Some(dt) = self
                .term_info
                .get(&arg)
                .and_then(|v| self.datatypes.get(&v.datatype))
            {
                let excluded_tags: FxHashSet<u32> = excl.iter().map(|(t, _)| *t).collect();
                if !dt.constructors.is_empty()
                    && dt
                        .constructors
                        .iter()
                        .all(|c| excluded_tags.contains(&c.tag))
                {
                    return Some(excl.iter().map(|(_, r)| *r).collect());
                }
            }
        }
        None
    }

    /// Acyclicity (occurs) check: no datatype term may contain itself as a
    /// proper subterm. Builds equivalence classes over equalities, then treats
    /// each constructor application as a directed edge from its class to each
    /// argument's class. A cycle in this class graph witnesses an infinite term
    /// (e.g. `x = cons(h, x)`), which has no finite model.
    fn check_acyclicity(&self) -> Option<Vec<TermId>> {
        let (idx, mut parent) = self.build_equality_classes();
        let n = parent.len();
        if n == 0 {
            return None;
        }

        // Resolve every representative first so the edge set is stable.
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (t, (_, args)) in &self.constructor_apps {
            let ti = match idx.get(t) {
                Some(&i) => i,
                None => continue,
            };
            let rep_t = uf_find(&mut parent, ti);
            for a in args {
                if let Some(&ai) = idx.get(a) {
                    let rep_a = uf_find(&mut parent, ai);
                    adjacency[rep_t].push(rep_a);
                }
            }
        }

        // Iterative three-colour DFS cycle detection (0 = white, 1 = grey,
        // 2 = black). A grey target on an out-edge is a back edge → cycle.
        let mut color = vec![0u8; n];
        let mut found_cycle = false;
        'roots: for start in 0..n {
            if color[start] != 0 {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
            color[start] = 1;
            while let Some(&(node, ci)) = stack.last() {
                if ci < adjacency[node].len() {
                    let next = adjacency[node][ci];
                    if let Some(top) = stack.last_mut() {
                        top.1 = ci + 1;
                    }
                    match color[next] {
                        1 => {
                            found_cycle = true;
                            break 'roots;
                        }
                        0 => {
                            color[next] = 1;
                            stack.push((next, 0));
                        }
                        _ => {}
                    }
                } else {
                    color[node] = 2;
                    stack.pop();
                }
            }
        }

        if !found_cycle {
            return None;
        }

        // Build the conflict explanation from the equalities that induced the
        // merges. If the cycle is purely structural (a self-referential
        // constructor application with no equalities), fall back to the offending
        // application terms so the conflict is still non-empty.
        let reasons = self.all_equality_reasons();
        if reasons.is_empty() {
            let apps: Vec<TermId> = self.constructor_apps.keys().copied().collect();
            if apps.is_empty() {
                // Should be unreachable given a cycle exists, but stay honest.
                return None;
            }
            return Some(apps);
        }
        Some(reasons)
    }

    /// Generate theory propagations
    fn propagate(&self) -> Vec<(TermId, Vec<TermId>)> {
        let mut propagations = Vec::new();

        // Selector axioms: if we know a term is a specific constructor,
        // we can propagate field values
        for (term, (cons_name, args)) in &self.constructor_apps {
            // For each selector that applies to this constructor,
            // the selector applied to this term equals the corresponding argument
            for (sel_result, (sel_name, sel_arg)) in &self.selector_apps {
                if sel_arg == term {
                    // Find which field this selector extracts
                    if let Some(dt) = self.find_datatype_for_constructor(cons_name)
                        && let Some(cons) = dt.get_constructor(cons_name)
                    {
                        for (idx, field) in cons.fields.iter().enumerate() {
                            if &field.name == sel_name
                                && let Some(&arg) = args.get(idx)
                            {
                                // Propagate: sel_result = args[idx]
                                propagations.push((*sel_result, vec![*term, arg]));
                            }
                        }
                    }
                }
            }
        }

        // Recognizer axioms
        for (term, (cons_name, _)) in &self.constructor_apps {
            for (rec_result, (rec_name, rec_arg)) in &self.recognizer_apps {
                if rec_arg == term {
                    let expected_cons = rec_name.strip_prefix("is-").unwrap_or(rec_name);
                    if expected_cons == cons_name {
                        // Recognizer should be true
                        propagations.push((*rec_result, vec![*term]));
                    }
                }
            }
        }

        propagations
    }
}

impl Theory for DatatypeSolver {
    fn id(&self) -> TheoryId {
        TheoryId::Datatype
    }

    fn name(&self) -> &str {
        "Datatype"
    }

    fn can_handle(&self, _term: TermId) -> bool {
        true
    }

    fn assert_true(&mut self, term: TermId) -> Result<TheoryResult> {
        // Handle recognizer assertions
        if let Some((rec_name, arg)) = self.recognizer_apps.get(&term).cloned() {
            let cons_name = rec_name.strip_prefix("is-").unwrap_or(&rec_name);
            self.assert_constructor(arg, cons_name);
        }
        Ok(TheoryResult::Sat)
    }

    fn assert_false(&mut self, term: TermId) -> Result<TheoryResult> {
        // Handle negated recognizer assertions: `not(is-C(arg))` means `arg` is
        // NOT constructed by `C`. Record the exclusion so later checks can detect
        // conflicts (rather than silently dropping the constraint).
        if let Some((rec_name, arg)) = self.recognizer_apps.get(&term).cloned() {
            let cons_name = rec_name.strip_prefix("is-").unwrap_or(&rec_name);
            if let Some(tag) = self.constructor_tag_of_name(cons_name) {
                self.trail_excluded(arg);
                self.excluded_constructors
                    .entry(arg)
                    .or_default()
                    .push((tag, term));
            }
        }
        Ok(TheoryResult::Sat)
    }

    fn check(&mut self) -> Result<TheoryResult> {
        if let Some(conflict) = self.check_constraints() {
            return Ok(TheoryResult::Unsat(conflict));
        }

        let propagations = self.propagate();
        if !propagations.is_empty() {
            return Ok(TheoryResult::Propagate(propagations));
        }

        Ok(TheoryResult::Sat)
    }

    fn push(&mut self) {
        self.context_stack.push(ContextState {
            num_constraints: self.constraints.len(),
            trail_len: self.trail.len(),
        });
    }

    fn pop(&mut self) {
        if let Some(state) = self.context_stack.pop() {
            self.constraints.truncate(state.num_constraints);

            // Unwind the mutation trail in reverse, restoring each key's
            // pre-scope value so constructor tags and application/exclusion maps
            // do not leak across backtracking.
            while self.trail.len() > state.trail_len {
                let Some(entry) = self.trail.pop() else {
                    break;
                };
                match entry {
                    DtTrailEntry::TermInfo(term, prev) => match prev {
                        Some(v) => {
                            self.term_info.insert(term, v);
                        }
                        None => {
                            self.term_info.remove(&term);
                        }
                    },
                    DtTrailEntry::ConstructorApp(term, prev) => match prev {
                        Some(v) => {
                            self.constructor_apps.insert(term, v);
                        }
                        None => {
                            self.constructor_apps.remove(&term);
                        }
                    },
                    DtTrailEntry::SelectorApp(term, prev) => match prev {
                        Some(v) => {
                            self.selector_apps.insert(term, v);
                        }
                        None => {
                            self.selector_apps.remove(&term);
                        }
                    },
                    DtTrailEntry::RecognizerApp(term, prev) => match prev {
                        Some(v) => {
                            self.recognizer_apps.insert(term, v);
                        }
                        None => {
                            self.recognizer_apps.remove(&term);
                        }
                    },
                    DtTrailEntry::Excluded(term, prev) => match prev {
                        Some(v) => {
                            self.excluded_constructors.insert(term, v);
                        }
                        None => {
                            self.excluded_constructors.remove(&term);
                        }
                    },
                }
            }
        }
    }

    fn reset(&mut self) {
        self.datatypes.clear();
        self.term_info.clear();
        self.constraints.clear();
        self.constructor_apps.clear();
        self.selector_apps.clear();
        self.recognizer_apps.clear();
        self.excluded_constructors.clear();
        self.context_stack.clear();
        self.trail.clear();
        self.shared_equalities.clear();
    }

    fn get_model(&self) -> Vec<(TermId, TermId)> {
        // Build a model from the datatype solver's state.
        //
        // 1. For constructor applications: map each result term to itself
        //    (it is its own value -- a fully applied constructor).
        //
        // 2. For equality constraints (x = C(...)), map the variable to
        //    the constructor application term.
        //
        // 3. For selector applications: if the argument is a known constructor
        //    application and we can resolve the field, map the selector result
        //    to the field argument term.
        //
        // 4. For terms with known constructor tags but no explicit constructor
        //    application, try to find a matching constructor application to
        //    use as the value.

        let mut assignments: Vec<(TermId, TermId)> = Vec::new();
        let mut seen: crate::prelude::FxHashSet<TermId> = crate::prelude::FxHashSet::default();

        // (1) Constructor applications: each is its own value
        for &term in self.constructor_apps.keys() {
            if seen.insert(term) {
                assignments.push((term, term));
            }
        }

        // (2) Equality constraints: map variables to constructor terms
        for constraint in &self.constraints {
            if !constraint.is_eq {
                continue;
            }

            let lhs_is_cons = self.constructor_apps.contains_key(&constraint.lhs);
            let rhs_is_cons = self.constructor_apps.contains_key(&constraint.rhs);

            match (lhs_is_cons, rhs_is_cons) {
                (false, true) => {
                    // Variable = Constructor: map variable to constructor term
                    if seen.insert(constraint.lhs) {
                        assignments.push((constraint.lhs, constraint.rhs));
                    }
                }
                (true, false) => {
                    // Constructor = Variable: map variable to constructor term
                    if seen.insert(constraint.rhs) {
                        assignments.push((constraint.rhs, constraint.lhs));
                    }
                }
                (true, true) => {
                    // Both are constructors: they should be equal (same constructor)
                    // Map each to the other as confirmation
                    if seen.insert(constraint.lhs) {
                        assignments.push((constraint.lhs, constraint.rhs));
                    }
                }
                (false, false) => {
                    // Both are variables: map rhs to lhs as representative
                    if seen.insert(constraint.rhs) {
                        assignments.push((constraint.rhs, constraint.lhs));
                    }
                }
            }
        }

        // (3) Selector applications: resolve field values
        for (&sel_term, (sel_name, arg)) in &self.selector_apps {
            if seen.contains(&sel_term) {
                continue;
            }
            // If the argument is a constructor application, resolve the field
            if let Some((cons_name, args)) = self.constructor_apps.get(arg)
                && let Some(dt) = self.find_datatype_for_constructor(cons_name)
                && let Some(cons) = dt.get_constructor(cons_name)
            {
                for (idx, field) in cons.fields.iter().enumerate() {
                    if &field.name == sel_name {
                        if let Some(&field_term) = args.get(idx)
                            && seen.insert(sel_term)
                        {
                            assignments.push((sel_term, field_term));
                        }
                        break;
                    }
                }
            }
        }

        // (4) Terms with known constructor tags: find a matching constructor app
        for (&term, info) in &self.term_info {
            if seen.contains(&term) {
                continue;
            }
            if let Some(tag) = info.constructor {
                // Find a constructor application with the same tag and matching datatype
                for (&cons_term, (cons_name, _)) in &self.constructor_apps {
                    let dt_match = self
                        .find_datatype_for_constructor(cons_name)
                        .and_then(|dt| {
                            let cons = dt.get_constructor(cons_name)?;
                            if cons.tag == tag && dt.sort.name == info.datatype {
                                Some(())
                            } else {
                                None
                            }
                        });
                    if dt_match.is_some() {
                        if seen.insert(term) {
                            assignments.push((term, cons_term));
                        }
                        break;
                    }
                }
            }
        }

        assignments
    }
}

impl DatatypeSolver {
    /// Get constructor applications for model construction.
    /// Returns (result_term, constructor_name, argument_terms) for each constructor app.
    pub fn get_constructor_applications(&self) -> Vec<(TermId, String, Vec<TermId>)> {
        self.constructor_apps
            .iter()
            .map(|(&term, (cons, args))| (term, cons.clone(), args.clone()))
            .collect()
    }

    /// Get all interned datatype terms.
    pub fn get_interned_terms(&self) -> Vec<TermId> {
        self.term_info.keys().copied().collect()
    }

    /// Check if a term is a datatype term.
    pub fn is_datatype_term(&self, term: TermId) -> bool {
        self.term_info.contains_key(&term)
            || self.constructor_apps.contains_key(&term)
            || self.selector_apps.contains_key(&term)
    }

    /// Get the constructor name for a constructor tag and datatype.
    pub fn get_constructor_name_by_tag(&self, datatype: &str, tag: u32) -> Option<String> {
        self.datatypes
            .get(datatype)
            .and_then(|dt| dt.get_constructor_by_tag(tag))
            .map(|c| c.name.clone())
    }
}

impl TheoryCombination for DatatypeSolver {
    fn notify_equality(&mut self, eq: EqualityNotification) -> bool {
        let lhs_info = self.constructor_apps.get(&eq.lhs).cloned();
        let rhs_info = self.constructor_apps.get(&eq.rhs).cloned();

        // Check constructor clash: c1(...) = c2(...) with c1 != c2 => conflict
        if let (Some((cons_lhs, args_lhs)), Some((cons_rhs, args_rhs))) = (&lhs_info, &rhs_info) {
            if cons_lhs != cons_rhs {
                // Different constructors -- this is a conflict
                return false;
            }

            // Same constructor: c(a1,...,an) = c(b1,...,bn) implies ai = bi (injectivity)
            // Propagate these equalities to be shared with other theories.
            self.shared_equalities.clear();
            let n = args_lhs.len().min(args_rhs.len());
            for i in 0..n {
                if args_lhs[i] != args_rhs[i] {
                    self.shared_equalities.push(EqualityNotification {
                        lhs: args_lhs[i],
                        rhs: args_rhs[i],
                        reason: eq.reason,
                    });
                }
            }

            // Also record this as an equality constraint in the solver
            let reason = eq.reason.unwrap_or(eq.lhs);
            self.assert_eq(eq.lhs, eq.rhs, reason);

            true
        } else if lhs_info.is_some() || rhs_info.is_some() {
            // One side is a constructor application, the other might be a variable.
            // Accept the equality -- this constrains the variable to that constructor.
            let reason = eq.reason.unwrap_or(eq.lhs);
            self.assert_eq(eq.lhs, eq.rhs, reason);

            // If the variable side has a known constructor from a previous equality,
            // check for clash
            if let Some((cons_name, _)) = &lhs_info
                && let Some(info) = self.term_info.get(&eq.rhs)
                && let Some(tag) = info.constructor
            {
                let lhs_tag = self
                    .find_datatype_for_constructor(cons_name)
                    .and_then(|dt| dt.get_constructor(cons_name))
                    .map(|c| c.tag);
                if let Some(lt) = lhs_tag
                    && lt != tag
                {
                    return false;
                }
            }

            if let Some((cons_name, _)) = &rhs_info
                && let Some(info) = self.term_info.get(&eq.lhs)
                && let Some(tag) = info.constructor
            {
                let rhs_tag = self
                    .find_datatype_for_constructor(cons_name)
                    .and_then(|dt| dt.get_constructor(cons_name))
                    .map(|c| c.tag);
                if let Some(rt) = rhs_tag
                    && rt != tag
                {
                    return false;
                }
            }

            true
        } else {
            // Check if either term is registered as a datatype value
            let lhs_registered = self.term_info.contains_key(&eq.lhs);
            let rhs_registered = self.term_info.contains_key(&eq.rhs);

            if lhs_registered || rhs_registered {
                let reason = eq.reason.unwrap_or(eq.lhs);
                self.assert_eq(eq.lhs, eq.rhs, reason);
                true
            } else {
                // Neither term is relevant to the datatype theory
                false
            }
        }
    }

    fn get_shared_equalities(&self) -> Vec<EqualityNotification> {
        self.shared_equalities.clone()
    }

    fn is_relevant(&self, term: TermId) -> bool {
        self.term_info.contains_key(&term)
            || self.constructor_apps.contains_key(&term)
            || self.selector_apps.contains_key(&term)
            || self.recognizer_apps.contains_key(&term)
    }
}

// Standard datatype builders for common types

impl DatatypeDecl {
    /// Create a Unit type (single nullary constructor)
    #[must_use]
    pub fn unit() -> Self {
        Self::new("Unit").with_constructor(Constructor::new("unit", 0))
    }

    /// Create a Boolean type (two nullary constructors)
    #[must_use]
    pub fn boolean() -> Self {
        Self::new("Bool")
            .with_constructor(Constructor::new("true", 0))
            .with_constructor(Constructor::new("false", 1))
    }

    /// Create an Option type (None | Some(value))
    #[must_use]
    pub fn option(element_sort: &str) -> Self {
        Self::parametric("Option", 1)
            .with_constructor(Constructor::new("None", 0))
            .with_constructor(Constructor::new("Some", 1).with_field("value", element_sort))
    }

    /// Create a Pair type
    #[must_use]
    pub fn pair(first_sort: &str, second_sort: &str) -> Self {
        Self::parametric("Pair", 2).with_constructor(
            Constructor::new("mkpair", 0)
                .with_field("first", first_sort)
                .with_field("second", second_sort),
        )
    }

    /// Create a List type (nil | cons(head, tail))
    #[must_use]
    pub fn list(element_sort: &str) -> Self {
        Self::parametric("List", 1)
            .recursive()
            .with_constructor(Constructor::new("nil", 0))
            .with_constructor(
                Constructor::new("cons", 1)
                    .with_field("head", element_sort)
                    .with_field("tail", "List"),
            )
    }

    /// Create a Tree type (leaf(value) | node(left, right))
    #[must_use]
    pub fn tree(element_sort: &str) -> Self {
        Self::parametric("Tree", 1)
            .recursive()
            .with_constructor(Constructor::new("leaf", 0).with_field("value", element_sort))
            .with_constructor(
                Constructor::new("node", 1)
                    .with_field("left", "Tree")
                    .with_field("right", "Tree"),
            )
    }

    /// Create a simple enumeration
    #[must_use]
    pub fn enumeration(name: &str, values: &[&str]) -> Self {
        let mut decl = Self::new(name);
        for (tag, &value) in values.iter().enumerate() {
            decl = decl.with_constructor(Constructor::new(value, tag as u32));
        }
        decl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constructor_builder() {
        let cons = Constructor::new("cons", 0)
            .with_field("head", "Int")
            .with_field("tail", "List");

        assert_eq!(cons.name, "cons");
        assert_eq!(cons.arity(), 2);
        assert!(!cons.is_nullary());
        assert_eq!(cons.fields[0].name, "head");
        assert_eq!(cons.fields[1].name, "tail");
    }

    #[test]
    fn test_datatype_list() {
        let list = DatatypeDecl::list("Int");

        assert_eq!(list.sort.name, "List");
        assert_eq!(list.sort.arity, 1);
        assert!(list.is_recursive);
        assert_eq!(list.constructors.len(), 2);

        assert!(
            list.get_constructor("nil")
                .expect("test operation should succeed")
                .is_nullary()
        );
        assert_eq!(
            list.get_constructor("cons")
                .expect("test operation should succeed")
                .arity(),
            2
        );
    }

    #[test]
    fn test_datatype_tree() {
        let tree = DatatypeDecl::tree("Int");

        assert_eq!(tree.sort.name, "Tree");
        assert!(tree.is_recursive);
        assert_eq!(tree.constructors.len(), 2);

        assert_eq!(
            tree.get_constructor("leaf")
                .expect("test operation should succeed")
                .arity(),
            1
        );
        assert_eq!(
            tree.get_constructor("node")
                .expect("test operation should succeed")
                .arity(),
            2
        );
    }

    #[test]
    fn test_enumeration() {
        let color = DatatypeDecl::enumeration("Color", &["Red", "Green", "Blue"]);

        assert_eq!(color.sort.name, "Color");
        assert_eq!(color.constructors.len(), 3);
        assert!(
            color
                .get_constructor("Red")
                .expect("test operation should succeed")
                .is_nullary()
        );
        assert!(
            color
                .get_constructor("Green")
                .expect("test operation should succeed")
                .is_nullary()
        );
        assert!(
            color
                .get_constructor("Blue")
                .expect("test operation should succeed")
                .is_nullary()
        );
    }

    #[test]
    fn test_selectors() {
        let pair = DatatypeDecl::pair("Int", "Bool");
        let selectors = pair.selectors();

        assert_eq!(selectors.len(), 2);
        assert!(selectors.iter().any(|s| s.name == "first"));
        assert!(selectors.iter().any(|s| s.name == "second"));
    }

    #[test]
    fn test_recognizers() {
        let list = DatatypeDecl::list("Int");
        let recognizers = list.recognizers();

        assert_eq!(recognizers.len(), 2);
        assert!(recognizers.contains(&"is-nil".to_string()));
        assert!(recognizers.contains(&"is-cons".to_string()));
    }

    #[test]
    fn test_solver_register_datatype() {
        let mut solver = DatatypeSolver::new();
        let list = DatatypeDecl::list("Int");
        solver.register_datatype(list);

        assert!(solver.get_datatype("List").is_some());
    }

    #[test]
    fn test_solver_constructor_distinctness() {
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let nil = TermId::new(1);
        let cons = TermId::new(2);
        let head = TermId::new(3);
        let tail = TermId::new(4);
        let reason = TermId::new(100);

        solver.register_constructor(nil, "nil", vec![]);
        solver.register_constructor(cons, "cons", vec![head, tail]);

        // Assert nil = cons (should cause conflict)
        solver.assert_eq(nil, cons, reason);

        let result = solver.check().expect("test operation should succeed");
        assert!(matches!(result, TheoryResult::Unsat(_)));
    }

    #[test]
    fn test_solver_same_constructor_no_conflict() {
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let nil1 = TermId::new(1);
        let nil2 = TermId::new(2);
        let reason = TermId::new(100);

        solver.register_constructor(nil1, "nil", vec![]);
        solver.register_constructor(nil2, "nil", vec![]);

        // Assert nil1 = nil2 (same constructor, should be OK)
        solver.assert_eq(nil1, nil2, reason);

        let result = solver.check().expect("test operation should succeed");
        assert!(matches!(result, TheoryResult::Sat));
    }

    #[test]
    fn test_solver_injectivity_conflict() {
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::pair("Int", "Int"));

        let pair1 = TermId::new(1);
        let pair2 = TermId::new(2);
        let a = TermId::new(3);
        let b = TermId::new(4);
        let c = TermId::new(5);
        let reason_eq = TermId::new(100);
        let reason_neq = TermId::new(101);

        solver.register_constructor(pair1, "mkpair", vec![a, b]);
        solver.register_constructor(pair2, "mkpair", vec![c, b]);

        // Assert pair1 = pair2
        solver.assert_eq(pair1, pair2, reason_eq);

        // Assert a != c (conflict with injectivity)
        solver.assert_neq(a, c, reason_neq);

        let result = solver.check().expect("test operation should succeed");
        assert!(matches!(result, TheoryResult::Unsat(_)));
    }

    #[test]
    fn test_solver_push_pop() {
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let nil = TermId::new(1);
        let cons = TermId::new(2);
        let head = TermId::new(3);
        let tail = TermId::new(4);
        let reason = TermId::new(100);

        solver.register_constructor(nil, "nil", vec![]);
        solver.register_constructor(cons, "cons", vec![head, tail]);

        solver.push();

        solver.assert_eq(nil, cons, reason);
        let result = solver.check().expect("test operation should succeed");
        assert!(matches!(result, TheoryResult::Unsat(_)));

        solver.pop();

        // After pop, should be SAT again
        let result = solver.check().expect("test operation should succeed");
        assert!(matches!(result, TheoryResult::Sat));
    }

    #[test]
    fn test_option_datatype() {
        let option = DatatypeDecl::option("Int");

        assert_eq!(option.sort.name, "Option");
        assert_eq!(option.constructors.len(), 2);
        assert!(option.get_constructor("None").is_some());
        assert!(
            option
                .get_constructor("None")
                .is_some_and(|c| c.is_nullary())
        );
        assert!(
            option
                .get_constructor("Some")
                .is_some_and(|c| c.arity() == 1)
        );
    }

    #[test]
    fn test_solver_constructor_mutual_exclusivity() {
        // Test: x = Monday AND x = Tuesday should be UNSAT
        // This is the dt_08 test case
        let mut solver = DatatypeSolver::new();

        // Register a Weekday enumeration
        let weekday = DatatypeDecl::enumeration(
            "Weekday",
            &[
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
        );
        solver.register_datatype(weekday);

        // day is a variable (no constructor registered for it)
        let day = TermId::new(1);

        // Monday and Tuesday are constructor applications
        let monday = TermId::new(2);
        let tuesday = TermId::new(3);
        solver.register_constructor(monday, "Monday", vec![]);
        solver.register_constructor(tuesday, "Tuesday", vec![]);

        let reason1 = TermId::new(100);
        let reason2 = TermId::new(101);

        // Assert day = Monday
        solver.assert_eq(day, monday, reason1);
        // Assert day = Tuesday (contradiction!)
        solver.assert_eq(day, tuesday, reason2);

        let result = solver.check();
        assert!(result.is_ok());
        assert!(
            matches!(result, Ok(TheoryResult::Unsat(_))),
            "Expected UNSAT when variable equals two different constructors"
        );
    }

    #[test]
    fn test_solver_same_constructor_multiple_eq() {
        // Test: x = Monday AND y = Monday should be SAT (no conflict)
        let mut solver = DatatypeSolver::new();

        let weekday = DatatypeDecl::enumeration("Weekday", &["Monday", "Tuesday"]);
        solver.register_datatype(weekday);

        let x = TermId::new(1);
        let y = TermId::new(2);
        let monday1 = TermId::new(3);
        let monday2 = TermId::new(4);
        solver.register_constructor(monday1, "Monday", vec![]);
        solver.register_constructor(monday2, "Monday", vec![]);

        let reason1 = TermId::new(100);
        let reason2 = TermId::new(101);

        solver.assert_eq(x, monday1, reason1);
        solver.assert_eq(y, monday2, reason2);

        let result = solver.check();
        assert!(result.is_ok());
        assert!(
            matches!(result, Ok(TheoryResult::Sat)),
            "Expected SAT when different variables equal same constructor"
        );
    }

    #[test]
    fn test_acyclicity_self_cons_is_unsat() {
        // Regression (audit theories-p3): x = cons(h, x) has no finite model and
        // must be reported UNSAT by the acyclicity (occurs) check.
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let x = TermId::new(1);
        let head = TermId::new(2);
        let cons = TermId::new(3);
        let reason = TermId::new(100);

        // cons(head, x)
        solver.register_constructor(cons, "cons", vec![head, x]);
        // x = cons(head, x)
        solver.assert_eq(x, cons, reason);

        let result = solver.check().expect("check must not error");
        assert!(
            matches!(result, TheoryResult::Unsat(_)),
            "cyclic term x = cons(h, x) must be UNSAT"
        );
    }

    #[test]
    fn test_acyclicity_acyclic_is_sat() {
        // A finite well-founded term must remain SAT.
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let nil = TermId::new(1);
        let head = TermId::new(2);
        let cons = TermId::new(3);
        let x = TermId::new(4);
        let reason = TermId::new(100);

        solver.register_constructor(nil, "nil", vec![]);
        solver.register_constructor(cons, "cons", vec![head, nil]);
        solver.assert_eq(x, cons, reason);

        let result = solver.check().expect("check must not error");
        assert!(matches!(result, TheoryResult::Sat));
    }

    #[test]
    fn test_transitive_constructor_conflict() {
        // Regression: x = y, y = Monday, x = Tuesday should be UNSAT even though
        // no single variable is directly equated to two constructors.
        let mut solver = DatatypeSolver::new();
        let weekday = DatatypeDecl::enumeration("Weekday", &["Monday", "Tuesday"]);
        solver.register_datatype(weekday);

        let x = TermId::new(1);
        let y = TermId::new(2);
        let monday = TermId::new(3);
        let tuesday = TermId::new(4);
        solver.register_constructor(monday, "Monday", vec![]);
        solver.register_constructor(tuesday, "Tuesday", vec![]);

        solver.assert_eq(x, y, TermId::new(100));
        solver.assert_eq(y, monday, TermId::new(101));
        solver.assert_eq(x, tuesday, TermId::new(102));

        let result = solver.check().expect("check must not error");
        assert!(
            matches!(result, TheoryResult::Unsat(_)),
            "x=y ∧ y=Monday ∧ x=Tuesday must be UNSAT"
        );
    }

    #[test]
    fn test_pop_restores_constructor_tag() {
        // Regression (audit theories-p3): a recognizer/constructor tag asserted
        // inside a scope must not survive pop().
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let x = TermId::new(1);
        let cons = TermId::new(2);
        let head = TermId::new(3);
        let tail = TermId::new(4);
        solver.register_term(x, "List");
        solver.register_constructor(cons, "cons", vec![head, tail]);

        solver.push();
        // Inside the scope: x is a cons.
        solver.assert_constructor(x, "cons");
        assert_eq!(
            solver.get_constructor_tag(x),
            solver.get_constructor_tag(cons)
        );
        solver.pop();

        // After pop, x must no longer carry the cons tag.
        assert_eq!(
            solver.get_constructor_tag(x),
            None,
            "constructor tag must be undone by pop()"
        );
    }

    #[test]
    fn test_pop_restores_constructor_app() {
        // A constructor application registered inside a scope must be removed by
        // pop() so later checks do not see leaked apps.
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let cons = TermId::new(2);
        let head = TermId::new(3);
        let tail = TermId::new(4);

        solver.push();
        solver.register_constructor(cons, "cons", vec![head, tail]);
        assert!(solver.get_constructor_tag(cons).is_some());
        solver.pop();

        assert_eq!(
            solver.get_constructor_tag(cons),
            None,
            "constructor app must be undone by pop()"
        );
        assert!(!solver.is_datatype_term(cons));
    }

    #[test]
    fn test_negated_recognizer_all_excluded_is_unsat() {
        // not(is-nil(x)) ∧ not(is-cons(x)) excludes every constructor of List,
        // so x has no possible value -> UNSAT.
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let x = TermId::new(1);
        solver.register_term(x, "List");

        let is_nil = TermId::new(10);
        let is_cons = TermId::new(11);
        solver.register_recognizer(is_nil, "is-nil", x);
        solver.register_recognizer(is_cons, "is-cons", x);

        solver
            .assert_false(is_nil)
            .expect("assert_false must not error");
        solver
            .assert_false(is_cons)
            .expect("assert_false must not error");

        let result = solver.check().expect("check must not error");
        assert!(
            matches!(result, TheoryResult::Unsat(_)),
            "excluding all constructors of x must be UNSAT"
        );
    }

    #[test]
    fn test_negated_recognizer_conflicts_with_constructor() {
        // is-cons asserted true (x is cons) together with not(is-cons(x)) is a
        // direct contradiction.
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let x = TermId::new(1);
        solver.register_term(x, "List");

        let is_cons_pos = TermId::new(10);
        let is_cons_neg = TermId::new(11);
        solver.register_recognizer(is_cons_pos, "is-cons", x);
        solver.register_recognizer(is_cons_neg, "is-cons", x);

        // Assert is-cons(x) true -> x has constructor cons.
        solver
            .assert_true(is_cons_pos)
            .expect("assert_true must not error");
        // Assert not(is-cons(x)) -> x excludes cons.
        solver
            .assert_false(is_cons_neg)
            .expect("assert_false must not error");

        let result = solver.check().expect("check must not error");
        assert!(matches!(result, TheoryResult::Unsat(_)));
    }

    #[test]
    fn test_negated_recognizer_undone_by_pop() {
        // A negated recognizer asserted inside a scope must not constrain the
        // term after pop().
        let mut solver = DatatypeSolver::new();
        solver.register_datatype(DatatypeDecl::list("Int"));

        let x = TermId::new(1);
        solver.register_term(x, "List");
        let is_nil = TermId::new(10);
        let is_cons = TermId::new(11);
        solver.register_recognizer(is_nil, "is-nil", x);
        solver.register_recognizer(is_cons, "is-cons", x);

        solver
            .assert_false(is_nil)
            .expect("assert_false must not error");

        solver.push();
        solver
            .assert_false(is_cons)
            .expect("assert_false must not error");
        // Both constructors excluded inside the scope -> UNSAT.
        assert!(matches!(
            solver.check().expect("check must not error"),
            TheoryResult::Unsat(_)
        ));
        solver.pop();

        // After pop, only is-nil is excluded -> SAT (x could be cons).
        assert!(matches!(
            solver.check().expect("check must not error"),
            TheoryResult::Sat
        ));
    }

    #[test]
    fn test_solver_same_variable_same_constructor() {
        // Test: x = Monday AND x = Monday should be SAT
        let mut solver = DatatypeSolver::new();

        let weekday = DatatypeDecl::enumeration("Weekday", &["Monday", "Tuesday"]);
        solver.register_datatype(weekday);

        let x = TermId::new(1);
        let monday1 = TermId::new(2);
        let monday2 = TermId::new(3);
        solver.register_constructor(monday1, "Monday", vec![]);
        solver.register_constructor(monday2, "Monday", vec![]);

        let reason1 = TermId::new(100);
        let reason2 = TermId::new(101);

        solver.assert_eq(x, monday1, reason1);
        solver.assert_eq(x, monday2, reason2);

        let result = solver.check();
        assert!(result.is_ok());
        assert!(
            matches!(result, Ok(TheoryResult::Sat)),
            "Expected SAT when same variable equals same constructor"
        );
    }
}

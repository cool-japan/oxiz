//! A constant times a sum, `(* 240 (+ k 1))`, is linear. It used to be rejected
//! as nonlinear, which left the comparison around it without a meaning.

use oxiz_solver::Context;

fn check(sort: &str, names: &[&str], assertions: &str) -> Vec<String> {
    let logic = if sort == "Int" { "QF_LIA" } else { "QF_LRA" };
    let decls: String = names
        .iter()
        .map(|n| format!("(declare-const {n} {sort})\n"))
        .collect();
    Context::new()
        .execute_script(&format!(
            "(set-logic {logic})\n{decls}{assertions}\n(check-sat)\n"
        ))
        .expect("script executes")
}

#[test]
fn contradicting_bounds_on_a_scaled_sum_are_unsat() {
    for sort in ["Int", "Real"] {
        for assertions in [
            "(assert (<= d (* 240 (+ k 1)))) (assert (> d (* 240 (+ k 1))))",
            "(assert (<= d (* 240 (+ k 1)))) (assert (> d (+ 240 (* 240 k))))",
            "(assert (<= d (* 2 (+ k 1)))) (assert (= d 10)) (assert (= k 0))",
            "(assert (<= d (* (- k 1) 2))) (assert (= d 10)) (assert (= k 5))",
        ] {
            assert_eq!(
                check(sort, &["d", "k"], assertions),
                ["unsat"],
                "{sort}: {assertions}"
            );
        }
    }
}

#[test]
fn a_sum_beside_a_scaled_sum_is_sat() {
    for sort in ["Int", "Real"] {
        assert_eq!(
            check(
                sort,
                &["a", "h", "d1", "d2", "k1", "k2", "r", "b"],
                "(assert (= b (+ a h d1 (* 30 k1) r d2 (* 30 k2))))
                 (assert (<= d2 (* 240 (+ k2 1))))
                 (assert (>= r 540))",
            ),
            ["sat"],
            "{sort}"
        );
    }
}

/// `4611686018427387904 * 4` is `2^64`, which 64-bit coefficients cannot hold.
#[test]
fn a_coefficient_that_does_not_fit_is_not_guessed() {
    let answer = check(
        "Int",
        &["k"],
        "(assert (<= (* 4611686018427387904 (* 4 (+ k 1))) 0)) (assert (>= k 0))",
    );
    assert_ne!(answer, ["sat"]);
}

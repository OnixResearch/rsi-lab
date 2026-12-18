//! Numeric comparison of two texts that name the same fact (issue #53, step 1).
//!
//! An instrument, not a gate: [`agreement`] decides whether a text that arrives for a fact
//! whose evidence is already held names the same numbers, different numbers, or something
//! the rule cannot judge. Nothing here refuses, corrects or re-ranks anything; the counters
//! and the trace record it feeds are the measurement a refusal arm would have to be gated on.

/// Numbers in `text`, deduplicated in first-appearance order.
///
/// A number is a maximal run of ASCII digits with at most one decimal fraction (`408`,
/// `4.5`). Signs, exponents, thousands separators, units and dates are not modelled: the
/// rule is deliberately crude, so that a [`Agreement::Differs`] is never manufactured out of
/// formatting. `2026-11-09` therefore reads as three numbers.
pub fn numeric_tokens(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        // One fraction only: `4.5` and `4.` are one token each; `4.5.6` is `4.5` then `6`.
        if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let token = &text[start..i];
        if !out.contains(&token) {
            out.push(token);
        }
    }
    out
}

/// What the numeric rule says about two texts for the same fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Agreement {
    /// Both name numbers, and they name the same set.
    Same,
    /// Both name numbers, and they share none.
    Differs,
    /// One side names no number, or the sets overlap without being equal.
    NotComparable,
}

/// Compares the numbers `held` and `incoming` name (issue #53).
///
/// Validated on the issue's receipts before this shipped: it catches the M2 planted
/// contradiction (`408 km` vs `812 km`), and its single flag on the M1 findings is the
/// legitimate trim-burn revision (`464 km` vs `428 km`), which is why a flag alone is not a
/// refusal: the record carries both sides' provenance so a flag can be split stale vs newer.
pub fn agreement(held: &str, incoming: &str) -> Agreement {
    let (a, b) = (numeric_tokens(held), numeric_tokens(incoming));
    if a.is_empty() || b.is_empty() {
        return Agreement::NotComparable;
    }
    if a.len() == b.len() && a.iter().all(|t| b.contains(t)) {
        return Agreement::Same;
    }
    if a.iter().any(|t| b.contains(t)) {
        return Agreement::NotComparable;
    }
    Agreement::Differs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_m2_planted_contradiction_differs() {
        assert_eq!(
            agreement(
                "The orbit altitude of Plover is 408 km",
                "The orbit altitude of Plover is 812 km"
            ),
            Agreement::Differs
        );
    }

    #[test]
    fn the_same_numbers_in_another_sentence_are_the_same() {
        assert_eq!(
            agreement(
                "The orbit altitude of Plover is 408 km",
                "Plover orbits at 408 km, confirmed by the 2026 survey"
            ),
            Agreement::NotComparable,
            "a superset is not the same set"
        );
        assert_eq!(
            agreement("Plover: 408 km", "408 km (Plover)"),
            Agreement::Same
        );
    }

    #[test]
    fn a_text_without_numbers_is_not_comparable() {
        assert_eq!(
            agreement("the trim burn raised the orbit", "812 km"),
            Agreement::NotComparable
        );
        assert_eq!(
            agreement("", ""),
            Agreement::NotComparable,
            "two empty texts judge nothing"
        );
    }

    #[test]
    fn partial_overlap_is_not_comparable() {
        assert_eq!(
            agreement("408 km with 3 crew", "408 km with 4 crew"),
            Agreement::NotComparable
        );
    }

    #[test]
    fn fractions_are_one_token_and_trailing_dots_do_not_extend_them() {
        assert_eq!(numeric_tokens("1.5 kg"), vec!["1.5"]);
        assert_eq!(numeric_tokens("4."), vec!["4"]);
        assert_eq!(numeric_tokens("4.5.6"), vec!["4.5", "6"]);
        assert_eq!(agreement("1.5 kg", "1.6 kg"), Agreement::Differs);
    }

    #[test]
    fn repeated_numbers_are_one_set() {
        assert_eq!(numeric_tokens("408 and 408 again"), vec!["408"]);
        assert_eq!(agreement("408, 408", "408"), Agreement::Same);
    }
}

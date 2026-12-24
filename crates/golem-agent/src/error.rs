//! File-scoped load errors and near-name suggestions.

use std::fmt;

/// One thing wrong with an agent directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError {
    /// The file, relative to the agent directory, e.g. `agent.toml`.
    pub file: String,
    /// What is wrong and, where it can, what to do.
    pub message: String,
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.file, self.message)
    }
}

/// The known name closest to `name`, if it is one or two edits away.
pub fn suggest<'a>(name: &str, known: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut best: Option<(&'a str, usize)> = None;
    for candidate in known {
        if candidate == name {
            continue;
        }
        let distance = levenshtein(name, candidate);
        if distance > 2 {
            continue;
        }
        match best {
            None => best = Some((candidate, distance)),
            Some((_prev, prev_dist)) if distance < prev_dist => best = Some((candidate, distance)),
            Some((prev, prev_dist)) if distance == prev_dist && candidate < prev => {
                best = Some((candidate, distance));
            }
            _ => {}
        }
    }
    best.map(|(name, _)| name)
}

/// `"; did you mean {s}?"` or ``.
pub fn did_you_mean<'a>(name: &str, known: impl IntoIterator<Item = &'a str>) -> String {
    match suggest(name, known) {
        Some(s) => format!("; did you mean {s}?"),
        None => String::new(),
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut cur = vec![0; n + 1];
    for (i, ac) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, bc) in b.iter().enumerate() {
            let cost = usize::from(*ac != *bc);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_near_name_is_suggested_and_a_far_one_is_not() {
        let known = ["get_ticket", "search_tickets", "post_reply"];
        assert_eq!(suggest("get_tickets", known), Some("get_ticket"));
        assert_eq!(suggest("post_rply", known), Some("post_reply"));
        assert_eq!(suggest("delete_everything", known), None);
        assert_eq!(
            suggest("get_ticket", known),
            None,
            "an exact name needs no suggestion"
        );
        assert_eq!(
            did_you_mean("get_tickets", known),
            "; did you mean get_ticket?"
        );
    }
}

//! `golem agent stats`: how tool search went in one journaled session.

use crate::journal::{DecodedEvent, JournalError, JournalPort};
use crate::search_stats::{tool_search_stats, SearchCounts, ToolSearchStats};
use crate::types::{JournalEvent, SessionKey, ToolSearch};

const COLUMNS: [&str; 7] = [
    "searches",
    "empty_searches",
    "repeated_empty",
    "loaded",
    "loaded_then_used",
    "not_loaded_calls",
    "unloaded",
];

const TOOL_COLUMNS: [&str; 7] = [
    "loads",
    "calls",
    "not_loaded_calls",
    "unloads",
    "last_loaded",
    "last_used",
    "loaded",
];

/// Count how tool search went in `key`'s session against the agent's
/// `policy`. `None` when the journal holds no rows for `key`.
pub fn load<J: JournalPort>(
    journal: &J,
    key: SessionKey,
    policy: &ToolSearch,
) -> Result<Option<ToolSearchStats>, JournalError> {
    let events: Vec<JournalEvent> = journal
        .load(key)?
        .into_iter()
        .filter_map(|row| match row {
            DecodedEvent::Known(event) => Some(event),
            DecodedEvent::Unknown { .. } => None,
        })
        .collect();
    Ok((!events.is_empty()).then(|| tool_search_stats(&events, policy)))
}

/// One line per run, numbered from 1, then the session's total, then a blank
/// line and one row per deferred tool. The run columns are `SearchCounts`'s
/// fields; the tool columns are `ToolCounts`'s fields.
pub fn render(stats: &ToolSearchStats) -> String {
    let mut out = format!("{:<7}", "run");
    for name in COLUMNS {
        out.push_str(&format!("  {name}"));
    }
    out.push('\n');
    for (n, run) in stats.runs.iter().enumerate() {
        row(&mut out, &(n + 1).to_string(), run);
    }
    row(&mut out, "session", &stats.session);
    out.push('\n');
    render_tools(&mut out, stats);
    out
}

fn render_tools(out: &mut String, stats: &ToolSearchStats) {
    let tool_width = stats
        .tools
        .keys()
        .map(|id| id.as_str().len())
        .max()
        .map_or(4, |n| n.max(4));
    out.push_str(&format!("{:<tool_width$}", "tool"));
    for name in TOOL_COLUMNS {
        out.push_str(&format!("  {name}"));
    }
    out.push('\n');
    for (tool, counts) in &stats.tools {
        out.push_str(&format!("{:<tool_width$}", tool.as_str()));
        let last_loaded = counts
            .last_loaded_run
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".to_string());
        let last_used = counts
            .last_used_run
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".to_string());
        let loaded = if counts.loaded { "yes" } else { "no" };
        let values = [
            counts.loads.to_string(),
            counts.calls.to_string(),
            counts.not_loaded_calls.to_string(),
            counts.unloads.to_string(),
            last_loaded,
            last_used,
            loaded.to_string(),
        ];
        for (name, value) in TOOL_COLUMNS.iter().zip(values) {
            out.push_str(&format!("  {value:>width$}", width = name.len()));
        }
        out.push('\n');
    }
}

fn row(out: &mut String, label: &str, counts: &SearchCounts) {
    let values = [
        counts.searches,
        counts.empty_searches,
        counts.repeated_empty,
        counts.loaded,
        counts.loaded_then_used,
        counts.not_loaded_calls,
        counts.unloaded,
    ];
    out.push_str(&format!("{label:<7}"));
    for (name, value) in COLUMNS.iter().zip(values) {
        out.push_str(&format!("  {value:>width$}", width = name.len()));
    }
    out.push('\n');
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

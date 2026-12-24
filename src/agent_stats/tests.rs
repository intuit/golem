use std::collections::BTreeMap;

use super::*;
use crate::journal::MemoryJournal;
use crate::search_stats::{SearchCounts, ToolCounts, ToolSearchStats};
use crate::types::{CapabilityId, SessionId, SessionKey, SubjectId, TenantId, ToolSearch};

#[test]
fn render_lists_each_run_then_the_session() {
    let run = SearchCounts {
        searches: 2,
        empty_searches: 1,
        repeated_empty: 1,
        loaded: 3,
        loaded_then_used: 2,
        not_loaded_calls: 0,
        unloaded: 0,
    };
    let mut tools = BTreeMap::new();
    tools.insert(
        CapabilityId::from_static("run_kpi"),
        ToolCounts {
            loads: 1,
            calls: 2,
            not_loaded_calls: 0,
            unloads: 0,
            last_loaded_run: Some(1),
            last_used_run: None,
            loaded: true,
        },
    );
    let stats = ToolSearchStats {
        session: run,
        runs: vec![run],
        tools,
    };
    assert_eq!(
            render(&stats),
            "\
run      searches  empty_searches  repeated_empty  loaded  loaded_then_used  not_loaded_calls  unloaded
1               2               1               1       3                 2                 0         0
session         2               1               1       3                 2                 0         0

tool     loads  calls  not_loaded_calls  unloads  last_loaded  last_used  loaded
run_kpi      1      2                 0        0            1          -     yes
"
        );
}

#[test]
fn render_prints_a_tool_header_when_there_are_no_tools() {
    let stats = ToolSearchStats::default();
    assert_eq!(
            render(&stats),
            "\
run      searches  empty_searches  repeated_empty  loaded  loaded_then_used  not_loaded_calls  unloaded
session         0               0               0       0                 0                 0         0

tool  loads  calls  not_loaded_calls  unloads  last_loaded  last_used  loaded
"
        );
}

#[test]
fn a_session_the_journal_lacks_is_none() {
    let key = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(7),
    );
    let policy = ToolSearch::new(BTreeMap::new());
    assert_eq!(load(&MemoryJournal::new(), key, &policy).unwrap(), None);
}

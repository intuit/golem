use std::sync::{Arc, Mutex};
use std::time::Duration;

use golem_core::journal::MemoryJournal;
use golem_core::model::{ScriptedModel, ToolSpec};
use golem_core::protocol::Disclosure;
use golem_core::types::{BudgetAllowance, SessionId, SessionKey, SubjectId, TenantId};
use golem_server::{sessions_keyed, SessionTuning};
use golem_session::tools::Tools;

#[test]
fn keyed_factory_passes_key_tools_and_tuning() {
    let key = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
    );
    let tools_key = Arc::new(Mutex::new(None));
    let model_inputs = Arc::new(Mutex::new(None));
    let tools_key_for_factory = Arc::clone(&tools_key);
    let model_inputs_for_factory = Arc::clone(&model_inputs);
    let tuning = SessionTuning {
        model_budget: 17,
        cap_budget: 19,
        child_allowance: BudgetAllowance::new(2, 3),
        max_delegations: 5,
        queue_deadline: Duration::from_secs(7),
        replay_turns: 11,
        disclose: Disclosure::default(),
    };

    let sessions = sessions_keyed(
        MemoryJournal::new(),
        tuning,
        "prompt".to_owned(),
        move |seen_key| {
            *tools_key_for_factory.lock().unwrap() = Some(seen_key);
            Tools::new()
        },
        move |seen_key, specs: &[ToolSpec]| {
            *model_inputs_for_factory.lock().unwrap() = Some((seen_key, specs.to_vec()));
            ScriptedModel { events: vec![] }
        },
    );

    let config = sessions(key);
    assert_eq!(*tools_key.lock().unwrap(), Some(key));
    assert_eq!(*model_inputs.lock().unwrap(), Some((key, Vec::new())));
    assert_eq!(config.key, key);
    assert_eq!(config.model_budget, tuning.model_budget);
    assert_eq!(config.cap_budget, tuning.cap_budget);
    assert_eq!(config.child_allowance, tuning.child_allowance);
    assert_eq!(config.max_delegations, tuning.max_delegations);
    assert_eq!(config.queue_deadline, tuning.queue_deadline);
    assert_eq!(config.replay_turns, tuning.replay_turns);
    assert_eq!(config.disclose, tuning.disclose);
}

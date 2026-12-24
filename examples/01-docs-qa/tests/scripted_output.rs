use std::process::Command;

#[test]
fn the_example_prints_the_tool_call_then_the_answer() {
    let out = Command::new(env!("CARGO_BIN_EXE_docs-qa"))
        .env_remove("GOLEM_MODEL")
        .output()
        .expect("docs-qa binary should run");
    assert!(
        out.status.success(),
        "docs-qa exited {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut lines = stdout.lines().map(str::trim).filter(|l| !l.is_empty());
    assert_eq!(lines.next(), Some("> search \"docs\""));
    assert_eq!(lines.next(), Some("see search result"));
    assert_eq!(lines.next(), None);
}

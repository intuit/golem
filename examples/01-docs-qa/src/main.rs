//! A scripted agent with a single search tool.
use golem::simple::Agent;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model = golem::model::from_env_scripted();
    let agent = Agent::new(model)
        .prompt("You answer questions about engineering docs.")
        .tool("search", search_docs);

    println!(
        "{}",
        agent.ask("how do I rotate a service credential?").await?
    );
    Ok(())
}

/// Local stand-in for a search index. The agent treats its output as untrusted.
fn search_docs(args: String) -> String {
    let query = args
        .strip_prefix("{\"query\":\"")
        .and_then(|rest| rest.strip_suffix("\"}"))
        .map(str::to_string)
        .unwrap_or(args);
    println!("> search {query:?}");
    format!("(pretend this greps a docs corpus for {query:?})")
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn the_scripted_run_reaches_the_tool() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        let agent = golem::simple::Agent::new(golem::model::from_env().unwrap())
            .prompt("test")
            .tool("search", move |q: String| {
                seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                super::search_docs(q)
            });
        agent.ask("x").await.unwrap();
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}

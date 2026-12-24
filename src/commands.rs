use anyhow::{ensure, Context};
use clap::Subcommand;
use golem::{
    agent::{report, Agent},
    journal::JournalPort,
    mcp,
    project::{project, Window},
    protocol::{Disclosure, ServerFrame},
    types::*,
};
use golem_journal_sqlite::open;
use std::{path::PathBuf, sync::Arc, time::Duration};

pub fn init(dir: PathBuf) -> anyhow::Result<()> {
    std::fs::create_dir(&dir)
        .with_context(|| format!("creating a new agent directory {}", dir.display()))?;
    std::fs::write(
        dir.join("agent.toml"),
        r#"[agent]
id = "assistant"

[soul]
prompt = ["prompt.md"]
model = "default"

[hands]
mcp = "mcp.toml"
tools = []

[budget]
model_calls = 12
tool_calls = 24
"#,
    )?;
    std::fs::write(dir.join("mcp.toml"), "")?;
    std::fs::write(
        dir.join("prompt.md"),
        "Answer questions clearly and concisely.\n",
    )?;
    let agent = load(&dir)?;
    println!("Created {} in {}", agent.id(), dir.display());
    Ok(())
}

pub fn load(dir: &std::path::Path) -> anyhow::Result<Arc<Agent>> {
    Agent::load(dir, &["default", "fast"])
        .map(Arc::new)
        .map_err(|errs| anyhow::anyhow!("{}", report::errors_text(&errs)))
}

#[derive(Subcommand)]
pub enum AgentCmd {
    /// Load DIR and print what would be built, or what is wrong
    Check {
        dir: PathBuf,
        /// Discover tools and validate the bundle against live servers
        #[arg(long)]
        online: bool,
        /// Check the bundle without contacting any servers (default)
        #[arg(long, conflicts_with = "online")]
        offline: bool,
        #[arg(long, value_delimiter = ',', default_value = "default,fast")]
        models: Vec<String>,
        /// Exit non-zero unless the bundle's hash is HASH
        #[arg(long)]
        verify: Option<String>,
        /// Check only a single named variant in prompt.lock
        #[arg(long)]
        variant: Option<String>,
        /// Exit non-zero if prompt.lock is missing beside agent.toml
        #[arg(long)]
        require_lock: bool,
    },
    /// Inspect, render, bless, or diff DIR's assembled prompts and prompt.lock
    Prompt {
        dir: PathBuf,
        /// Print per-variant prompt hashes, byte/token budgets, and fragment stats
        #[arg(long)]
        inspect: bool,
        /// Print the exact rendered system prompt (defaults to variant "default")
        #[arg(long)]
        render: bool,
        /// Variant name for --render (defaults to "default")
        #[arg(long)]
        variant: Option<String>,
        /// Write or update prompt.lock beside agent.toml for all declared variants
        #[arg(long)]
        bless: bool,
        /// Compare assembled variants against committed prompt.lock
        #[arg(long)]
        diff: bool,
    },
    /// Ask DIR's servers for every tool they offer, and show which are held
    Tools { dir: PathBuf },
    /// Count how tool search went in one journaled session of DIR's agent
    Stats {
        dir: PathBuf,
        #[arg(
            long,
            visible_alias = "db",
            default_value = "sqlite:golem.db",
            env = "GOLEM_DATABASE"
        )]
        database: String,
        #[arg(long, default_value_t = 1)]
        tenant: u128,
        #[arg(long, default_value_t = 1)]
        subject: u128,
        #[arg(long)]
        session: u128,
    },
    /// Write the editor schemas to DIR (default schemas/agent)
    Schema {
        #[arg(default_value = "schemas/agent")]
        dir: PathBuf,
    },
}
#[derive(clap::Args)]
pub struct RerunArgs {
    /// Base URL of the server, e.g. http://127.0.0.1:8788
    #[arg(long, default_value = "http://127.0.0.1:8788")]
    server: String,
    /// Bearer token the server accepts
    #[arg(long, env = "GOLEM_TOKEN", hide_env_values = true)]
    bearer: String,
    /// Session to fork
    #[arg(long, required_unless_present = "setup")]
    session: Option<u128>,
    /// Fork at the last rest point at or before this seq (default: the latest)
    #[arg(long, default_value_t = u64::MAX)]
    at: u64,
    /// A file of messages, one per line, said to a fresh session that is then forked
    #[arg(long, conflicts_with = "session")]
    setup: Option<PathBuf>,
    /// The message every fork is sent
    #[arg(long)]
    message: String,
    /// How many forks
    #[arg(long, default_value_t = 5,value_parser=clap::value_parser!(u32).range(1..=100))]
    runs: u32,
    /// Seconds each run may take to end
    #[arg(long, default_value_t = 300)]
    timeout_secs: u64,
}
pub fn key(tenant: u128, subject: u128, session: u128) -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(tenant),
        SubjectId::from_raw(subject),
        SessionId::from_raw(session),
    )
}
pub async fn rerun_cmd(args: RerunArgs) -> anyhow::Result<()> {
    let server = golem::rerun::Server {
        base: args.server.trim_end_matches('/').to_string(),
        bearer: args.bearer,
    };
    let timeout = Duration::from_secs(args.timeout_secs);
    let parent = match (args.session, args.setup) {
        (Some(session), _) => session,
        (None, Some(path)) => {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            let lines: Vec<String> = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
            let session = golem::rerun::setup(&server, &lines, timeout).await?;
            eprintln!("golem rerun: set up session {session}");
            session
        }
        (None, None) => anyhow::bail!("name a --session to fork, or a --setup file"),
    };
    let plan = golem::rerun::Plan {
        parent,
        at_seq: golem::types::Seq::from_raw(args.at),
        message: args.message,
        runs: args.runs,
        timeout,
    };
    let runs = golem::rerun::rerun(&server, &plan).await?;
    for run in &runs {
        println!("{}", serde_json::to_string(run)?);
    }
    println!(
        "{}",
        serde_json::to_string(&golem::rerun::summarize(&runs))?
    );
    Ok(())
}
pub fn agent_cmd(cmd: AgentCmd) -> anyhow::Result<()> {
    match cmd {
        AgentCmd::Check {
            dir,
            online,
            offline: _,
            models,
            verify,
            variant,
            require_lock,
        } => {
            let names: Vec<_> = models.iter().map(String::as_str).collect();
            let agent = Arc::new(
                Agent::load(&dir, &names)
                    .map_err(|e| anyhow::anyhow!("{}", report::errors_text(&e)))?,
            );
            let server_errs = if online {
                Some(agent.check_servers(&mcp::discover(agent.clone())?))
            } else {
                None
            };
            print!("{}", report::check_text(&agent, server_errs.as_deref()));
            let lock_path = dir.join(golem::agent::prompt_lock::LOCK_FILE_NAME);
            if lock_path.exists() || require_lock || variant.is_some() {
                match golem::agent::prompt_lock::verify_lock(&dir, &agent, variant.as_deref()) {
                    Ok(()) => println!("prompt.lock: matches"),
                    Err(errs) => {
                        print!("{}", report::errors_text(&errs));
                        anyhow::bail!("check failed");
                    }
                }
            }
            if let Some(want) = verify {
                let built = agent.bundle().hash().hex();
                if want == built {
                    println!("verify: matches");
                } else {
                    println!("verify: differs (built {built})");
                    anyhow::bail!("check failed");
                }
            }
            if server_errs.is_some_and(|e| !e.is_empty()) {
                anyhow::bail!("check failed");
            }
            Ok(())
        }
        AgentCmd::Prompt {
            dir,
            inspect,
            render,
            variant,
            bless,
            diff,
        } => {
            let agent = load(&dir)?;
            ensure!(
                u8::from(inspect) + u8::from(render) + u8::from(bless) + u8::from(diff) <= 1,
                "choose one prompt action"
            );
            ensure!(variant.is_none() || render, "--variant requires --render");
            if bless {
                let path = golem::agent::prompt_lock::write_lock(&dir, &agent)
                    .map_err(anyhow::Error::msg)?;
                println!("wrote {}", path.display());
                return Ok(());
            }
            if diff {
                match golem::agent::prompt_lock::diff_lock(&dir, &agent)
                    .map_err(anyhow::Error::msg)?
                {
                    None => {
                        println!("prompt.lock: up to date");
                        return Ok(());
                    }
                    Some(text) => {
                        println!("prompt.lock differs\n{text}");
                        anyhow::bail!("prompt.lock differs");
                    }
                }
            }
            if render {
                let name = variant.as_deref().unwrap_or("default");
                let Some(v) = agent.prompt_variant(name) else {
                    let known: Vec<&str> = agent
                        .prompt_variants()
                        .iter()
                        .map(|v| v.name.as_str())
                        .collect();
                    anyhow::bail!(
                        "unknown variant \"{name}\" (declared: {})",
                        known.join(", ")
                    );
                };
                print!("{}", v.frozen.render());
                return Ok(());
            }
            print!("{}", golem::agent::prompt_lock::inspect_text(&agent));
            Ok(())
        }
        AgentCmd::Tools { dir } => {
            let agent = load(&dir)?;
            let bridge = mcp::discover(agent.clone())?;
            print!(
                "{}",
                report::tools_text(&agent, &agent.server_tools(&bridge))
            );
            Ok(())
        }
        AgentCmd::Stats {
            dir,
            database,
            tenant,
            subject,
            session,
        } => {
            let agent = load(&dir)?;
            let Some(policy) = agent.tool_search() else {
                anyhow::bail!(
                    "{} has no [hands.search]; there is no tool search to count",
                    dir.display()
                );
            };
            let journal = open(&database)?;
            let Some(stats) =
                golem::agent_stats::load(&journal, key(tenant, subject, session), policy)?
            else {
                anyhow::bail!("the journal has no session {tenant}/{subject}/{session}");
            };
            print!("{}", golem::agent_stats::render(&stats));
            Ok(())
        }
        AgentCmd::Schema { dir } => {
            std::fs::create_dir_all(&dir)?;
            for (name, text) in golem::agent::editor_schemas() {
                std::fs::write(dir.join(name), text)?;
            }
            Ok(())
        }
    }
}

#[derive(Subcommand)]
pub enum McpCmd {
    /// Discover servers and list available tool schemas
    Status { dir: PathBuf },
    /// Call a held, read-only tool using a JSON argument object
    Call {
        dir: PathBuf,
        tool: String,
        #[arg(default_value = "{}")]
        args: String,
    },
}

pub fn mcp_cmd(cmd: McpCmd) -> anyhow::Result<()> {
    let dir = match &cmd {
        McpCmd::Status { dir } | McpCmd::Call { dir, .. } => dir,
    };
    let agent = load(dir)?;
    let bridge = mcp::discover(agent.clone())?;
    let result = match cmd {
        McpCmd::Status { .. } => mcp::probe_status(&bridge),
        McpCmd::Call { tool, args, .. } => {
            ensure!(
                agent.tools().contains(&tool),
                "tool is not held by this agent"
            );
            let args: serde_json::Value = serde_json::from_str(&args)?;
            ensure!(args.is_object(), "expected a JSON argument object");
            mcp::probe_call(&bridge, &tool, args, None)?
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    if matches!(
        result.get("outcome").and_then(|o| o.as_str()),
        Some("Failed" | "Conflict")
    ) {
        anyhow::bail!("tool call failed")
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct Database {
    #[arg(long, default_value = "sqlite:golem.db")]
    database: String,
    #[arg(long, default_value_t = 1)]
    tenant: u128,
    #[arg(long, default_value_t = 1)]
    subject: u128,
}
#[derive(Subcommand)]
pub enum SessionCmd {
    /// List session IDs for one tenant and subject
    List(Database),
    /// Replay the saved conversation as JSON lines, without executing tools
    Replay {
        id: u128,
        #[command(flatten)]
        db: Database,
    },
    /// Show the sequence of decisions, conversation, and final state
    Explain {
        id: u128,
        #[command(flatten)]
        db: Database,
    },
    /// Start a child from the last rest point at or before --at
    Fork {
        id: u128,
        child: u128,
        #[arg(long,default_value_t=u64::MAX)]
        at: u64,
        #[command(flatten)]
        db: Database,
    },
}
pub fn session_cmd(cmd: SessionCmd) -> anyhow::Result<()> {
    let db = match &cmd {
        SessionCmd::List(d)
        | SessionCmd::Replay { db: d, .. }
        | SessionCmd::Explain { db: d, .. }
        | SessionCmd::Fork { db: d, .. } => d,
    };
    let journal = open(&db.database)?;
    let session = |n| key(db.tenant, db.subject, n);
    match cmd {
        SessionCmd::List(_) => {
            for k in journal.list_keys()? {
                if k == session(k.session.raw()) {
                    println!("{}", k.session.raw())
                }
            }
        }
        SessionCmd::Fork { id, child, at, .. } => {
            let fork =
                golem::runtime::fork(&journal, session(id), Seq::from_raw(at), session(child))?;
            println!("Forked {id} at {} into {child}", fork.at_seq.raw());
        }
        SessionCmd::Replay { id, .. } | SessionCmd::Explain { id, .. } => {
            let key = session(id);
            let rows = journal.load(key)?;
            ensure!(!rows.is_empty(), "session {id} not found");
            let explain = matches!(cmd, SessionCmd::Explain { .. });
            let page = project(
                &rows,
                Window::Tail { turns: rows.len() },
                Disclosure {
                    content: Class::CustomerContent,
                    ..Default::default()
                },
            );
            if explain {
                let state = golem::runtime::replay(
                    &journal,
                    key,
                    golem::reducer::State::new(key, u32::MAX, u32::MAX),
                )?;
                for row in &rows {
                    if let DecodedEvent::Known(e) = row {
                        println!("{} {}", e.seq.raw(), e.body.kind_name());
                    }
                }
                println!("Phase {:?}, counters {:?}", state.phase, state.counters);
            }
            for frame in page.frames {
                if explain {
                    match frame.frame {
                        ServerFrame::Token { text } => println!("Assistant: {text}"),
                        ServerFrame::UserMessage { text, .. } => println!("User: {text}"),
                        ServerFrame::Terminal { disposition, .. } => {
                            println!("Terminal: {disposition:?}")
                        }
                        other => println!("{}", serde_json::to_string(&other)?),
                    }
                } else {
                    println!("{}", serde_json::to_string(&frame)?);
                }
            }
        }
    }
    Ok(())
}

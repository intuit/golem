#![forbid(unsafe_code)]

mod commands;
mod host;
use commands::{AgentCmd, McpCmd, RerunArgs, SessionCmd};
use std::net::SocketAddr;
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use golem::identity::{Principal, PrincipalKind, StaticIdentity};
use golem::journal::MemoryJournal;
use golem::model::{ModelEvent, ScriptedModel};
use golem::session::tools::Tools;
use golem::types::{SubjectId, TenantId};
use golem::{server, transport_ws};

#[derive(Parser)]
#[command(version, about = "Run and inspect durable agent sessions")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check agent configuration, prompts and available tools.
    #[command(subcommand)]
    Agent(AgentCmd),
    /// Create a minimal agent in a new directory
    Init { dir: PathBuf },
    /// Send one message to an agent, resuming its local session
    Run {
        #[arg(long)]
        agent: PathBuf,
        #[arg(long, default_value = "sqlite:golem.db")]
        database: String,
        #[arg(long, default_value_t = 1)]
        session: u128,
        message: String,
    },
    /// Serve a single principal on loopback with GOLEM_TOKEN
    Serve {
        #[arg(long)]
        agent: PathBuf,
        #[arg(long, default_value = "sqlite:golem.db")]
        database: String,
        #[arg(long, default_value = "127.0.0.1:8788")]
        bind: SocketAddr,
    },
    /// Inspect or fork sessions in a local journal
    #[command(subcommand)]
    Session(SessionCmd),
    /// Inspect an agent's MCP servers and call read-only tools
    #[command(subcommand)]
    Mcp(McpCmd),
    /// Compare runs of the same message on fresh session forks
    Rerun(RerunArgs),
    /// Serve a loopback-only demo with a fixed identity and in-memory journal.
    Demo {
        #[arg(long, default_value = "127.0.0.1:8788")]
        bind: SocketAddr,
    },
}

#[tokio::main(worker_threads = 2)]
async fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Init { dir } => commands::init(dir),
        Command::Agent(cmd) => {
            tokio::task::spawn_blocking(move || commands::agent_cmd(cmd)).await?
        }
        Command::Session(cmd) => commands::session_cmd(cmd),
        Command::Mcp(cmd) => tokio::task::spawn_blocking(move || commands::mcp_cmd(cmd)).await?,
        Command::Rerun(args) => commands::rerun_cmd(args).await,
        Command::Run {
            agent,
            database,
            session,
            message,
        } => host::run(agent, database, session, message).await,
        Command::Serve {
            agent,
            database,
            bind,
        } => host::serve(agent, database, bind).await,
        Command::Demo { bind } => demo(bind).await,
    }
}

// Use the same defaults as applications that flatten ServeArgs into their CLI.
#[derive(Parser)]
struct Defaults {
    #[command(flatten)]
    args: server::ServeArgs,
}

async fn demo(bind: SocketAddr) -> anyhow::Result<()> {
    anyhow::ensure!(
        bind.ip().is_loopback(),
        "the demo requires a loopback address"
    );
    let mut tuning = Defaults::parse_from(["demo"]).args.tuning()?;
    tuning.transport.bind = bind;
    let sessions = server::sessions_keyed(
        MemoryJournal::new(),
        tuning.session,
        "Reply with a greeting.".into(),
        |_| Tools::new(),
        |_, _| ScriptedModel {
            events: vec![
                ModelEvent::Text {
                    text: "Hello from Golem!".into(),
                },
                ModelEvent::End,
            ],
        },
    );
    let identity = StaticIdentity {
        principal: Principal {
            kind: PrincipalKind::User,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(1),
        },
    };
    let (router, _) =
        transport_ws::router(tuning.transport, transport_ws::Deps { identity, sessions });
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let addr = listener.local_addr()?;
    println!("Local demo on ws://{addr}/v1/sessions/1/ws (any nonempty bearer token)");
    transport_ws::serve_with_shutdown(listener, transport_ws::with_probes(router), shutdown()?)
        .await
}

#[cfg(unix)]
fn shutdown() -> std::io::Result<impl std::future::Future<Output = ()>> {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    Ok(async move {
        tokio::select! {
            _ = term.recv() => {},
            _ = interrupt.recv() => {},
        }
    })
}

#[cfg(not(unix))]
fn shutdown() -> std::io::Result<impl std::future::Future<Output = ()>> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
    })
}

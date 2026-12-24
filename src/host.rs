//! Composition shared by local turns and authenticated WebSocket sessions.
use crate::commands::{key, load};
use anyhow::{ensure, Context};
use clap::Parser;
use golem::{
    agent::{prompt_lock, report, Base},
    identity::{IdentityError, IdentityPort, Principal, PrincipalKind},
    mcp,
    protocol::{ClientFrame, ServerFrame},
    provider::{HttpModel, Provider},
    server,
    session::{
        self,
        models::{Models, SharedModel},
        tools::Tools,
    },
    transport_ws,
    types::*,
};
use golem_journal_sqlite::SqliteJournal;
use sha2::{Digest, Sha256};
use std::{env, net::SocketAddr, path::PathBuf, sync::Arc};
use subtle::ConstantTimeEq;

#[derive(Clone)]
struct Token([u8; 32]);

impl Token {
    fn load() -> anyhow::Result<Self> {
        let token = env::var("GOLEM_TOKEN")
            .context("set GOLEM_TOKEN to a random bearer token of at least 32 characters")?;
        ensure!(
            token.len() >= 32 && token.bytes().all(|b| b.is_ascii_graphic()),
            "GOLEM_TOKEN must have at least 32 printable ASCII characters and no whitespace"
        );
        Ok(Self(Sha256::digest(token.as_bytes()).into()))
    }
}

impl IdentityPort for Token {
    fn resolve(&self, token: &str) -> Result<Principal, IdentityError> {
        if !bool::from(self.0.ct_eq(&Sha256::digest(token.as_bytes()))) {
            return Err(IdentityError::Unauthenticated);
        }
        Ok(Principal {
            kind: PrincipalKind::User,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(1),
        })
    }
}

fn models() -> anyhow::Result<Models> {
    let name = env::var("GOLEM_MODEL").context("set GOLEM_MODEL to the model ID")?;
    let (provider, base, key) = match env::var("GOLEM_PROVIDER").as_deref().unwrap_or("openai") {
        "openai" => (
            Provider::OpenAi,
            "https://api.openai.com/v1",
            "OPENAI_API_KEY",
        ),
        "anthropic" => (
            Provider::Anthropic,
            "https://api.anthropic.com/v1",
            "ANTHROPIC_API_KEY",
        ),
        _ => anyhow::bail!("GOLEM_PROVIDER must be openai or anthropic"),
    };
    let (url, secret) = if let Ok(url) = env::var("GOLEM_BASE_URL") {
        // A custom endpoint never inherits credentials for a different provider.
        (url, env::var("GOLEM_API_KEY").ok())
    } else {
        (
            base.to_owned(),
            Some(
                env::var("GOLEM_API_KEY")
                    .or_else(|_| env::var(key))
                    .context("set GOLEM_API_KEY")?,
            ),
        )
    };
    if secret.as_deref().is_some_and(|k| k.trim().is_empty()) {
        anyhow::bail!("the model API key is empty");
    }
    let mut models = Models::new("default");
    let fast = env::var("GOLEM_FAST_MODEL").unwrap_or_else(|_| name.clone());
    for (alias, id) in [("default", name), ("fast", fast)] {
        let model = HttpModel::new(provider, &url, &id, secret.clone(), vec![])?;
        models.add(alias, move |tools| {
            Arc::new(model.with_tools(tools)) as SharedModel
        });
    }
    Ok(models)
}

type Sessions = transport_ws::Sessions<SharedModel, SqliteJournal>;

fn prepare(
    dir: PathBuf,
    database: String,
    tuning: server::SessionTuning,
) -> anyhow::Result<(SqliteJournal, Sessions)> {
    let agent = load(&dir)?;
    if dir.join(prompt_lock::LOCK_FILE_NAME).try_exists()? {
        prompt_lock::verify_lock(&dir, &agent, None)
            .map_err(|errors| anyhow::anyhow!("{}", report::errors_text(&errors)))?;
    }
    let models = models()?;
    let bridge = mcp::discover(agent.clone())?;
    let errors = agent.check_servers(&bridge);
    ensure!(errors.is_empty(), "{}", report::errors_text(&errors));
    let mut tools = Tools::new();
    mcp::register(&mut tools, &bridge)?;
    let run_code = match env::var("GOLEM_RUN_CODE").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(env::VarError::NotPresent) => false,
        _ => anyhow::bail!("GOLEM_RUN_CODE must be 0 or 1"),
    };
    if run_code {
        #[cfg(not(feature = "wasm"))]
        anyhow::bail!("GOLEM_RUN_CODE requires a build with --features wasm");
        #[cfg(feature = "wasm")]
        golem::script::load().context("build the Python guest with scripts/build-guest.sh")?;
    }
    let journal = SqliteJournal::open(&database)?;
    let store = journal.clone();
    let build = move |key: SessionKey| {
        let config = agent.config(
            &tools,
            &models,
            Base {
                key,
                journal: store.clone(),
                scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
                queue_deadline: tuning.queue_deadline,
                replay_turns: tuning.replay_turns,
                disclose: tuning.disclose,
                memory: Default::default(),
                trace: Default::default(),
            },
        )?;
        #[cfg(feature = "wasm")]
        if run_code {
            let mut config = config;
            golem::script::register(&mut config.tools).map_err(|e| e.to_string())?;
            config.model = models.get(agent.model(), config.tools.specs())?;
            return Ok::<_, String>(config);
        }
        Ok::<_, String>(config)
    };
    // All fallible registration depends on the immutable bundle, model and tool
    // tables. Validate them before accepting the first connection.
    build(key(1, 1, 1)).map_err(anyhow::Error::msg)?;
    Ok((
        journal,
        Arc::new(move |key| build(key).expect("prevalidated agent configuration")),
    ))
}

pub async fn serve(agent: PathBuf, database: String, bind: SocketAddr) -> anyhow::Result<()> {
    ensure!(
        bind.ip().is_loopback(),
        "the single-user server requires a loopback address"
    );
    let token = Token::load()?;
    let mut tuning = crate::Defaults::parse_from(["serve"]).args.tuning()?;
    tuning.transport.bind = bind;
    let (journal, sessions) =
        tokio::task::spawn_blocking(move || prepare(agent, database, tuning.session)).await??;
    let (router, registry) = transport_ws::router(
        tuning.transport,
        transport_ws::Deps {
            identity: token.clone(),
            sessions,
        },
    );
    let router = router.merge(transport_ws::fork::router(token, journal, registry));
    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!(
        "Listening on ws://{}/v1/sessions/{{id}}/ws",
        listener.local_addr()?
    );
    transport_ws::serve_with_shutdown(
        listener,
        transport_ws::with_probes(router),
        crate::shutdown()?,
    )
    .await
}

pub async fn run(
    agent: PathBuf,
    database: String,
    id: u128,
    message: String,
) -> anyhow::Result<()> {
    ensure!(!message.trim().is_empty(), "provide a nonempty message");
    let tuning = crate::Defaults::parse_from(["run"]).args.tuning()?.session;
    let (_, sessions) =
        tokio::task::spawn_blocking(move || prepare(agent, database, tuning)).await??;
    let (handle, mut rx) = session::spawn(sessions(key(1, 1, id)))?;
    let client_id = ClientMsgId::from_raw(uuid::Uuid::new_v4().as_u128());
    handle
        .frame(ClientFrame::Message {
            text: message,
            interrupt: false,
            client_msg_id: client_id,
            attachments: vec![],
        })
        .await?;
    let mut current = false;
    while let Some(event) = rx.recv().await {
        match event.frame {
            ServerFrame::UserMessage { client_msg_id, .. } if client_msg_id == client_id => {
                current = true
            }
            ServerFrame::Error { message, .. } => anyhow::bail!("{message}"),
            ServerFrame::Token { text } if current => print!("{text}"),
            ServerFrame::ApprovalRequired { .. } => {
                anyhow::bail!("approval pending, connect to this session with golem serve")
            }
            ServerFrame::Terminal { disposition, .. } if current => {
                println!();
                ensure!(
                    matches!(disposition, Terminal::Achieved),
                    "session stopped: {disposition:?}"
                );
                return Ok(());
            }
            _ => {}
        }
    }
    anyhow::bail!("session closed before completion")
}

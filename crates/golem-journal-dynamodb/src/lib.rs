//! `JournalPort` over DynamoDB, with S3 holding what an item cannot.
//!
//! Held to the same [`conformance`](golem_core::journal::conformance) claims
//! as the SQLite and Postgres adapters. Like the Postgres one it owns a small
//! runtime: the port is synchronous, the AWS SDK is not, and callers reach the
//! journal from inside tokio runtimes of their own, where blocking on another
//! runtime panics.
//!
//! # Layout
//!
//! One table with a string partition key [`PARTITION_KEY`] and a string sort
//! key [`SORT_KEY`], and no secondary indexes. Ids are 32 lowercase hex
//! digits.
//!
//! | `pk` | `sk` | holds |
//! |---|---|---|
//! | `s#<tenant>#<subject>#<session>` | `h` | the session head: the `last` sequence number, and the `fence` that claimed it |
//! | same | `e#<seq, 20 digits>` | one event: its `kind`, and its `body` or the S3 key of the body in `s3` |
//! | same | `m#<client_msg_id>` | the `seq` an input id landed at |
//! | same | `p` | the fork parent's `pk`, and the sequence the fork was taken `at`; the head is written with it, at `at` |
//! | `d` | `<event_id>` | an unacknowledged terminal: its `session` and `seq` |
//! | `r#<subject>` | `<digest>` | a sensitive payload: its `bytes`, or its S3 key in `s3` |
//! | `r#<subject>` | `shred` | the subject was shredded |
//! | `meta` | `segment` | the fork segment counter |
//!
//! # Writes
//!
//! There is no lock to take, so every write to a session is one
//! `TransactWriteItems` conditioned on the head as it was read: the head moves
//! from `last` n to n+1 only if it is still at n and carries the writer's
//! fence or none, and the event, the input id and the delivery obligation are
//! written with it or not at all. A writer that loses the race reads the head
//! again; one whose fence lost the claim gets [`JournalError::StaleFence`].
//!
//! # Size
//!
//! An item may not exceed 400 KB. A body or payload over [`INLINE_MAX`] is
//! written to S3 first, under a key derived from its digest, and the item
//! records the key. Nothing is refused for its size.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::sync::{mpsc, Arc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aws_config::timeout::TimeoutConfig;
use aws_config::{BehaviorVersion, Region};
use aws_sdk_dynamodb::error::{BuildError, DisplayErrorContext};
use aws_sdk_dynamodb::operation::transact_write_items::TransactWriteItemsError;
use aws_sdk_dynamodb::primitives::Blob;
use aws_sdk_dynamodb::types::{
    AttributeValue, ConditionCheck, DeleteRequest, Get, Put, ReturnValue, TransactGetItem,
    TransactWriteItem, Update, WriteRequest,
};
use aws_sdk_s3::primitives::ByteStream;
use aws_smithy_http_client::tls;
use golem_core::journal::{CheckpointLoad, CowHandle, FencedWriter, JournalError, JournalPort};
use golem_core::types::*;
use tokio::runtime::Runtime;

/// The table's partition key attribute, a string.
pub const PARTITION_KEY: &str = "pk";

/// The table's sort key attribute, a string.
pub const SORT_KEY: &str = "sk";

/// The largest body or payload kept in the item itself; anything bigger goes
/// to S3. Under DynamoDB's 400 KB item limit with room for the key and the
/// other attributes.
pub const INLINE_MAX: usize = 350 * 1024;

/// How long one journal call may take. The caller's thread is blocked for all
/// of it, so an unreachable service has to become an error rather than a hang.
const TIMEOUT: Duration = Duration::from_secs(15);

/// How long one AWS operation may take, its retries included. Inside
/// [`TIMEOUT`] so an unreachable service is reported as the SDK's error rather
/// than as a call that timed out.
const OPERATION_TIMEOUT: Duration = Duration::from_secs(10);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Write attempts on one session before giving up. Each lost attempt means
/// another writer's append landed, so running out takes sustained contention
/// on a single session, which one session actor per session does not produce.
const ATTEMPTS: u32 = 64;

const HEAD: &str = "h";
const PREFIX: &str = "p";
const DELIVERY_PK: &str = "d";
const SHRED: &str = "shred";
const META_PK: &str = "meta";
const SEGMENT_SK: &str = "segment";

/// Durable journal backed by DynamoDB and S3, safe to share between replicas.
///
/// Complete: enforces the write fence, assigns sequence numbers, deduplicates
/// input by `client_msg_id`, supports fork and export, and shredding deletes
/// the stored bytes rather than only hiding them. All clones share one pair of
/// clients.
#[derive(Clone)]
pub struct DynamoJournal {
    inner: Arc<Inner>,
}

// Field order is drop order: the clients go while their runtime still runs.
struct Inner {
    store: Store,
    bridge: Bridge,
}

/// The journal's private runtime.
struct Bridge(Option<Runtime>);

impl Bridge {
    fn new() -> Result<Self, JournalError> {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("golem-journal-ddb")
            .enable_all()
            .build()
            .map(|rt| Self(Some(rt)))
            .map_err(|e| JournalError::Backend(format!("dynamodb journal runtime: {e}")))
    }

    /// Run `fut` on this runtime and block the calling thread until it ends.
    fn run<T: Send + 'static>(
        &self,
        fut: impl Future<Output = Result<T, JournalError>> + Send + 'static,
    ) -> Result<T, JournalError> {
        let Some(rt) = &self.0 else {
            return Err(JournalError::Unavailable("dynamodb journal is shut down"));
        };
        let (tx, rx) = mpsc::sync_channel(1);
        rt.spawn(async move {
            let out = tokio::time::timeout(TIMEOUT, fut)
                .await
                .unwrap_or(Err(JournalError::Unavailable("dynamodb journal timed out")));
            let _ = tx.send(out);
        });
        rx.recv().unwrap_or(Err(JournalError::Unavailable(
            "dynamodb journal runtime stopped",
        )))
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // `Runtime`'s own drop waits for its workers, which panics on a thread
        // that is driving async code — and a journal is routinely dropped from
        // one.
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

/// What a `dynamodb://` DSN names.
#[derive(Debug, PartialEq)]
struct Target {
    table: String,
    bucket: String,
    region: Option<String>,
    endpoint: Option<String>,
    s3_endpoint: Option<String>,
}

impl Target {
    /// `dynamodb://<table>?bucket=<bucket>[&region=…][&endpoint=…][&s3_endpoint=…]`.
    ///
    /// `endpoint` points both services somewhere other than AWS, for DynamoDB
    /// Local or LocalStack; `s3_endpoint` overrides it for S3 alone. An
    /// unknown parameter is refused rather than ignored, so a misspelling
    /// cannot quietly send writes to the real service.
    fn parse(url: &str) -> Result<Self, JournalError> {
        let Some(rest) = url.trim().strip_prefix("dynamodb://") else {
            return Err(JournalError::Unavailable("not a dynamodb dsn"));
        };
        let (table, query) = rest.split_once('?').unwrap_or((rest, ""));
        let dsn = |why: &str| JournalError::Backend(format!("dynamodb dsn: {why}"));
        if table.is_empty() {
            return Err(dsn("no table"));
        }
        let (mut bucket, mut region, mut endpoint, mut s3_endpoint) = (None, None, None, None);
        for pair in query.split('&').filter(|p| !p.is_empty()) {
            let Some((name, value)) = pair.split_once('=') else {
                return Err(dsn(&format!("{pair} has no value")));
            };
            let slot = match name {
                "bucket" => &mut bucket,
                "region" => &mut region,
                "endpoint" => &mut endpoint,
                "s3_endpoint" => &mut s3_endpoint,
                other => return Err(dsn(&format!("unknown parameter {other}"))),
            };
            *slot = Some(value.to_string());
        }
        Ok(Self {
            table: table.to_string(),
            bucket: bucket.ok_or_else(|| dsn("bucket is required"))?,
            region,
            endpoint,
            s3_endpoint,
        })
    }
}

/// The two clients and where they point. Cheap to clone: the clients are
/// handles.
#[derive(Clone)]
struct Store {
    ddb: aws_sdk_dynamodb::Client,
    s3: aws_sdk_s3::Client,
    table: String,
    bucket: String,
}

impl DynamoJournal {
    /// Connect, and check that the table and the bucket exist.
    ///
    /// Takes `dynamodb://<table>?bucket=<bucket>`, optionally with `region`,
    /// `endpoint` and `s3_endpoint`. Credentials come from the SDK's default
    /// chain, which includes EKS Pod Identity. The table is not created here:
    /// its key schema is [`PARTITION_KEY`] and [`SORT_KEY`], both strings.
    ///
    /// # Errors
    ///
    /// [`JournalError::Unavailable`] for a DSN that is not `dynamodb://`, and
    /// [`JournalError::Backend`] for a malformed one or if the table or bucket
    /// cannot be reached.
    pub fn open(url: &str) -> Result<Self, JournalError> {
        let target = Target::parse(url)?;
        let bridge = Bridge::new()?;
        let store = bridge.run(async move {
            let store = connect(target).await;
            store
                .ddb
                .describe_table()
                .table_name(&store.table)
                .send()
                .await
                .map_err(aws)?;
            store
                .s3
                .head_bucket()
                .bucket(&store.bucket)
                .send()
                .await
                .map_err(aws)?;
            Ok(store)
        })?;
        Ok(Self {
            inner: Arc::new(Inner { store, bridge }),
        })
    }

    fn run<T: Send + 'static, F>(&self, op: impl FnOnce(Store) -> F) -> Result<T, JournalError>
    where
        F: Future<Output = Result<T, JournalError>> + Send + 'static,
    {
        self.inner.bridge.run(op(self.inner.store.clone()))
    }
}

/// Open a DynamoDB-backed journal.
///
/// # Errors
///
/// See [`DynamoJournal::open`].
pub fn open(url: &str) -> Result<DynamoJournal, JournalError> {
    DynamoJournal::open(url)
}

/// Whether S3 needs path-style addressing: emulators answer on one host, not
/// a host per bucket. An endpoint from the DSN or from `AWS_ENDPOINT_URL`
/// (the SDK config's) both mean an emulator.
fn path_style(dsn_endpoint: Option<&str>, sdk_endpoint: Option<&str>) -> bool {
    dsn_endpoint.or(sdk_endpoint).is_some()
}

async fn connect(target: Target) -> Store {
    // ring rather than the SDK's default aws-lc: the workspace already builds
    // ring, and aws-lc is a C build of its own.
    let http = aws_smithy_http_client::Builder::new()
        .tls_provider(tls::Provider::Rustls(
            tls::rustls_provider::CryptoMode::Ring,
        ))
        .build_https();
    let mut loader = aws_config::defaults(BehaviorVersion::latest())
        .http_client(http)
        .timeout_config(
            TimeoutConfig::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .operation_timeout(OPERATION_TIMEOUT)
                .build(),
        );
    if let Some(region) = target.region {
        loader = loader.region(Region::new(region));
    }
    let sdk = loader.load().await;
    let mut ddb = aws_sdk_dynamodb::config::Builder::from(&sdk);
    if let Some(endpoint) = &target.endpoint {
        ddb = ddb.endpoint_url(endpoint);
    }
    let mut s3 = aws_sdk_s3::config::Builder::from(&sdk);
    let s3_endpoint = target.s3_endpoint.as_ref().or(target.endpoint.as_ref());
    if let Some(endpoint) = s3_endpoint {
        s3 = s3.endpoint_url(endpoint);
    }
    if path_style(s3_endpoint.map(String::as_str), sdk.endpoint_url()) {
        s3 = s3.force_path_style(true);
    }
    Store {
        ddb: aws_sdk_dynamodb::Client::from_conf(ddb.build()),
        s3: aws_sdk_s3::Client::from_conf(s3.build()),
        table: target.table,
        bucket: target.bucket,
    }
}

fn aws(e: impl std::error::Error) -> JournalError {
    JournalError::Backend(DisplayErrorContext(&e).to_string())
}

fn build(e: BuildError) -> JournalError {
    JournalError::Backend(format!("dynamodb request: {e}"))
}

type Item = HashMap<String, AttributeValue>;

fn hex(v: u128) -> String {
    format!("{v:032x}")
}

fn from_hex(s: &str) -> Result<u128, JournalError> {
    u128::from_str_radix(s, 16)
        .map_err(|e| JournalError::Backend(format!("a stored id {s:?}: {e}")))
}

fn session_pk(key: SessionKey) -> String {
    format!(
        "s#{}#{}#{}",
        hex(key.tenant.raw()),
        hex(key.subject.raw()),
        hex(key.session.raw())
    )
}

fn parse_session_pk(pk: &str) -> Result<SessionKey, JournalError> {
    let parts: Vec<&str> = pk
        .strip_prefix("s#")
        .unwrap_or_default()
        .split('#')
        .collect();
    let [tenant, subject, session] = parts.as_slice() else {
        return Err(JournalError::Backend(format!(
            "a stored session key {pk:?}"
        )));
    };
    Ok(SessionKey::new(
        TenantId::from_raw(from_hex(tenant)?),
        SubjectId::from_raw(from_hex(subject)?),
        SessionId::from_raw(from_hex(session)?),
    ))
}

fn event_sk(seq: u64) -> String {
    format!("e#{seq:020}")
}

fn msg_sk(id: ClientMsgId) -> String {
    format!("m#{}", hex(id.raw()))
}

fn ref_pk(subject: SubjectId) -> String {
    format!("r#{}", hex(subject.raw()))
}

fn s(v: impl Into<String>) -> AttributeValue {
    AttributeValue::S(v.into())
}

fn n(v: u64) -> AttributeValue {
    AttributeValue::N(v.to_string())
}

fn key(pk: impl Into<String>, sk: impl Into<String>) -> Item {
    HashMap::from([
        (PARTITION_KEY.to_string(), s(pk)),
        (SORT_KEY.to_string(), s(sk)),
    ])
}

fn text<'a>(item: &'a Item, name: &str) -> Option<&'a str> {
    item.get(name)
        .and_then(|v| v.as_s().ok())
        .map(String::as_str)
}

fn number(item: &Item, name: &str) -> Result<Option<u64>, JournalError> {
    match item.get(name) {
        None => Ok(None),
        Some(AttributeValue::N(v)) => v
            .parse()
            .map(Some)
            .map_err(|e| JournalError::Backend(format!("stored {name} {v:?}: {e}"))),
        Some(_) => Err(JournalError::Backend(format!(
            "stored {name} is not a number"
        ))),
    }
}

fn encode(ev: &JournalEvent) -> Result<String, JournalError> {
    serde_json::to_string(ev).map_err(|e| JournalError::Backend(e.to_string()))
}

fn decode_row(body: &str, seq: u64, kind: &str) -> DecodedEvent {
    match serde_json::from_str::<JournalEvent>(body) {
        Ok(event) => DecodedEvent::Known(event),
        Err(_) => DecodedEvent::Unknown {
            kind: kind.to_string(),
            seq: Seq::from_raw(seq),
        },
    }
}

/// A short pause before retrying a lost write, spread so two writers that
/// collided do not collide again in step.
async fn back_off(attempt: u32) {
    let spread = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() % 4 + 1)
        .unwrap_or(1);
    let ms = u64::from(attempt.min(8) * spread);
    tokio::time::sleep(Duration::from_millis(ms)).await;
}

/// The head of a session as it was read: what the next write is conditioned
/// on.
struct Head {
    exists: bool,
    last: u64,
    fence: Option<u64>,
}

/// How a transaction ended, when it did not fail outright.
#[derive(PartialEq)]
enum Tx {
    Done,
    /// A condition did not hold: the state it was written against moved.
    Refused,
    /// Another transaction held one of the items. Nothing was decided.
    Raced,
}

impl Store {
    fn put(&self, item: Item, only_new: bool) -> Result<TransactWriteItem, JournalError> {
        let mut p = Put::builder().table_name(&self.table).set_item(Some(item));
        if only_new {
            p = p
                .condition_expression("attribute_not_exists(#pk)")
                .expression_attribute_names("#pk", PARTITION_KEY);
        }
        Ok(TransactWriteItem::builder()
            .put(p.build().map_err(build)?)
            .build())
    }

    async fn get(&self, pk: &str, sk: &str) -> Result<Option<Item>, JournalError> {
        Ok(self
            .ddb
            .get_item()
            .table_name(&self.table)
            .set_key(Some(key(pk, sk)))
            .consistent_read(true)
            .send()
            .await
            .map_err(aws)?
            .item)
    }

    /// Every item in `pk`, or those with a sort key in `between`, in sort key
    /// order.
    async fn query(
        &self,
        pk: &str,
        between: Option<(String, String)>,
    ) -> Result<Vec<Item>, JournalError> {
        let mut out = Vec::new();
        let mut start = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table)
                .consistent_read(true)
                .expression_attribute_names("#pk", PARTITION_KEY)
                .expression_attribute_values(":pk", s(pk));
            q = match &between {
                Some((lo, hi)) => q
                    .key_condition_expression("#pk = :pk AND #sk BETWEEN :lo AND :hi")
                    .expression_attribute_names("#sk", SORT_KEY)
                    .expression_attribute_values(":lo", s(lo))
                    .expression_attribute_values(":hi", s(hi)),
                None => q.key_condition_expression("#pk = :pk"),
            };
            let page = q.set_exclusive_start_key(start).send().await.map_err(aws)?;
            out.extend(page.items.unwrap_or_default());
            match page.last_evaluated_key {
                Some(k) if !k.is_empty() => start = Some(k),
                _ => return Ok(out),
            }
        }
    }

    async fn head(&self, pk: &str) -> Result<Head, JournalError> {
        Ok(match self.get(pk, HEAD).await? {
            Some(item) => Head {
                exists: true,
                last: number(&item, "last")?.unwrap_or(0),
                fence: number(&item, "fence")?,
            },
            None => Head {
                exists: false,
                last: 0,
                fence: None,
            },
        })
    }

    /// Move the head from `head.last` to the next sequence number, claiming
    /// it for `fence` if one is given, on condition that nobody else has.
    fn advance(
        &self,
        pk: &str,
        head: &Head,
        fence: Option<u64>,
    ) -> Result<TransactWriteItem, JournalError> {
        let mut u = Update::builder()
            .table_name(&self.table)
            .set_key(Some(key(pk, HEAD)))
            .expression_attribute_names("#l", "last")
            .expression_attribute_values(":seq", n(head.last + 1));
        u = match fence {
            Some(f) => u
                .update_expression("SET #l = :seq, #f = :f")
                .expression_attribute_names("#f", "fence")
                .expression_attribute_values(":f", n(f)),
            None => u.update_expression("SET #l = :seq"),
        };
        u = match (head.exists, fence) {
            (false, _) => u
                .condition_expression("attribute_not_exists(#pk)")
                .expression_attribute_names("#pk", PARTITION_KEY),
            (true, Some(_)) => u
                .condition_expression("#l = :last AND (attribute_not_exists(#f) OR #f = :f)")
                .expression_attribute_values(":last", n(head.last)),
            (true, None) => u
                .condition_expression("#l = :last")
                .expression_attribute_values(":last", n(head.last)),
        };
        Ok(TransactWriteItem::builder()
            .update(u.build().map_err(build)?)
            .build())
    }

    /// The event's row, with its body moved to S3 first if it is too big.
    async fn event_row(
        &self,
        pk: &str,
        event: &JournalEvent,
    ) -> Result<TransactWriteItem, JournalError> {
        let body = encode(event)?;
        let mut item = key(pk, event_sk(event.seq.raw()));
        item.insert("kind".into(), s(event.body.kind_name()));
        if body.len() <= INLINE_MAX {
            item.insert("body".into(), s(body));
        } else {
            // Keyed by digest, not by sequence number: two writers racing for
            // one number would otherwise write the same key, and the loser's
            // body could replace the winner's.
            let k = event.key;
            let object = format!(
                "journal/{}/{}/{}/{}",
                hex(k.tenant.raw()),
                hex(k.subject.raw()),
                hex(k.session.raw()),
                ContentDigest::digest(body.as_bytes()).hex()
            );
            self.upload(&object, body.into_bytes()).await?;
            item.insert("s3".into(), s(object));
        }
        self.put(item, true)
    }

    /// The rows that go with an event: its input id, and the obligation to
    /// deliver a terminal.
    fn companions(
        &self,
        pk: &str,
        event: &JournalEvent,
        msg: Option<ClientMsgId>,
    ) -> Result<Vec<TransactWriteItem>, JournalError> {
        let mut out = Vec::new();
        if let Some(id) = msg {
            let mut item = key(pk, msg_sk(id));
            item.insert("seq".into(), n(event.seq.raw()));
            out.push(self.put(item, true)?);
        }
        if matches!(event.body, EventBody::Terminal { .. }) {
            let mut item = key(DELIVERY_PK, hex(event.event_id.raw()));
            item.insert("session".into(), s(pk));
            item.insert("seq".into(), n(event.seq.raw()));
            out.push(self.put(item, false)?);
        }
        Ok(out)
    }

    async fn transact(&self, items: Vec<TransactWriteItem>) -> Result<Tx, JournalError> {
        match self
            .ddb
            .transact_write_items()
            .set_transact_items(Some(items))
            .send()
            .await
        {
            Ok(_) => Ok(Tx::Done),
            Err(e) => match e.into_service_error() {
                TransactWriteItemsError::TransactionCanceledException(c) => {
                    let codes: Vec<&str> = c
                        .cancellation_reasons()
                        .iter()
                        .filter_map(|r| r.code())
                        .filter(|code| *code != "None")
                        .collect();
                    if codes.contains(&"ConditionalCheckFailed") {
                        Ok(Tx::Refused)
                    } else if !codes.is_empty() && codes.iter().all(|c| *c == "TransactionConflict")
                    {
                        Ok(Tx::Raced)
                    } else {
                        Err(aws(c))
                    }
                }
                other => Err(aws(other)),
            },
        }
    }

    async fn upload(&self, object: &str, bytes: Vec<u8>) -> Result<(), JournalError> {
        self.s3
            .put_object()
            .bucket(&self.bucket)
            .key(object)
            .body(ByteStream::from(bytes))
            .send()
            .await
            .map(drop)
            .map_err(aws)
    }

    async fn download(&self, object: &str) -> Result<Vec<u8>, JournalError> {
        let out = self
            .s3
            .get_object()
            .bucket(&self.bucket)
            .key(object)
            .send()
            .await
            .map_err(aws)?;
        out.body
            .collect()
            .await
            .map(|b| b.into_bytes().to_vec())
            .map_err(aws)
    }

    async fn remove(&self, object: &str) -> Result<(), JournalError> {
        self.s3
            .delete_object()
            .bucket(&self.bucket)
            .key(object)
            .send()
            .await
            .map(drop)
            .map_err(aws)
    }

    async fn body(&self, item: &Item) -> Result<String, JournalError> {
        if let Some(body) = text(item, "body") {
            return Ok(body.to_string());
        }
        let object = text(item, "s3")
            .ok_or_else(|| JournalError::Backend("an event row has no body".into()))?;
        String::from_utf8(self.download(object).await?)
            .map_err(|e| JournalError::Backend(format!("event body {object}: {e}")))
    }

    async fn decode(&self, item: &Item) -> Result<DecodedEvent, JournalError> {
        let sk = text(item, SORT_KEY).unwrap_or_default();
        let seq = sk
            .strip_prefix("e#")
            .and_then(|d| d.parse::<u64>().ok())
            .ok_or_else(|| JournalError::Backend(format!("a stored event key {sk:?}")))?;
        let kind = text(item, "kind").unwrap_or_default();
        Ok(decode_row(&self.body(item).await?, seq, kind))
    }

    /// Each ancestor's events through the point the chain inherits from it,
    /// oldest first, then the session's own.
    async fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        let mut chain = vec![(session_pk(key), u64::MAX)];
        let (mut cur, mut bound) = (session_pk(key), u64::MAX);
        // Stopping at 0 ends every cycle the fork rules allow: one can only
        // close through a session that was empty when forked from, so its edge
        // is at 0. A session repeating above 0 is a cycle written before those
        // rules.
        while bound > 0 {
            let Some(prefix) = self.get(&cur, PREFIX).await? else {
                break;
            };
            let parent = text(&prefix, "parent")
                .ok_or_else(|| JournalError::Backend("a fork row has no parent".into()))?;
            bound = bound.min(number(&prefix, "at")?.unwrap_or(0));
            cur = parent.to_string();
            if bound > 0 && chain.iter().any(|(seen, _)| *seen == cur) {
                return Err(JournalError::Backend("the fork chain loops".into()));
            }
            chain.push((cur.clone(), bound));
        }
        let mut items = Vec::new();
        for (pk, bound) in chain.iter().rev() {
            items.extend(
                self.query(pk, Some((event_sk(0), event_sk(*bound))))
                    .await?,
            );
        }
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            out.push(self.decode(item).await?);
        }
        Ok(out)
    }

    /// The sequence number an input id already landed at, and the body there.
    async fn landed(
        &self,
        pk: &str,
        id: ClientMsgId,
    ) -> Result<Option<(u64, String)>, JournalError> {
        let Some(row) = self.get(pk, &msg_sk(id)).await? else {
            return Ok(None);
        };
        let seq = number(&row, "seq")?
            .ok_or_else(|| JournalError::Backend("an input id row has no seq".into()))?;
        let event = self.get(pk, &event_sk(seq)).await?.ok_or_else(|| {
            JournalError::Backend(format!("input id points at missing seq {seq}"))
        })?;
        Ok(Some((seq, self.body(&event).await?)))
    }
}

impl JournalPort for DynamoJournal {
    fn append(&self, writer: &FencedWriter, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let key = writer.key;
        let fence = writer.fence();
        self.run(|store| async move {
            let pk = session_pk(key);
            for attempt in 0..ATTEMPTS {
                let head = store.head(&pk).await?;
                if head.fence.is_some_and(|f| f != fence.raw()) {
                    return Err(JournalError::StaleFence);
                }
                event.seq = Seq::from_raw(head.last + 1);
                event.fence = Some(fence);
                event.key = key;
                let mut items = vec![
                    store.advance(&pk, &head, Some(fence.raw()))?,
                    store.event_row(&pk, &event).await?,
                ];
                items.extend(store.companions(&pk, &event, None)?);
                if store.transact(items).await? == Tx::Done {
                    return Ok(event.seq);
                }
                back_off(attempt).await;
            }
            Err(JournalError::Unavailable(
                "dynamodb journal: session too contended",
            ))
        })
    }

    fn append_input(&self, mut event: JournalEvent) -> Result<Seq, JournalError> {
        self.run(|store| async move {
            let pk = session_pk(event.key);
            let msg = event.body.client_msg_id();
            for attempt in 0..ATTEMPTS {
                if let Some(id) = msg {
                    if let Some((seq, stored)) = store.landed(&pk, id).await? {
                        // The body, not the row: `event_id` is minted per
                        // attempt and `seq` is assigned here, so comparing
                        // rows would call every retry a conflict.
                        let same = serde_json::from_str::<JournalEvent>(&stored)
                            .map(|prior| prior.body == event.body)
                            .unwrap_or(false);
                        return if same {
                            Ok(Seq::from_raw(seq))
                        } else {
                            Err(JournalError::Conflict(id))
                        };
                    }
                }
                let head = store.head(&pk).await?;
                event.seq = Seq::from_raw(head.last + 1);
                event.fence = None;
                let mut items = vec![
                    store.advance(&pk, &head, None)?,
                    store.event_row(&pk, &event).await?,
                ];
                items.extend(store.companions(&pk, &event, msg)?);
                if store.transact(items).await? == Tx::Done {
                    return Ok(event.seq);
                }
                back_off(attempt).await;
            }
            Err(JournalError::Unavailable(
                "dynamodb journal: session too contended",
            ))
        })
    }

    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        self.run(|store| async move { store.load(key).await })
    }

    fn load_from_checkpoint(&self, key: SessionKey) -> Result<CheckpointLoad, JournalError> {
        let events = self.load(key)?;
        let mut ck = None;
        for ev in &events {
            if let DecodedEvent::Known(e) = ev {
                if let EventBody::Checkpoint {
                    at_seq,
                    state_digest,
                } = &e.body
                {
                    ck = Some((*at_seq, *state_digest));
                }
            }
        }
        Ok((ck, events))
    }

    fn fork_prefix(
        &self,
        parent: SessionKey,
        at: Seq,
        child: SessionKey,
    ) -> Result<CowHandle, JournalError> {
        if child == parent {
            return Err(JournalError::ForkRefused(
                "a session cannot be forked into itself",
            ));
        }
        let segment = self.run(|store| async move {
            // No condition on the parent: its last sequence number only grows.
            if at.raw() > store.head(&session_pk(parent)).await?.last {
                return Err(JournalError::ForkRefused(
                    "at is past the parent's last event",
                ));
            }
            let counter = store
                .ddb
                .update_item()
                .table_name(&store.table)
                .set_key(Some(key(META_PK, SEGMENT_SK)))
                .update_expression("ADD #n :one")
                .expression_attribute_names("#n", "n")
                .expression_attribute_values(":one", n(1))
                .return_values(ReturnValue::UpdatedNew)
                .send()
                .await
                .map_err(aws)?;
            let segment = counter
                .attributes
                .as_ref()
                .map(|a| number(a, "n"))
                .transpose()?
                .flatten()
                .ok_or_else(|| {
                    JournalError::Backend("the segment counter returned nothing".into())
                })?;
            let pk = session_pk(child);
            let mut prefix = key(&pk, PREFIX);
            prefix.insert("parent".into(), s(session_pk(parent)));
            prefix.insert("at".into(), n(at.raw()));
            prefix.insert("segment".into(), n(segment));
            // The child's head starts at `at`, so its first append lands at
            // `at + 1`. Both are new or neither is written: a head means the
            // child has events, a prefix that it is already a fork.
            let mut head = key(&pk, HEAD);
            head.insert("last".into(), n(at.raw()));
            for attempt in 0..ATTEMPTS {
                let items = vec![
                    store.put(head.clone(), true)?,
                    store.put(prefix.clone(), true)?,
                ];
                match store.transact(items).await? {
                    Tx::Done => return Ok(segment),
                    Tx::Refused => {
                        return Err(JournalError::ForkRefused(
                            "the child session already has history",
                        ))
                    }
                    Tx::Raced => back_off(attempt).await,
                }
            }
            Err(JournalError::Unavailable(
                "dynamodb journal: session too contended",
            ))
        })?;
        Ok(CowHandle {
            segment,
            at_seq: at,
            shared: true,
        })
    }

    fn export_prefix(&self, key: SessionKey, at: Seq) -> Result<Vec<u8>, JournalError> {
        let events = self.load(key)?;
        let mut bytes = Vec::new();
        for ev in events {
            if let DecodedEvent::Known(e) = ev {
                if e.seq.raw() <= at.raw() {
                    if let Ok(chunk) = serde_json::to_vec(&e.body) {
                        bytes.extend_from_slice(&chunk);
                        bytes.push(b'\n');
                    }
                }
            }
        }
        Ok(bytes)
    }

    fn store_sensitive(&self, subject: SubjectId, bytes: &[u8]) -> Result<DataRef, JournalError> {
        let digest = ContentDigest::digest(bytes);
        let bytes = bytes.to_vec();
        self.run(|store| async move {
            let pk = ref_pk(subject);
            let mut item = key(&pk, digest.hex());
            item.insert("class".into(), s("sensitive"));
            let spilled = if bytes.len() > INLINE_MAX {
                let object = format!("refs/{}/{}", hex(subject.raw()), digest.hex());
                store.upload(&object, bytes).await?;
                item.insert("s3".into(), s(object.clone()));
                Some(object)
            } else {
                item.insert("bytes".into(), AttributeValue::B(Blob::new(bytes)));
                None
            };
            // A shredded subject stays shredded: its new bytes would be
            // unreadable, and keeping them would undo the erasure.
            let unshredded = ConditionCheck::builder()
                .table_name(&store.table)
                .set_key(Some(key(&pk, SHRED)))
                .condition_expression("attribute_not_exists(#pk)")
                .expression_attribute_names("#pk", PARTITION_KEY)
                .build()
                .map_err(build)?;
            for attempt in 0..ATTEMPTS {
                let items = vec![
                    TransactWriteItem::builder()
                        .condition_check(unshredded.clone())
                        .build(),
                    store.put(item.clone(), false)?,
                ];
                match store.transact(items).await? {
                    Tx::Done => return Ok(()),
                    Tx::Refused => {
                        if let Some(object) = &spilled {
                            store.remove(object).await?;
                        }
                        return Ok(());
                    }
                    Tx::Raced => back_off(attempt).await,
                }
            }
            Err(JournalError::Unavailable(
                "dynamodb journal: subject too contended",
            ))
        })?;
        Ok(DataRef {
            digest,
            class: Class::Sensitive,
            source_subject: subject,
        })
    }

    fn get_ref(&self, r: &DataRef) -> Payload {
        let (subject, digest) = (r.source_subject, r.digest);
        let found = self.run(|store| async move {
            let pk = ref_pk(subject);
            let get = |sk: String| {
                Get::builder()
                    .table_name(&store.table)
                    .set_key(Some(key(&pk, sk)))
                    .build()
                    .map(|g| TransactGetItem::builder().get(g).build())
                    .map_err(build)
            };
            // One snapshot of the marker and the payload: a shred that has
            // written its marker but not yet deleted the payload reads as done.
            let out = store
                .ddb
                .transact_get_items()
                .transact_items(get(SHRED.to_string())?)
                .transact_items(get(digest.hex())?)
                .send()
                .await
                .map_err(aws)?;
            let responses = out.responses.unwrap_or_default();
            let shredded = responses.first().is_some_and(|r| r.item.is_some());
            let Some(item) = responses.get(1).and_then(|r| r.item.as_ref()) else {
                return Ok(None);
            };
            if shredded {
                return Ok(None);
            }
            if let Some(AttributeValue::B(b)) = item.get("bytes") {
                return Ok(Some(b.as_ref().to_vec()));
            }
            match text(item, "s3") {
                Some(object) => store.download(object).await.map(Some),
                None => Ok(None),
            }
        });
        match found {
            Ok(Some(bytes)) => Payload::Inline {
                bytes,
                class: r.class,
            },
            _ => Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            },
        }
    }

    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError> {
        self.run(|store| async move {
            let pk = ref_pk(subject);
            // The marker first: from here every read is a tombstone and every
            // new store is refused, so the deletes below cannot be outrun.
            store
                .ddb
                .put_item()
                .table_name(&store.table)
                .set_item(Some(key(&pk, SHRED)))
                .send()
                .await
                .map_err(aws)?;
            let mut deletes = Vec::new();
            for item in store.query(&pk, None).await? {
                let sk = text(&item, SORT_KEY).unwrap_or_default();
                if sk == SHRED {
                    continue;
                }
                if let Some(object) = text(&item, "s3") {
                    store.remove(object).await?;
                }
                deletes.push(
                    WriteRequest::builder()
                        .delete_request(
                            DeleteRequest::builder()
                                .set_key(Some(key(&pk, sk)))
                                .build()
                                .map_err(build)?,
                        )
                        .build(),
                );
            }
            for chunk in deletes.chunks(25) {
                let mut pending = chunk.to_vec();
                for attempt in 0..ATTEMPTS {
                    if pending.is_empty() {
                        break;
                    }
                    let out = store
                        .ddb
                        .batch_write_item()
                        .request_items(&store.table, pending)
                        .send()
                        .await
                        .map_err(aws)?;
                    pending = out
                        .unprocessed_items
                        .and_then(|mut u| u.remove(&store.table))
                        .unwrap_or_default();
                    if !pending.is_empty() {
                        back_off(attempt).await;
                    }
                }
                if !pending.is_empty() {
                    return Err(JournalError::Unavailable(
                        "dynamodb journal: shred could not delete every payload",
                    ));
                }
            }
            Ok(())
        })
    }

    fn pending_deliveries(&self) -> Vec<DeliveryObligation> {
        let rows = self.run(|store| async move {
            let mut out = Vec::new();
            for item in store.query(DELIVERY_PK, None).await? {
                let event_id = from_hex(text(&item, SORT_KEY).unwrap_or_default())?;
                let seq = number(&item, "seq")?.unwrap_or(0);
                let session = text(&item, "session").unwrap_or_default().to_string();
                out.push((session, seq, event_id));
            }
            out.sort();
            Ok(out)
        });
        rows.unwrap_or_default()
            .into_iter()
            .map(|(_, seq, event_id)| DeliveryObligation {
                event_id: EventId::from_raw(event_id),
                at_seq: Seq::from_raw(seq),
                destination: "pinned://allowlist".into(),
                acked: false,
            })
            .collect()
    }

    fn ack_delivery(&self, event_id: EventId, _result: DeliveryResult) -> Result<(), JournalError> {
        self.run(|store| async move {
            store
                .ddb
                .delete_item()
                .table_name(&store.table)
                .set_key(Some(key(DELIVERY_PK, hex(event_id.raw()))))
                .send()
                .await
                .map(drop)
                .map_err(aws)
        })
    }

    /// A scan of the whole table: an operator listing, not a hot path.
    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError> {
        self.run(|store| async move {
            let mut keys = BTreeSet::new();
            let mut start = None;
            loop {
                let page = store
                    .ddb
                    .scan()
                    .table_name(&store.table)
                    .consistent_read(true)
                    .filter_expression("#sk IN (:h, :p)")
                    .projection_expression("#pk")
                    .expression_attribute_names("#pk", PARTITION_KEY)
                    .expression_attribute_names("#sk", SORT_KEY)
                    .expression_attribute_values(":h", s(HEAD))
                    .expression_attribute_values(":p", s(PREFIX))
                    .set_exclusive_start_key(start)
                    .send()
                    .await
                    .map_err(aws)?;
                for item in page.items.unwrap_or_default() {
                    let k = parse_session_pk(text(&item, PARTITION_KEY).unwrap_or_default())?;
                    keys.insert((k.tenant.raw(), k.subject.raw(), k.session.raw()));
                }
                match page.last_evaluated_key {
                    Some(k) if !k.is_empty() => start = Some(k),
                    _ => break,
                }
            }
            Ok(keys
                .into_iter()
                .map(|(t, s, sess)| {
                    SessionKey::new(
                        TenantId::from_raw(t),
                        SubjectId::from_raw(s),
                        SessionId::from_raw(sess),
                    )
                })
                .collect())
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

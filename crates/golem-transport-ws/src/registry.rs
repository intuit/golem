//! Which sessions this replica is holding, and who is listening to them.
//!
//! One actor per [`SessionKey`], however many clients arrive. Two actors over
//! one journal would each fold it and then write over the other, so the
//! interesting part of this module is not the map — it is that the map is
//! consulted and filled under one lock.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use golem_core::protocol::Envelope;
use golem_core::types::SessionKey;
use golem_session::Handle;
use tokio::sync::{broadcast, mpsc};

use crate::admit::{Counters, Stats};

/// Why an attach did not happen.
#[derive(Debug, PartialEq, Eq)]
pub enum Refused {
    /// This replica is already holding as many sessions as it admits.
    ///
    /// The designed behaviour under pressure: a refusal names a cause and
    /// leaves the sessions already resident working, which an exhausted
    /// process does not.
    AtCapacity {
        /// How many are resident, for the operator reading the log.
        resident: usize,
    },
    /// The session is [reserved](Registry::reserve) while its journal is
    /// written underneath, so an actor spawned now would fold a partial one.
    Reserved,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AtCapacity { resident } => {
                write!(f, "at capacity: {resident} sessions resident")
            }
            Self::Reserved => write!(f, "the session is being created: retry shortly"),
        }
    }
}

impl std::error::Error for Refused {}

/// One resident session.
struct Entry {
    handle: Handle,
    /// Live frames, fanned out.
    ///
    /// A broadcast rather than the actor's own channel because several
    /// connections may watch one session — a reconnect that overlaps its
    /// predecessor, a debug view — and an `mpsc::Receiver` has exactly one
    /// consumer that cannot be handed on.
    live: broadcast::Sender<Envelope>,
    /// The most recent frames, for resume.
    ///
    /// Bounded. A client too far behind is told to start over rather than
    /// served out of memory that grows with how long it stayed away.
    ring: Mutex<VecDeque<Envelope>>,
    /// When a connection last attached or detached.
    ///
    /// Only meaningful with no receivers left, which is the only case the
    /// sweeper looks at.
    last_seen: Mutex<Instant>,
}

/// What a connection gets for its session.
pub struct Attached {
    /// Talk to the session.
    pub handle: Handle,
    /// Frames from here on.
    ///
    /// Subscribed before the backlog is read, so a frame emitted in between
    /// arrives late rather than not at all.
    pub frames: broadcast::Receiver<Envelope>,
    /// Frames the client missed, oldest first.
    ///
    /// Empty for a cursor that is already current. A *fresh* connection gets
    /// nothing here even when the session seeded a window: `attach` spawns,
    /// then subscribes, then reads the backlog, so a seed still in the
    /// channel arrives as live frames instead. Same frames, same order, same
    /// indices — which is why that ordering is deliberate and not incidental.
    pub backlog: Vec<Envelope>,
}

/// Every session this replica holds.
pub struct Registry {
    entries: Mutex<HashMap<SessionKey, Arc<Entry>>>,
    /// Keys no attach may spawn. Only ever locked while `entries` is held,
    /// or alone to release, so the two locks cannot deadlock.
    reserved: Mutex<HashSet<SessionKey>>,
    max_sessions: usize,
    ring: usize,
    counters: Counters,
}

impl Registry {
    /// A registry admitting `max_sessions`, retaining `ring` frames each.
    #[must_use]
    pub fn new(max_sessions: usize, ring: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            reserved: Mutex::new(HashSet::new()),
            max_sessions,
            ring,
            counters: Counters::default(),
        }
    }

    /// How many sessions are resident.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock, which would mean
    /// the map's contents cannot be trusted.
    #[must_use]
    pub fn resident(&self) -> usize {
        self.entries.lock().expect("registry lock").len()
    }

    /// Whether this replica holds a session for `key`.
    ///
    /// The question a cursor depends on. `Envelope::index` restarts at 1 for
    /// every actor, so a cursor from a previous incarnation is not stale — it
    /// means something else now. A caller that keeps cursors across
    /// reconnects must check this before sending one, and drop it when the
    /// answer is false.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    #[must_use]
    pub fn holds(&self, key: SessionKey) -> bool {
        self.entries
            .lock()
            .expect("registry lock")
            .contains_key(&key)
    }

    /// Drop a session, so the next attach spawns a fresh actor.
    ///
    /// Returns whether one was there. Idempotent, because the callers are
    /// recovery paths: a revert landing on the journal under a resident
    /// actor, and a subject erasure that shredded rows this replica still
    /// holds projected copies of. Neither knows what the other did.
    ///
    /// In-flight work is not cancelled and connected clients are not
    /// notified. Dropping the entry drops the broadcast sender, so each
    /// connection sees its stream end and reconnects — which is what makes
    /// the next attach read the current journal.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    pub fn evict(&self, key: SessionKey) -> bool {
        self.entries
            .lock()
            .expect("registry lock")
            .remove(&key)
            .is_some()
    }

    /// Keep `key` from being spawned until the returned guard drops.
    ///
    /// For a caller about to write a session's journal from outside its
    /// actor, as a fork writes its child's. Checked and taken under the map
    /// lock, so no attach can slip between the check and the write: until
    /// the guard drops, [`Registry::attach`] refuses `key` with
    /// [`Refused::Reserved`].
    ///
    /// `None` when `key` is resident or already reserved.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    #[must_use]
    pub fn reserve(self: &Arc<Self>, key: SessionKey) -> Option<Reservation> {
        let entries = self.entries.lock().expect("registry lock");
        if entries.contains_key(&key) {
            return None;
        }
        if !self.reserved.lock().expect("registry lock").insert(key) {
            return None;
        }
        Some(Reservation {
            registry: Arc::clone(self),
            key,
        })
    }

    /// The totals a connection reports into.
    #[must_use]
    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// What this replica is holding right now.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    #[must_use]
    pub fn stats(&self) -> Stats {
        let entries = self.entries.lock().expect("registry lock");
        let connections = entries.values().map(|e| e.live.receiver_count()).sum();
        let ring_frames = entries
            .values()
            .map(|e| e.ring.lock().expect("registry lock").len())
            .sum();
        self.counters
            .into_stats(entries.len(), connections, ring_frames)
    }

    /// Note that a connection has gone, so idleness is timed from now.
    ///
    /// Called by the connection loop on its way out. Without it, a session
    /// that was attached for an hour and then dropped would be eligible for
    /// eviction immediately, and a client reconnecting a second later would
    /// find its work gone.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    pub fn detached(&self, key: SessionKey) {
        if let Some(entry) = self.entries.lock().expect("registry lock").get(&key) {
            *entry.last_seen.lock().expect("registry lock") = Instant::now();
        }
    }

    /// Drop sessions nobody is watching and nothing is waiting on.
    ///
    /// Returns how many went. Idleness alone is not enough: backgrounding
    /// promises a result later, and evicting a session that is holding one
    /// would break exactly that promise — the tool would finish into a
    /// journal nobody is folding.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    pub async fn sweep(&self, idle_ttl: std::time::Duration) -> usize {
        // Candidates are chosen under the lock and interrogated outside it:
        // `snapshot` is a round trip through the actor's own command channel,
        // and holding the map while waiting on one session would stall every
        // attach on the replica behind whichever actor is busiest.
        let candidates: Vec<(SessionKey, Arc<Entry>)> = {
            let entries = self.entries.lock().expect("registry lock");
            entries
                .iter()
                .filter(|(_, e)| e.live.receiver_count() == 0)
                .filter(|(_, e)| e.idle_for() >= idle_ttl)
                .map(|(k, e)| (*k, Arc::clone(e)))
                .collect()
        };

        let mut gone = 0;
        for (key, entry) in candidates {
            let idle = match entry.handle.snapshot().await {
                Ok(snap) => snap.waiting.is_empty(),
                // The actor is gone, so the entry is a corpse: nothing can
                // reach the session and nothing will ever answer for it.
                Err(_) => true,
            };
            if !idle {
                continue;
            }
            let mut entries = self.entries.lock().expect("registry lock");
            // Re-checked under the lock, because a client may have attached
            // while we were asking. Dropping the entry is what stops the
            // actor — its handle and its frame receiver go with it.
            let reattached = entries
                .get(&key)
                .is_some_and(|e| e.live.receiver_count() > 0 || e.idle_for() < idle_ttl);
            if reattached {
                continue;
            }
            entries.remove(&key);
            drop(entries);
            self.counters.evicted();
            gone += 1;
        }
        gone
    }

    /// Attach to `key`, spawning the session if this replica is not holding
    /// it yet.
    ///
    /// `spawn` is called at most once per key and only while the map lock is
    /// held, which is what makes a race between two arriving clients
    /// impossible rather than unlikely. That is also why this is not `async`:
    /// an await inside would be an interleaving point, and the lock is a
    /// `std::sync::Mutex` precisely so the compiler refuses to let one in.
    ///
    /// A key already resident always attaches, even at capacity. Refusing a
    /// reconnect would strand work the session is already running, which is
    /// the opposite of what the limit is protecting.
    ///
    /// # Errors
    ///
    /// [`Refused::AtCapacity`] for a new session above the watermark,
    /// [`Refused::Reserved`] for one [reserved](Registry::reserve), or
    /// whatever `spawn` failed with.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the map lock.
    pub fn attach(
        &self,
        key: SessionKey,
        cursor: Option<u64>,
        spawn: impl FnOnce() -> anyhow::Result<(Handle, mpsc::Receiver<Envelope>)>,
    ) -> anyhow::Result<Attached> {
        let mut entries = self.entries.lock().expect("registry lock");
        let entry = match entries.get(&key) {
            Some(entry) => Arc::clone(entry),
            None => {
                if self.reserved.lock().expect("registry lock").contains(&key) {
                    return Err(anyhow::Error::new(Refused::Reserved));
                }
                if entries.len() >= self.max_sessions {
                    self.counters.refused();
                    return Err(anyhow::Error::new(Refused::AtCapacity {
                        resident: entries.len(),
                    }));
                }
                let (handle, frames) = spawn()?;
                // Capacity is the ring size: a subscriber that falls this far
                // behind has lost frames the ring could not have replayed
                // either, so the two limits are one limit.
                let (live, _) = broadcast::channel(self.ring.max(1));
                let entry = Arc::new(Entry {
                    handle,
                    live,
                    ring: Mutex::new(VecDeque::new()),
                    last_seen: Mutex::new(Instant::now()),
                });
                entries.insert(key, Arc::clone(&entry));
                pump(Arc::clone(&entry), frames, self.ring);
                entry
            }
        };
        drop(entries);

        // Subscribe first, then read the ring. The other order has a window
        // where a frame is emitted after the backlog is taken and before the
        // subscription exists, and it would be missed with no gap to detect.
        let frames = entry.live.subscribe();
        let backlog = entry.backlog(cursor)?;
        *entry.last_seen.lock().expect("registry lock") = Instant::now();
        Ok(Attached {
            handle: entry.handle.clone(),
            frames,
            backlog,
        })
    }
}

/// A key [`Registry::attach`] will not spawn, until this drops.
///
/// Owns its registry, so it can travel into a blocking task and stay held
/// for as long as that task writes, even if the request that took it is
/// dropped first.
#[must_use = "the reservation lasts only as long as this guard"]
pub struct Reservation {
    registry: Arc<Registry>,
    key: SessionKey,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Not `expect`: a poisoned lock here is already a panic elsewhere,
        // and a second one while unwinding would abort.
        if let Ok(mut reserved) = self.registry.reserved.lock() {
            reserved.remove(&self.key);
        }
    }
}

impl Entry {
    /// How long since a connection last came or went.
    ///
    /// # Panics
    ///
    /// If another task panicked while holding the timestamp lock.
    fn idle_for(&self) -> std::time::Duration {
        Instant::now().saturating_duration_since(*self.last_seen.lock().expect("registry lock"))
    }

    /// Frames after `cursor`, or everything for a fresh connection.
    ///
    /// # Errors
    ///
    /// When `cursor` names a frame this session cannot account for, at either
    /// end. Too old and the ring has dropped the frames between; too new and
    /// the frame does not exist. Both are refused rather than approximated: a
    /// client served the empty backlog its arithmetic implies would be told it
    /// was up to date, and it has no way to find out otherwise.
    ///
    /// The upper bound is the one that is easy to miss. [`Envelope::index`]
    /// restarts at 1 for every actor, so a process restart renumbers from the
    /// beginning even with the journal intact and refolded, and a cursor from
    /// the previous incarnation is not stale — it means something else now.
    fn backlog(&self, cursor: Option<u64>) -> anyhow::Result<Vec<Envelope>> {
        let ring = self.ring.lock().expect("registry lock");
        let Some(cursor) = cursor else {
            return Ok(Vec::new());
        };
        // Zero is every session's honest starting point: it is the one cursor
        // that claims nothing, and the value a client prints having seen no
        // frames. It stays attachable even with nothing emitted yet.
        if cursor == 0 {
            return Ok(ring.iter().cloned().collect());
        }
        let newest = ring.back().map_or(0, |env| env.index);
        anyhow::ensure!(
            cursor <= newest,
            "cursor {cursor} is past this session's last frame, {newest}: \
             the stream it came from is gone, most likely a restart, since \
             frame numbering begins again with each one. Reconnect without a \
             cursor to attach live"
        );
        if let Some(oldest) = ring.front() {
            anyhow::ensure!(
                oldest.index <= cursor + 1,
                "cursor {cursor} is behind the retained frames, which start at \
                 {}: reconnect without a cursor",
                oldest.index
            );
        }
        Ok(ring
            .iter()
            .filter(|env| env.index > cursor)
            .cloned()
            .collect())
    }
}

/// Drain one session's frames into its ring and its subscribers, forever.
///
/// A task of its own, and one that never stops draining, because that is what
/// makes a slow client structurally unable to stall a session: the actor's
/// channel is emptied by this task regardless of whether anybody is reading
/// the other end. Falling behind is then a subscriber's problem, which is
/// where it can be dealt with by dropping one connection.
fn pump(entry: Arc<Entry>, mut frames: mpsc::Receiver<Envelope>, ring: usize) {
    tokio::spawn(async move {
        while let Some(env) = frames.recv().await {
            {
                let mut retained = entry.ring.lock().expect("registry lock");
                if retained.len() >= ring {
                    retained.pop_front();
                }
                retained.push_back(env.clone());
            }
            // Err means nobody is subscribed, which is normal: a session
            // outlives its connections, and its frames are still worth
            // retaining for whoever reconnects.
            let _ = entry.live.send(env);
        }
    });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::journal::MemoryJournal;
    use golem_core::model::{ModelEvent, ModelPort};
    use golem_core::protocol::{ClientFrame, ServerFrame};
    use golem_core::types::*;
    use golem_session::tools::Tools;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn test_key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    /// Answers once, with words. Enough to produce frames; nothing here tests
    /// what a model says.
    struct OneTurn;

    impl ModelPort for OneTurn {
        fn complete(
            &self,
            _turns: &[golem_core::model::Turn],
        ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
            Ok(vec![
                ModelEvent::Text {
                    text: "here you go".to_string(),
                },
                ModelEvent::End,
            ])
        }
    }

    fn fake_session() -> anyhow::Result<(Handle, mpsc::Receiver<Envelope>)> {
        let key = test_key();
        golem_session::spawn(golem_session::Config {
            prompt_config: Default::default(),
            resolutions: None,
            model: OneTurn,
            journal: MemoryJournal::new(),
            key,
            scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
            prompt: "be brief".to_string(),
            tools: Tools::new(),
            sandbox: None,
            model_budget: 64,
            cap_budget: 64,
            child_allowance: BudgetAllowance::new(0, 0),
            max_delegations: 0,
            queue_deadline: golem_session::QUEUE_DEADLINE,
            replay_turns: golem_session::REPLAY_TURNS,
            disclose: golem_core::protocol::Disclosure::default(),
            memory: golem_session::Memory::default(),
            retool: None,
            trace: Default::default(),
        })
    }

    /// Dropping a session so the next attach spawns a fresh actor over the
    /// current journal.
    ///
    /// Two callers need it. A journal-side revert leaves a resident actor
    /// folding rows that no longer count, and there is no frame that tells it
    /// so. And `erase_subject` shreds the journal into tombstones while a
    /// seeded ring still holds projected plaintext, which deletion never
    /// visits — eviction is the cheap mitigation, and not a guarantee,
    /// because a client that already received the frames cannot be reached.
    #[tokio::test]
    async fn an_evicted_session_is_no_longer_resident() {
        let registry = Registry::new(4, 8);
        let key = test_key();
        let _attached = registry.attach(key, None, fake_session).expect("attach");
        assert_eq!(registry.resident(), 1);
        assert!(registry.holds(key));

        assert!(registry.evict(key), "the session was there to evict");
        assert_eq!(registry.resident(), 0);
        assert!(!registry.holds(key));
        assert!(!registry.evict(key), "evicting twice is not a failure");
    }

    /// A fork writes its child's journal from outside any actor. An attach
    /// in that window would fold a partial journal and then write over the
    /// fork, so a reserved key spawns nothing until the guard drops.
    #[tokio::test]
    async fn a_reserved_session_cannot_be_spawned_until_released() {
        let registry = Arc::new(Registry::new(4, 8));
        let key = test_key();
        let reservation = registry.reserve(key).expect("nothing holds the key");
        assert!(registry.reserve(key).is_none(), "one writer at a time");

        let Err(refusal) = registry.attach(key, None, || panic!("must not spawn")) else {
            panic!("a reserved session must not attach");
        };
        assert_eq!(refusal.downcast_ref::<Refused>(), Some(&Refused::Reserved));

        drop(reservation);
        let _attached = registry
            .attach(key, None, fake_session)
            .expect("released, so the next attach spawns");
        assert!(
            registry.reserve(key).is_none(),
            "a resident session cannot be reserved: its actor already folded"
        );
    }

    /// An entry holding exactly the frames named, and nothing else. Enough to
    /// test the resume arithmetic, which reads the ring and nothing more.
    fn entry_holding(indexes: &[u64]) -> Entry {
        let (live, _) = broadcast::channel(16);
        let frames = indexes
            .iter()
            .map(|&index| Envelope {
                session: test_key(),
                seq: Seq::from_raw(0),
                index,
                timestamp_ms: None,
                frame: ServerFrame::Token {
                    text: String::new(),
                },
            })
            .collect();
        Entry {
            handle: fake_session().expect("spawn").0,
            live,
            ring: Mutex::new(frames),
            last_seen: Mutex::new(Instant::now()),
        }
    }

    /// A cursor naming a frame the session has never emitted is a cursor from
    /// a stream that no longer exists.
    ///
    /// `index` restarts at 1 for every actor, so a process restart renumbers
    /// from the beginning even when the journal is intact and refolded. A
    /// client resuming across one is therefore not slightly stale, it is
    /// holding a number that means something else now. Serving it the empty
    /// backlog its arithmetic implies would tell it it was up to date and then
    /// show it a different conversation, and it has no way to notice.
    #[tokio::test]
    async fn a_cursor_past_the_last_frame_is_refused() {
        let held = entry_holding(&[1, 2, 3]);
        let err = held
            .backlog(Some(9999))
            .expect_err("a frame the session never emitted cannot be resumed from");
        assert!(
            err.to_string().contains("9999") && err.to_string().contains('3'),
            "the refusal has to name both numbers so the client can tell how \
             far off it is: {err}"
        );
    }

    /// The same, in the case that made it reachable: nothing emitted at all.
    ///
    /// A fresh session's ring is empty, and the old check read its bound off
    /// `ring.front()`, so an empty ring skipped the check and accepted every
    /// cursor. That is exactly the state a client reconnecting after a restart
    /// finds, which made the most likely resume the one that was never
    /// checked.
    #[tokio::test]
    async fn a_cursor_into_a_session_that_has_emitted_nothing_is_refused() {
        let held = entry_holding(&[]);
        assert!(
            held.backlog(Some(4)).is_err(),
            "a session with no frames has no frame 4"
        );
        assert!(
            held.backlog(Some(0))
                .expect("cursor 0 claims nothing")
                .is_empty(),
            "cursor 0 says `I have seen nothing`, which is true of every \
             session and must stay attachable"
        );
    }

    /// Resume serves the frames after the cursor, and only those.
    #[tokio::test]
    async fn a_cursor_inside_the_ring_replays_what_follows_it() {
        let held = entry_holding(&[1, 2, 3, 4]);
        let got: Vec<u64> = held
            .backlog(Some(2))
            .expect("inside the ring")
            .iter()
            .map(|env| env.index)
            .collect();
        assert_eq!(got, vec![3, 4]);
        assert!(
            held.backlog(Some(4)).expect("current").is_empty(),
            "a client already at the newest frame has missed nothing"
        );
    }

    /// A gap the ring cannot fill is refused rather than approximated.
    #[tokio::test]
    async fn a_cursor_older_than_the_ring_is_refused() {
        let held = entry_holding(&[5, 6, 7]);
        let err = held
            .backlog(Some(1))
            .expect_err("frames 2 through 4 are gone and cannot be invented");
        assert!(err.to_string().contains('5'), "name the oldest held: {err}");
    }

    /// Two clients arriving together must not produce two actors for one
    /// session: each would fold the same journal and then write over the
    /// other, and the second would be invisible until the rows disagreed.
    #[tokio::test]
    async fn two_simultaneous_attaches_spawn_one_actor() {
        let registry = Arc::new(Registry::new(16, 64));
        let spawned = Arc::new(AtomicUsize::new(0));

        let mut tasks = Vec::new();
        for _ in 0..8 {
            let registry = Arc::clone(&registry);
            let spawned = Arc::clone(&spawned);
            tasks.push(tokio::spawn(async move {
                registry
                    .attach(test_key(), None, || {
                        spawned.fetch_add(1, Ordering::SeqCst);
                        fake_session()
                    })
                    .map(|_| ())
            }));
        }
        for t in tasks {
            t.await.expect("join").expect("attach");
        }

        assert_eq!(
            spawned.load(Ordering::SeqCst),
            1,
            "one session, one actor, however many clients ask for it"
        );
        assert_eq!(registry.resident(), 1);
    }

    /// Every connection sees the whole turn, not a share of it.
    #[tokio::test]
    async fn two_connections_to_one_session_both_see_its_frames() {
        let registry = Registry::new(16, 64);
        let first = registry
            .attach(test_key(), None, fake_session)
            .expect("attach");
        let second = registry
            .attach(test_key(), None, || panic!("must reuse the actor"))
            .expect("attach");
        let mut watchers = (first.frames, second.frames);

        first
            .handle
            .frame(ClientFrame::Message {
                text: "hello".to_string(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                attachments: vec![],
            })
            .await
            .expect("send");

        for watcher in [&mut watchers.0, &mut watchers.1] {
            let mut saw_terminal = false;
            while let Ok(env) =
                tokio::time::timeout(std::time::Duration::from_secs(5), Box::pin(watcher.recv()))
                    .await
                    .expect("a turn must end within five seconds")
            {
                if matches!(env.frame, ServerFrame::Terminal { .. }) {
                    saw_terminal = true;
                    break;
                }
            }
            assert!(saw_terminal, "both connections watch the same session");
        }
    }

    /// A new session above the watermark is refused; one already resident is
    /// not, because refusing a reconnect would strand work still running.
    #[tokio::test]
    async fn at_capacity_a_new_session_is_refused_and_a_reconnect_is_not() {
        let registry = Registry::new(1, 8);
        registry
            .attach(test_key(), None, fake_session)
            .expect("the first session fits");

        let other = SessionKey::new(
            TenantId::from_raw(9),
            SubjectId::from_raw(9),
            SessionId::from_raw(9),
        );
        let Err(refusal) = registry.attach(other, None, fake_session) else {
            panic!("a new session above the watermark must be refused");
        };
        assert_eq!(
            refusal.downcast_ref::<Refused>(),
            Some(&Refused::AtCapacity { resident: 1 }),
            "the refusal has to be recognisable, or the handler cannot map it \
             to a status code: got {refusal}"
        );

        registry
            .attach(test_key(), None, || panic!("must reuse the actor"))
            .expect("a session already resident always attaches");
    }
}

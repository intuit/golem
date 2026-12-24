# golem-transport-ws

One WebSocket per session, over a `golem-session` actor.

```
GET /v1/sessions/{id}/ws?cursor=<index>
Authorization: Bearer <token>
```

`ClientFrame` in, `Envelope` out, both as JSON text. The bind path is not
invented here — `golem_core::api` has declared it since before there was an
actor to attach to, and this crate is the adapter that finally answers it.

## One actor per session

Two actors over one journal would each fold it and then write over the other,
and nothing would look wrong until the rows disagreed. So the registry
consults and fills its map under a single lock, and `attach` is deliberately
**not** `async`: an await inside would be an interleaving point, and a
`std::sync::Mutex` is what makes the compiler refuse to let one in.

Several connections may watch one session. Frames fan out over a broadcast fed
by a pump task that never stops draining — which is what makes a slow client
structurally unable to stall a session, rather than merely unlikely to.

A session already resident attaches even when the replica is full. Refusing a
reconnect would strand work the session is already running, which is the
opposite of what the limit protects.

## Resume, and what it cannot do

Reconnect with `?cursor=<index>` and the frames after that index are replayed
from the session's ring, then live frames follow. `index` is the stream
cursor, not `seq`: `seq` is the fold's watermark at emit time and does not
identify a frame.

**Bounded at both ends, and refused outside them.** Older than the retained
frames and the gap cannot be filled; newer than the last frame emitted and the
frame does not exist. Both get a `400` naming the number actually held.
Serving either the empty backlog its arithmetic implies would tell a client it
was up to date and then show it a conversation with a hole in it, which the
client cannot detect and will go on to act on.

**Per-process, and `index` says so.** A reconnect attaches to the same actor,
which never stopped, so backgrounded work survives a dropped socket. A
reconnect after the process dies gets a new actor folding the journal: it
agrees about what was said, has no running tasks — a tokio task from a dead
process cannot be recovered — and **numbers from 1 again**, because `index` is
stamped by the actor and not derived from the journal. So a cursor that
crosses a restart does not mean what it used to, which is why the upper bound
is a refusal rather than a courtesy.

**Not fenced.** Nothing here acquires a lease, so two replicas over one
journal would both append and neither would be refused. Single-replica only,
and that is a ceiling rather than an oversight —
`JournalPort::append_input` sets `fence = None` unconditionally, and the
fenced path needs a `FencedWriter` that only a lease acquisition can produce.

Every connection is sent the waiting set before anything else, including the
empty one. A client cannot otherwise tell "nothing is running" from "nobody
has said yet", and a reconnecting client has inherited work it never saw
start. Those synthesised frames carry `index: 0`, which the session's own
numbering never uses.

## Refusing is a feature

At `max_sessions`, a new session gets `503` with `Retry-After: 1` and the
sessions already resident carry on. A replica that preferred an OOM to a
refusal would lose every conversation it was holding to save the one it could
not fit.

Admission happens **before** the upgrade. After the handshake the only way to
say no is a close frame, which looks to every client library like a server
that broke; a status code is a fact a client can act on.

Connections are dropped, never sessions. A client whose queue fills or whose
subscription lags is closed with `too far behind; reconnect with your last
index as cursor`, and counted in `disconnected_slow`. A number that climbs
while `resident` holds steady is clients failing, not the replica.

## Eviction asks the session, not the clock

A sweeper ticks at a quarter of `idle_ttl`. A session with no connections and
nothing in flight is reclaimed. A session with no connections and something
**waiting** is not, however quiet it looks: backgrounding promises a result
later, and reclaiming one would leave the tool finishing into a journal nobody
is folding.

Candidates are chosen under the map lock and interrogated outside it, because
a snapshot is a round trip through the actor's own command channel and holding
the map across one would stall every attach on the replica behind whichever
session is busiest. Each is re-checked under the lock before it goes.

## What it does not own

Policy. Authority comes from `IdentityPort`; tenant and subject are taken from
the verified principal and only the session number from the URL, so guessing
an id is not a cross-tenant read. The journal is a port. Which model, which
tools, and what globs a session gets are the `Sessions` closure a composition
root supplies. Implement `IdentityPort` with your own credential verifier
before accepting untrusted connections.

## Numbers

`GET /debug/stats` returns `resident`, `connections`, `refused`,
`disconnected_slow`, `evicted`, and `ring_frames`. Serialised by name, so a
reader that does not know a field is missing a metric rather than silently
reading a shifted one.

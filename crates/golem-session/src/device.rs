//! Calls a connected client runs rather than a handler on the server.
//!
//! Which connections are attached, what each said it can run, and where an
//! open device call has been sent. In memory only: all of it is about
//! connections, and no connection outlives the process.

use std::collections::{BTreeMap, BTreeSet};

use golem_core::protocol::Envelope;
use golem_core::types::{CapabilityId, DeviceRoute};
use tokio::sync::mpsc;

/// How many addressed frames may queue for one connection before it is
/// treated as gone.
pub(crate) const LINK_QUEUE: usize = 32;

/// One attached connection, numbered in attach order: a larger id attached
/// later.
pub(crate) type ConnectionId = u64;

struct Link {
    tx: mpsc::Sender<Envelope>,
    device: BTreeSet<CapabilityId>,
}

/// Every connection this session holds.
#[derive(Default)]
pub(crate) struct Links {
    next: ConnectionId,
    links: BTreeMap<ConnectionId, Link>,
}

impl Links {
    /// Take on a connection that can run nothing until it says otherwise.
    pub(crate) fn add(&mut self, tx: mpsc::Sender<Envelope>) -> ConnectionId {
        self.next += 1;
        self.links.insert(
            self.next,
            Link {
                tx,
                device: BTreeSet::new(),
            },
        );
        self.next
    }

    /// Forget a connection. Returns whether it was here.
    pub(crate) fn remove(&mut self, id: ConnectionId) -> bool {
        self.links.remove(&id).is_some()
    }

    /// Replace what a connection says it can run. False for a connection
    /// that is already gone.
    pub(crate) fn hello(&mut self, id: ConnectionId, device: Vec<CapabilityId>) -> bool {
        match self.links.get_mut(&id) {
            Some(link) => {
                link.device = device.into_iter().collect();
                true
            }
            None => false,
        }
    }

    /// Drop connections whose receiving end has gone. Returns whether any did.
    ///
    /// A `Connection` says goodbye when it is dropped, but only if the
    /// command queue has room; this catches the ones that could not.
    pub(crate) fn prune(&mut self) -> bool {
        let before = self.links.len();
        self.links.retain(|_, link| !link.tx.is_closed());
        before != self.links.len()
    }

    /// Whether `id` is attached and listed `capability`.
    pub(crate) fn lists(&self, id: ConnectionId, capability: CapabilityId) -> bool {
        self.links
            .get(&id)
            .is_some_and(|link| link.device.contains(&capability))
    }

    /// Whether any attached connection listed `capability`.
    pub(crate) fn any_can(&self, capability: CapabilityId) -> bool {
        self.links
            .values()
            .any(|link| link.device.contains(&capability))
    }

    /// Where a call should be sent, given that `asked` already holds it.
    ///
    /// Updates `asked` and returns the connections newly added to it, which
    /// are the ones to send to. Connections that are gone or stopped listing
    /// the capability leave `asked` first. Pinned then keeps the connection
    /// it has, or moves to the newest capable one; fan-out adds every capable
    /// connection not yet asked.
    pub(crate) fn route(
        &self,
        capability: CapabilityId,
        route: DeviceRoute,
        asked: &mut BTreeSet<ConnectionId>,
    ) -> Vec<ConnectionId> {
        asked.retain(|id| self.lists(*id, capability));
        let mut capable = self
            .links
            .iter()
            .filter(|(_, link)| link.device.contains(&capability))
            .map(|(id, _)| *id);
        match route {
            DeviceRoute::Pinned => {
                if !asked.is_empty() {
                    return Vec::new();
                }
                let Some(newest) = capable.next_back() else {
                    return Vec::new();
                };
                asked.insert(newest);
                vec![newest]
            }
            DeviceRoute::FanOut => {
                let fresh: Vec<ConnectionId> = capable.filter(|id| !asked.contains(id)).collect();
                asked.extend(fresh.iter().copied());
                fresh
            }
        }
    }

    /// Queue a frame for one connection.
    ///
    /// False when it cannot take it: gone, or so far behind that its queue
    /// is full. The caller treats both as gone, because waiting on one
    /// connection's reader would make it the session's pace.
    pub(crate) fn send(&self, id: ConnectionId, env: Envelope) -> bool {
        self.links
            .get(&id)
            .is_some_and(|link| link.tx.try_send(env).is_ok())
    }
}

/// Why a connection's answer is refused, if it is.
pub(crate) fn device_answer_refusal(
    capability: CapabilityId,
    connection: ConnectionId,
    asked: &BTreeSet<ConnectionId>,
    lists: bool,
) -> Option<String> {
    if !lists {
        return Some(format!(
            "this connection did not list {} in its hello",
            capability.as_str()
        ));
    }
    if !asked.contains(&connection) {
        return Some(format!(
            "this connection was not asked to run {}",
            capability.as_str()
        ));
    }
    None
}

/// Where an open device call has been sent.
pub(crate) struct DeviceCall {
    /// From the declaration: one connection, or all that can.
    pub(crate) route: DeviceRoute,
    /// The connections holding it now.
    pub(crate) asked: BTreeSet<ConnectionId>,
    /// Fails the call when the declaration's timeout passes. Aborted when an
    /// answer lands first.
    pub(crate) timer: Option<tokio::task::AbortHandle>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn photo() -> CapabilityId {
        CapabilityId::new("take_photo").expect("capability name")
    }

    fn link(links: &mut Links) -> (ConnectionId, mpsc::Receiver<Envelope>) {
        let (tx, rx) = mpsc::channel(1);
        (links.add(tx), rx)
    }

    #[test]
    fn pinned_picks_the_newest_capable_connection_and_keeps_it() {
        let mut links = Links::default();
        let (old, _a) = link(&mut links);
        let (new, _b) = link(&mut links);
        let (_mute, _c) = link(&mut links);
        links.hello(old, vec![photo()]);
        links.hello(new, vec![photo()]);

        let mut asked = BTreeSet::new();
        assert_eq!(
            links.route(photo(), DeviceRoute::Pinned, &mut asked),
            vec![new]
        );
        assert!(
            links
                .route(photo(), DeviceRoute::Pinned, &mut asked)
                .is_empty(),
            "already pinned"
        );

        let (later, _d) = link(&mut links);
        links.hello(later, vec![photo()]);
        assert!(
            links
                .route(photo(), DeviceRoute::Pinned, &mut asked)
                .is_empty(),
            "a newcomer does not take over"
        );
        assert_eq!(asked, BTreeSet::from([new]));
    }

    #[test]
    fn pinned_moves_when_its_connection_goes_or_stops_listing() {
        let mut links = Links::default();
        let (old, _a) = link(&mut links);
        let (new, _b) = link(&mut links);
        links.hello(old, vec![photo()]);
        links.hello(new, vec![photo()]);
        let mut asked = BTreeSet::new();
        links.route(photo(), DeviceRoute::Pinned, &mut asked);

        links.remove(new);
        assert_eq!(
            links.route(photo(), DeviceRoute::Pinned, &mut asked),
            vec![old]
        );

        links.hello(old, vec![]);
        assert!(links
            .route(photo(), DeviceRoute::Pinned, &mut asked)
            .is_empty());
        assert!(asked.is_empty(), "nobody holds it now");
    }

    #[test]
    fn fan_out_reaches_every_capable_connection_once() {
        let mut links = Links::default();
        let (a, _a) = link(&mut links);
        let (b, _b) = link(&mut links);
        let (_mute, _c) = link(&mut links);
        links.hello(a, vec![photo()]);
        links.hello(b, vec![photo()]);

        let mut asked = BTreeSet::new();
        assert_eq!(
            links.route(photo(), DeviceRoute::FanOut, &mut asked),
            vec![a, b]
        );
        assert!(links
            .route(photo(), DeviceRoute::FanOut, &mut asked)
            .is_empty());

        let (d, _d) = link(&mut links);
        links.hello(d, vec![photo()]);
        assert_eq!(
            links.route(photo(), DeviceRoute::FanOut, &mut asked),
            vec![d]
        );
        assert_eq!(asked, BTreeSet::from([a, b, d]));
    }

    #[test]
    fn fan_out_refuses_an_answer_from_a_connection_that_was_never_asked() {
        let cap = photo();
        let connection = 2;
        let asked = BTreeSet::from([1]);
        let refusal = device_answer_refusal(cap, connection, &asked, true);
        assert_eq!(
            refusal.as_deref(),
            Some("this connection was not asked to run take_photo")
        );
    }

    #[test]
    fn an_answer_needs_the_listing_and_the_ask() {
        let cap = photo();
        let connection = 1;
        let asked = BTreeSet::from([connection]);

        assert_eq!(
            device_answer_refusal(cap, connection, &asked, false).as_deref(),
            Some("this connection did not list take_photo in its hello")
        );
        assert_eq!(
            device_answer_refusal(cap, 2, &asked, false).as_deref(),
            Some("this connection did not list take_photo in its hello"),
            "listing is checked before asked"
        );
        assert!(device_answer_refusal(cap, connection, &asked, true).is_none());
    }

    #[test]
    fn a_connection_whose_receiver_went_is_pruned() {
        let mut links = Links::default();
        let (a, rx) = link(&mut links);
        links.hello(a, vec![photo()]);
        drop(rx);
        assert!(links.prune());
        assert!(!links.any_can(photo()));
        assert!(
            !links.hello(a, vec![photo()]),
            "a pruned connection is gone"
        );
    }
}

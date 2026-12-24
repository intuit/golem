//! Capability names and their declarations.
//!
//! A [`CapabilityId`] is a name. What the name *means* — who may call it, what
//! it returns, whether it mutates, and how the reducer treats it — is the
//! [`CapabilityDecl`] registered under it. The core ships builders for the
//! capabilities it knows about, and a composition root may declare more;
//! neither kind is special to the reducer, which reads declarations rather
//! than recognising names.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::class::{Class, Trust};
use crate::types::grant::ScopeRule;

/// The name of a capability.
///
/// A snake_case identifier — `[a-z][a-z0-9_]*`, at most [`Self::MAX_LEN`]
/// bytes — held inline so the id stays `Copy` and needs no allocator, no
/// interner, and no global state. It is the tool name a model is offered and
/// the string the journal stores; both round-trip through [`Self::new`].
///
/// # An id is a name, not a meaning
///
/// This used to be a closed enum, and everything the harness needed to know
/// about a capability was looked up from the variant: which ones asked the
/// user, which ones delegated, which ones mutated. That made the set of
/// callable capabilities the set of variants, and adding one to a binary
/// meant adding one to this crate. Now the meaning lives on the
/// [`CapabilityDecl`], and the reducer, the policies, and the executor read
/// it from the registry a root actually linked. A name nothing registered is
/// still unreachable — [`crate::capabilities::Registry::parse`] refuses it —
/// which is the containment property that mattered about the enum.
///
/// The built-in names are associated constants with the spelling their
/// variants had, so `CapabilityId::ApplyPatch` still reads and still matches.
///
/// ```
/// use golem_core::types::CapabilityId;
///
/// let id = CapabilityId::new("web_search")?;
/// assert_eq!(id.as_str(), "web_search");
/// assert_eq!(CapabilityId::new("apply_patch")?, CapabilityId::ApplyPatch);
/// assert!(CapabilityId::new("Web Search").is_err());
/// # Ok::<(), golem_core::types::InvalidCapabilityName>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapabilityId {
    len: u8,
    bytes: [u8; Self::MAX_LEN],
}

/// Why a string is not a [`CapabilityId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InvalidCapabilityName {
    /// Nothing between the quotes.
    #[error("a capability name cannot be empty")]
    Empty,
    /// Longer than [`CapabilityId::MAX_LEN`] bytes.
    #[error("a capability name is at most {} bytes", CapabilityId::MAX_LEN)]
    TooLong,
    /// A byte outside `[a-z0-9_]`, or a first byte outside `[a-z]`.
    #[error("a capability name is snake_case: [a-z][a-z0-9_]*")]
    NotSnakeCase,
}

impl CapabilityId {
    /// The longest name accepted, in bytes.
    ///
    /// Long enough for `search_customer_transactions`; short enough that the
    /// id stays a cheap `Copy` and a model's tool list stays legible.
    pub const MAX_LEN: usize = 48;

    /// A validated name. See the type docs for the grammar.
    pub fn new(name: &str) -> Result<Self, InvalidCapabilityName> {
        match Self::check(name.as_bytes()) {
            Ok(()) => Ok(Self::from_bytes(name.as_bytes())),
            Err(e) => Err(e),
        }
    }

    /// A built-in name, checked at compile time.
    ///
    /// For the associated constants below and for a root that wants its own
    /// as a `const`. An invalid literal fails the build rather than a test.
    pub const fn from_static(name: &'static str) -> Self {
        if Self::check(name.as_bytes()).is_err() {
            panic!("not a capability name: use [a-z][a-z0-9_]*, at most MAX_LEN bytes");
        }
        Self::from_bytes(name.as_bytes())
    }

    const fn check(bytes: &[u8]) -> Result<(), InvalidCapabilityName> {
        if bytes.is_empty() {
            return Err(InvalidCapabilityName::Empty);
        }
        if bytes.len() > Self::MAX_LEN {
            return Err(InvalidCapabilityName::TooLong);
        }
        if !bytes[0].is_ascii_lowercase() {
            return Err(InvalidCapabilityName::NotSnakeCase);
        }
        let mut i = 1;
        while i < bytes.len() {
            let b = bytes[i];
            if !(b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_') {
                return Err(InvalidCapabilityName::NotSnakeCase);
            }
            i += 1;
        }
        Ok(())
    }

    /// `bytes` must already have passed [`Self::check`].
    const fn from_bytes(bytes: &[u8]) -> Self {
        let mut out = [0u8; Self::MAX_LEN];
        let mut i = 0;
        while i < bytes.len() {
            out[i] = bytes[i];
            i += 1;
        }
        Self {
            // `check` bounded the length to MAX_LEN, which fits a u8.
            #[allow(clippy::cast_possible_truncation)]
            len: bytes.len() as u8,
            bytes: out,
        }
    }

    /// The name: what config selects by, what the journal stores, and what
    /// a model is offered as the tool's name.
    pub fn as_str(&self) -> &str {
        // Only ASCII went in, so this cannot fail; the fallback is for the
        // type system, not for a case that occurs.
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// The capabilities this crate ships builders for.
///
/// Spelled like the enum variants they replaced, so existing call sites and
/// `match` arms read unchanged. They are names and nothing more: two roots
/// may declare `apply_patch` differently, and the reducer will treat each as
/// its own root declared it.
#[allow(non_upper_case_globals)]
impl CapabilityId {
    /// Generic knowledge search.
    pub const Search: Self = Self::from_static("search");
    /// Documentation search pack.
    pub const SearchDocs: Self = Self::from_static("search_docs");
    /// Help center search.
    pub const SearchHelp: Self = Self::from_static("search_help");
    /// Issue tracker search.
    pub const SearchIssues: Self = Self::from_static("search_issues");
    /// Tax domain: return summary retrieval.
    pub const GetReturnSummary: Self = Self::from_static("get_return_summary");
    /// Tax domain: line-item explanation.
    pub const ExplainLine: Self = Self::from_static("explain_line");
    /// Tax domain: year-over-year comparison.
    pub const CompareYears: Self = Self::from_static("compare_years");
    /// Tax domain: start an amendment flow.
    pub const StartAmendment: Self = Self::from_static("start_amendment");
    /// Tax domain: file an amendment (principal-gated in registration).
    pub const FileAmendment: Self = Self::from_static("file_amendment");
    /// Tax domain: escalate to a human expert.
    pub const EscalateToExpert: Self = Self::from_static("escalate_to_expert");
    /// Workspace pack: read files within scope.
    pub const ReadFiles: Self = Self::from_static("read_files");
    /// Workspace pack: apply a patch to a draft.
    pub const ApplyPatch: Self = Self::from_static("apply_patch");
    /// Workspace pack: preview changes.
    pub const Preview: Self = Self::from_static("preview");
    /// Workspace pack: promote a build (principal only).
    pub const PromoteBuild: Self = Self::from_static("promote_build");
    /// Workspace pack: run tests in the sandbox.
    pub const RunTests: Self = Self::from_static("run_tests");
    /// Workspace pack: label an issue.
    pub const LabelIssue: Self = Self::from_static("label_issue");
    /// Tax domain: file summary generation.
    pub const FileSummary: Self = Self::from_static("file_summary");
    /// Ask the user a question; suspends without a typed gate.
    pub const AskUser: Self = Self::from_static("ask_user");
    /// Delegate a sub-task to a child session.
    pub const Delegate: Self = Self::from_static("delegate");
    /// Execute code inside a sandbox with nested dispatch.
    pub const RunCode: Self = Self::from_static("run_code");
    /// Internal closure helper for composition runtimes.
    pub const Closure: Self = Self::from_static("closure");
    /// Load one authored skill's body from the session's context source.
    ///
    /// Declared [`Trust::Trusted`] by `pack_context::load_skill` — a skill is
    /// operator-authored prose, not external text, and an untrusted
    /// declaration would taint the session and refuse every later mutation.
    pub const LoadSkill: Self = Self::from_static("load_skill");
    /// Find and load deferred tools.
    pub const SearchTools: Self = Self::from_static("search_tools");
    /// Read one earlier row of this session in full, by its `r:<seq>`
    /// reference.
    ///
    /// Declared [`Trust::Trusted`] by `pack_context::expand` for the same
    /// reason as [`Self::LoadSkill`]: it returns nothing the session has not
    /// already folded, so whatever taint that row carried is already joined
    /// into the session label. See `crate::window`.
    pub const Expand: Self = Self::from_static("expand");
    /// Move the soft compaction boundary to just before the reply that called this.
    pub const FoldContext: Self = Self::from_static("fold_context");
    /// Propose a team convention note for principal review (writes nothing to the store).
    pub const ProposeNote: Self = Self::from_static("propose_note");
    /// Principal-initiated write of one `convention` entry into the org knowledge store.
    pub const PromoteNote: Self = Self::from_static("promote_note");
    /// Start a fresh task boundary in a long-lived session (principal-only).
    pub const NewTask: Self = Self::from_static("new_task");

    /// Every built-in name, for witnesses that want to cover them all.
    ///
    /// Not the set of what is callable — that is whatever a root registered,
    /// and [`crate::capabilities::Registry::iter`] answers it.
    pub const BUILT_IN: &'static [Self] = &[
        Self::Search,
        Self::SearchDocs,
        Self::SearchHelp,
        Self::SearchIssues,
        Self::GetReturnSummary,
        Self::ExplainLine,
        Self::CompareYears,
        Self::StartAmendment,
        Self::FileAmendment,
        Self::EscalateToExpert,
        Self::ReadFiles,
        Self::ApplyPatch,
        Self::Preview,
        Self::PromoteBuild,
        Self::RunTests,
        Self::LabelIssue,
        Self::FileSummary,
        Self::AskUser,
        Self::Delegate,
        Self::RunCode,
        Self::Closure,
        Self::LoadSkill,
        Self::SearchTools,
        Self::Expand,
        Self::FoldContext,
        Self::ProposeNote,
        Self::PromoteNote,
        Self::NewTask,
    ];
}

impl fmt::Debug for CapabilityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for CapabilityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl PartialOrd for CapabilityId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CapabilityId {
    /// By name, so a registry lists in the order a person would.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Serialize for CapabilityId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CapabilityId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        Self::new(&name).map_err(serde::de::Error::custom)
    }
}

impl std::str::FromStr for CapabilityId {
    type Err = InvalidCapabilityName;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

/// How the session's control flow treats a capability.
///
/// This is what the reducer used to learn by recognising a name. It is a
/// property of the declaration so that a root can register a capability the
/// core has never heard of and have the fold treat it correctly — a second
/// "ask the user" tool parks the turn on a question exactly as `ask_user`
/// does, because it says so here, not because of what it is called.
///
/// Most capabilities are [`Behavior::Tool`]. The others each change one
/// decision the reducer makes, named on the variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Behavior {
    /// Dispatched, its result folded, and nothing else follows from it.
    #[default]
    Tool,
    /// Ends the turn with a question. A successful result sets
    /// `question_pending`, the session suspends until a user message, and a
    /// background result landing meanwhile does not reopen the turn.
    /// Never composable inside a program.
    AsksUser,
    /// Runs a sub agent whose report arrives later. A turn left with only
    /// these outstanding parks (`SuspendCause::Background`) instead of
    /// reopening, and the report wakes it.
    Delegates,
    /// Runs a program that dispatches other capabilities from inside. The
    /// policy inspects its arguments for quality-signal writes, and it may not
    /// itself be nested.
    Composes,
}

/// Who may initiate a capability at dispatch time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Initiator {
    /// Only the model may call via tool dispatch.
    Model,
    /// Only a principal may call via [`crate::types::EventBody::Invoke`].
    Principal,
    /// Either path is allowed.
    Either,
}

impl Initiator {
    /// Whether model tool dispatch is permitted.
    pub fn allows_model(self) -> bool {
        matches!(self, Self::Model | Self::Either)
    }

    /// Whether principal invoke is permitted.
    pub fn allows_principal(self) -> bool {
        matches!(self, Self::Principal | Self::Either)
    }
}

/// Whether a model-chosen write from an untrusted context may be put to the
/// principal instead of refused.
///
/// Ordered narrowest first, so the setting in force is the smaller of the
/// declaration and any operator override ([`crate::policies::Policy::effective`]).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Approval {
    /// Refused, with no question asked.
    #[default]
    Refuse,
    /// Put to the principal, who approves or declines this one call.
    Ask,
    /// As [`Approval::Ask`], and the principal may turn on auto mode for the
    /// capability, which approves its later calls in this session unasked.
    AskOrAuto,
}

/// Run by a connected client rather than a handler on the server.
///
/// The session sends each call to a connection that listed the capability
/// in its `Hello`, and journals that connection's answer as the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    /// Which connections are asked.
    pub route: DeviceRoute,
    /// How long a call may stay open before it fails. `None` waits for an
    /// answer or a cancel.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Which connections a device call is sent to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceRoute {
    /// One connection: the most recently attached one that can run it. It
    /// keeps the call until it drops or stops listing the capability.
    Pinned,
    /// Every connection that can run it. The first answer wins.
    FanOut,
}

/// Registration record for one capability.
///
/// Each field is enforced at exactly one point in the harness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityDecl {
    /// Registered capability id.
    pub id: CapabilityId,
    /// How the reducer treats calls to it. See [`Behavior`].
    #[serde(default)]
    pub behavior: Behavior,
    /// Who may initiate calls.
    pub initiator: Initiator,
    /// Whether calls mutate external state. Mutating calls are not run one
    /// at a time on that account; see [`serial`](Self::serial).
    pub mutating: bool,
    /// Whether the call may be moved to the background set.
    pub backgroundable: bool,
    /// Default trust for outputs; `Untrusted` wraps in `derive()`.
    pub trust: Trust,
    /// Highest data class the capability may return.
    pub classification: Class,
    /// Whether the capability may be invoked from inside `run_code`.
    pub composable: bool,
    /// Whether a call refused for untrusted control may be put to the
    /// principal instead. See [`Approval`].
    #[serde(default)]
    pub approval: Approval,
    /// Whether a call sends data out of the session: a fetch, an email.
    /// It meets the untrusted-control rule as a write does, and nothing else
    /// [`mutating`](Self::mutating) means.
    #[serde(default)]
    pub egress: bool,
    /// What a yes to a held call may remember. See [`ScopeRule`].
    #[serde(default)]
    pub scope: Option<ScopeRule>,
    /// Calls to capabilities naming the same group run one at a time, in the
    /// order they were dispatched; a call waits until the group's earlier
    /// call has finished. For a read that must see a write the model asked
    /// for in the same response. `None` runs calls as soon as they arrive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial: Option<String>,
    /// How many calls to this capability one model response may run. Calls
    /// past it in the same response are answered as failed without running.
    /// `Some(1)` suits a capability whose every call replaces the last, such
    /// as one that draws a single card. `None` runs every call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_per_response: Option<u32>,
    /// Whether a connected client runs this, and how its calls are routed.
    /// `None` for a capability a handler on the server runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<Device>,
    /// Capability that returns what this write stores, when every model reads
    /// it back untrusted. When set and the named capability is registered,
    /// non-mutating, not egress, and `Trust::Untrusted`, this write does not
    /// meet the untrusted-control rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_back: Option<CapabilityId>,
}

impl CapabilityDecl {
    /// Sensible defaults for a newly registered capability: an ordinary
    /// model-initiated tool, non-mutating, trusted, operational, composable.
    pub fn new(id: CapabilityId) -> Self {
        Self {
            id,
            behavior: Behavior::Tool,
            initiator: Initiator::Model,
            mutating: false,
            backgroundable: false,
            trust: Trust::Trusted,
            classification: Class::Operational,
            composable: true,
            approval: Approval::Refuse,
            egress: false,
            scope: None,
            serial: None,
            max_per_response: None,
            device: None,
            read_back: None,
        }
    }

    /// Validate registration invariants before witness tests run.
    pub fn validate_registration(&self) -> Result<(), RegistrationError> {
        if self.composable && self.initiator == Initiator::Principal {
            return Err(RegistrationError::ComposablePrincipal);
        }
        if self.composable && self.behavior == Behavior::AsksUser {
            return Err(RegistrationError::ComposableAskUser);
        }
        if self.device.is_some() && self.composable {
            return Err(RegistrationError::ComposableDevice);
        }
        if self.device.is_some() && self.behavior != Behavior::Tool {
            return Err(RegistrationError::DeviceNotATool);
        }
        if self.approval != Approval::Refuse && !(self.mutating || self.egress) {
            return Err(RegistrationError::ApprovalWithoutMutation);
        }
        if self.approval != Approval::Refuse && !self.initiator.allows_principal() {
            return Err(RegistrationError::ApprovalWithoutPrincipal);
        }
        match &self.scope {
            Some(_) if self.approval == Approval::Refuse => {
                return Err(RegistrationError::ScopeWithoutApproval);
            }
            Some(ScopeRule::Entity { record, .. }) if record.is_empty() => {
                return Err(RegistrationError::ScopeRecordMissing);
            }
            _ => {}
        }
        if self.max_per_response == Some(0) {
            return Err(RegistrationError::NoCallsPerResponse);
        }
        Ok(())
    }
}

/// Registration-time invariant violation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationError {
    /// Principal-only capabilities cannot be composable inside `run_code`.
    ComposablePrincipal,
    /// A capability that asks the user cannot be nested inside a program:
    /// there is no one to answer from inside `run_code`.
    ComposableAskUser,
    /// A device capability cannot be nested inside a program: a program
    /// runs on the server and cannot wait on a phone.
    ComposableDevice,
    /// A device capability must be a plain tool. A question is answered by
    /// a user message, a sub agent is a session, and a program runs here.
    DeviceNotATool,
    /// Approval was declared on a capability that neither writes nor sends
    /// anything out. Only those meet the untrusted-control rule, so there is
    /// nothing to ask.
    ApprovalWithoutMutation,
    /// Approval was declared on a capability a principal may not initiate.
    /// An approved call runs as the principal's own choice, so it has to be
    /// one they could have made.
    ApprovalWithoutPrincipal,
    /// A scope was declared on a capability whose approval is `Refuse`.
    /// Nothing is ever asked, so nothing can be remembered.
    ScopeWithoutApproval,
    /// An entity scope names no record field.
    ScopeRecordMissing,
    /// `max_per_response` is zero. A capability no response may call is not
    /// one to offer the model.
    NoCallsPerResponse,
    /// The declared class is below the floor its pack set.
    ///
    /// A pack that knows its capability returns a tax return declares the
    /// floor with it; a later `.classification(Operational)` on that builder
    /// is the mistake this names.
    BelowClassFloor,
    /// A closure tool was registered against a declaration classified above
    /// [`Class::Operational`].
    ///
    /// A closure returns an inline `String`, so it has no way to journal a
    /// payload by reference. Registering one here would downgrade regulated
    /// data to operational inline text.
    ClosureAboveOperational,
    /// Duplicate id in the registration table.
    Duplicate(CapabilityId),
    /// Config referenced a name not in the registry.
    UnknownName,
}

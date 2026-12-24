//! Authored context from a flat folder of Markdown.
//!
//! One `*.md` file per item, in one directory, with no recursion. The
//! [`ContextId`] is the filename stem, the name and description come from
//! `---`-fenced frontmatter, and the body is everything after the fence.
//!
//! # A formatting slip must not hide an item
//!
//! A file with no frontmatter is offered with its stem as the name and an
//! empty description, rather than skipped. An item that is invisible because
//! someone forgot a fence is worse than one that routes badly: the second is
//! a bad answer and the first is a missing feature nobody can see.
//!
//! By the same rule, a directory that is not there lists empty rather than
//! failing — a deployment offering nothing should need no `mkdir` — and one
//! unreadable file is skipped by [`ContextPort::list`] instead of taking the
//! whole list down with it.
//!
//! # The directory comes from the composer
//!
//! Never from the environment. Reading `GOLEM_SKILLS_DIR` is a binary's job;
//! this adapter is handed a path.
//!
//! # Nothing here follows a symlink
//!
//! [`ContextDir::path_for`] keeps a crafted *id* inside the directory, which
//! is a different question from keeping the *directory* honest: a symlink is
//! one ordinary component and resolves wherever it points. An item that is a
//! symlink is skipped by [`ContextPort::list`] and refused by `get` and
//! `put`, so neither a read nor a write leaves the directory it was given.
//! `put` matters most — this store also holds the write-once resolution
//! bytes a journalled hash names, and following a link there would let
//! someone else choose the file Golem overwrites.
//!
//! # A reader sees one whole item
//!
//! `put` writes beside the item and renames over it, so a concurrent `get`
//! returns the old body or the new one. Writing in place empties the file
//! first, and a pin read back in that instant fails its hash: two sessions
//! pinning the same scope write the same id at once.
//!
//! A rename replaces the file, so an item keeps only what `put` copies
//! across: its mode and, on Unix, its group. Owner, ACLs and other extended
//! attributes come from the new file. A deployment that controls access to
//! items with an ACL puts a default ACL on the directory, which every new
//! file inherits; per-item ACLs do not survive a `put`.

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use golem_core::context::{ContextError, ContextId, ContextMeta, ContextPort, ContextStore};

/// The extension every item carries.
const EXT: &str = "md";

/// A source backed by one flat directory.
#[derive(Clone, Debug)]
pub struct ContextDir {
    dir: PathBuf,
}

/// Construct a source over `dir`. See [`ContextDir`].
pub fn context_dir(dir: PathBuf) -> ContextDir {
    ContextDir::new(dir)
}

impl ContextDir {
    /// A source over one directory, which need not exist yet.
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// Where an id lives, or `None` if this source cannot hold it.
    ///
    /// An id reaches the filesystem here, and a caller may have taken one from
    /// a text box or a URL. One ordinary component whose text is the whole id,
    /// or nothing: `..` and `a/b` are refused rather than resolved.
    fn path_for(&self, id: &ContextId) -> Option<PathBuf> {
        let raw = id.as_str();
        let mut parts = Path::new(raw).components();
        let Some(Component::Normal(only)) = parts.next() else {
            return None;
        };
        if parts.next().is_some() || only.to_str() != Some(raw) {
            return None;
        }
        Some(self.dir.join(format!("{raw}.{EXT}")))
    }
}

/// Whether `path` is a symlink, and so not this source's to read or write.
///
/// `symlink_metadata` does not follow the link, which is the whole point. A
/// path that cannot be stat'ed at all is not a symlink as far as this says:
/// the caller's own `read` or `write` reports that failure with a better
/// reason than this could.
fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// The refusal a planted symlink gets, named the same way in all three
/// methods so an operator sees one message for one cause.
fn planted(path: &Path) -> ContextError {
    ContextError::Unavailable(format!(
        "{} is a symlink; this source does not follow links out of its directory",
        path.display()
    ))
}

/// Tells apart the temporary files one process writes at once.
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to `path` so a concurrent reader sees the old file or the
/// new one, never part of either.
///
/// The temporary file sits beside `path` so the rename stays on one
/// filesystem. It starts with `.` and ends in `.tmp` so
/// [`ContextPort::list`] never offers it, and it carries no part of the id:
/// an id whose `{id}.md` already fills the filename limit would otherwise
/// stop saving. `create_new` opens nothing that is already there, a planted
/// link included.
///
/// An existing item keeps its group and permissions, as it did when `put`
/// wrote in place: the temporary file starts private, so the item's own group
/// and mode are copied across before the rename. New items are private on
/// Unix. Both are read with `symlink_metadata` so a link's are never taken for
/// the item's. Nothing else carries over; see the module docs.
fn replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    replace_with_names(path, bytes, || {
        path.with_file_name(format!(
            ".{}-{}.tmp",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ))
    })
}

/// Create private from the outset: changing permissions after open would
/// allow another user to retain a readable file handle before the write.
fn open_temporary(tmp: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(tmp)
}

fn replace_with_names(
    path: &Path,
    bytes: &[u8],
    mut next: impl FnMut() -> PathBuf,
) -> std::io::Result<()> {
    loop {
        let tmp = next();
        match open_temporary(&tmp) {
            Ok(file) => return write_temporary(path, &tmp, file, bytes),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
fn replace_via(path: &Path, tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let file = open_temporary(tmp)?;
    write_temporary(path, tmp, file, bytes)
}

fn write_temporary(
    path: &Path,
    tmp: &Path,
    mut file: fs::File,
    bytes: &[u8],
) -> std::io::Result<()> {
    let written = file
        .write_all(bytes)
        .and_then(|()| match fs::symlink_metadata(path) {
            Ok(old) if !old.file_type().is_symlink() => {
                keep_group(&file, &old).and_then(|()| file.set_permissions(old.permissions()))
            }
            _ => Ok(()),
        })
        .and_then(|()| {
            drop(file);
            fs::rename(tmp, path)
        });
    if written.is_err() {
        let _ = fs::remove_file(tmp);
    }
    written
}

/// Give the temporary file the group of the item it replaces. Before the
/// mode, because changing the group can clear set-id bits. A writer outside
/// that group cannot, and the `put` fails with the item untouched rather
/// than publish it to the writer's group.
#[cfg(unix)]
fn keep_group(file: &fs::File, old: &fs::Metadata) -> std::io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    std::os::unix::fs::fchown(file, None, Some(old.gid()))
}

#[cfg(not(unix))]
fn keep_group(_: &fs::File, _: &fs::Metadata) -> std::io::Result<()> {
    Ok(())
}

impl ContextPort for ContextDir {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some(EXT) {
                continue;
            }
            // `DirEntry::file_type` reports the entry itself, not its target.
            if entry.file_type().is_ok_and(|t| t.is_symlink()) {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let front = parse_front_matter(stem, &raw);
            out.push(ContextMeta {
                id: ContextId::new(stem),
                name: front.name,
                description: front.description,
                requires: front.requires,
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        let Some(path) = self.path_for(id) else {
            return Err(ContextError::NotFound(id.clone()));
        };
        if is_symlink(&path) {
            return Err(planted(&path));
        }
        let raw = fs::read_to_string(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ContextError::NotFound(id.clone()),
            _ => ContextError::Unavailable(e.to_string()),
        })?;
        Ok(parse_front_matter(id.as_str(), &raw).body)
    }
}

impl ContextStore for ContextDir {
    /// Write `body` under `id`, creating the directory if it is not there.
    ///
    /// A fence is written even though there is no metadata to put in it, so
    /// that a body which itself begins with `---` survives:
    /// [`ContextPort::get`] strips the one fence written here and returns the
    /// rest verbatim. The name is the id, which is the same answer a file with
    /// no frontmatter gets.
    fn put(&self, id: &ContextId, body: &str) -> Result<(), ContextError> {
        let Some(path) = self.path_for(id) else {
            return Err(ContextError::NotFound(id.clone()));
        };
        fs::create_dir_all(&self.dir).map_err(|e| ContextError::Unavailable(e.to_string()))?;
        // Checked after the directory exists and immediately before the
        // write. There is still no lock here: this refuses the planted link
        // an operator or an attacker left behind, not a race against one
        // being created in the same instant.
        if is_symlink(&path) {
            return Err(planted(&path));
        }
        let file = format!("---\nname: {}\n---\n{}\n", id.as_str(), body);
        replace(&path, file.as_bytes()).map_err(|e| ContextError::Unavailable(e.to_string()))
    }
}

/// Parsed frontmatter and body from a markdown item file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontMatter {
    /// Display name from frontmatter, or the file stem when absent.
    pub name: String,
    /// Short description for listings.
    pub description: String,
    /// Tool names required before this item may load.
    pub requires: Vec<String>,
    /// Markdown body after the fence.
    pub body: String,
    /// Whether a closing `---` fence was found after the opening one.
    pub fenced: bool,
}

/// Split `---`-fenced frontmatter from the body.
///
/// Returns the name, description, `requires`, and body, defaulting the name to
/// `stem` and the description to empty. A file with no opening fence, or no
/// closing one, is all body — which is what keeps a formatting slip from
/// hiding an item.
///
/// Parsed by hand rather than with a YAML crate: three keys do not earn
/// a dependency, and the keys this reads are the only ones that mean anything
/// here. An unrecognised key is ignored rather than rejected.
pub fn parse_front_matter(stem: &str, raw: &str) -> FrontMatter {
    let mut name = stem.to_string();
    let mut description = String::new();
    let mut requires = Vec::new();

    let after_open = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"));
    let Some(after_open) = after_open else {
        return FrontMatter {
            name,
            description,
            requires,
            body: without_last_newline(raw).to_string(),
            fenced: false,
        };
    };
    // The first `\n---` after the opening fence closes it. Frontmatter is
    // `key: value` lines, so it cannot contain one.
    let Some(close) = after_open.find("\n---") else {
        return FrontMatter {
            name,
            description,
            requires,
            body: without_last_newline(raw).to_string(),
            fenced: false,
        };
    };
    let (front, rest) = after_open.split_at(close);

    for line in front.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .to_string();
        match key.trim() {
            // An empty `name:` falls back to the stem rather than to nothing.
            "name" if !value.is_empty() => name = value,
            "description" => description = value,
            "requires" => requires = parse_list(line.split_once(':').map_or("", |(_, v)| v)),
            _ => {}
        }
    }

    // Undo exactly what `put` added — the newline that ends the closing fence
    // and the single one appended after the body — and nothing else. Trimming
    // freely here made `get` return something other than what was stored: a
    // cosmetic difference for a hand-written skill, and a broken pin for
    // `src/resolution.rs`, which keys a prompt by the hash of its own bytes
    // and then cannot verify what it reads back.
    let rest = rest.strip_prefix("\n---").unwrap_or(rest);
    let rest = rest
        .strip_prefix("\r\n")
        .or_else(|| rest.strip_prefix('\n'))
        .unwrap_or(rest);
    FrontMatter {
        name,
        description,
        requires,
        body: without_last_newline(rest).to_string(),
        fenced: true,
    }
}

/// `[a, "b", c]` or `a, b` as names. Blank entries are dropped.
fn parse_list(value: &str) -> Vec<String> {
    let value = value.trim();
    let inner = value
        .strip_prefix('[')
        .and_then(|v| v.strip_suffix(']'))
        .unwrap_or(value);
    inner
        .split(',')
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// `text` without one trailing line ending, if it has one.
fn without_last_newline(text: &str) -> &str {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use golem_core::context::conformance::{context_suite, offers_nothing, BODY_MARKER};

    fn write(dir: &Path, name: &str, body: &str) {
        fs::write(dir.join(name), body).unwrap();
    }

    #[test]
    fn parse_front_matter_reads_a_fenced_file_and_marks_an_unfenced_one() {
        let fenced = parse_front_matter(
            "s",
            "---\nname: N\ndescription: D\nrequires: [a, b]\n---\nbody\n",
        );
        assert_eq!(fenced.name, "N");
        assert_eq!(fenced.description, "D");
        assert_eq!(fenced.requires, vec!["a", "b"]);
        assert_eq!(fenced.body, "body");
        assert!(fenced.fenced);

        let plain = parse_front_matter("s", "no fence here\n");
        assert!(!plain.fenced);
        assert_eq!(plain.body, "no fence here");
    }

    #[test]
    fn requires_is_read_as_a_list_of_tool_names() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "bi.md",
            "---\nname: BI\ndescription: Reports.\nrequires: [bi_plan, \"run_report\", run_kpi]\n---\nbody\n",
        );
        write(
            dir.path(),
            "bare.md",
            "---\nname: Bare\nrequires: bi_plan\n---\nbody\n",
        );
        write(dir.path(), "none.md", "---\nname: None\n---\nbody\n");
        let listed = context_dir(dir.path().to_path_buf()).list().unwrap();
        let by_id = |id: &str| {
            listed
                .iter()
                .find(|m| m.id == ContextId::new(id))
                .unwrap()
                .requires
                .clone()
        };
        assert_eq!(by_id("bi"), vec!["bi_plan", "run_report", "run_kpi"]);
        assert_eq!(by_id("bare"), vec!["bi_plan"]);
        assert!(by_id("none").is_empty());
    }

    #[test]
    fn the_body_does_not_change_when_requires_is_present() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "bi.md",
            "---\nname: BI\nrequires: [a]\n---\nthe body\n",
        );
        assert_eq!(
            context_dir(dir.path().to_path_buf())
                .get(&ContextId::new("bi"))
                .unwrap(),
            "the body"
        );
    }

    #[test]
    fn frontmatter_supplies_the_name_and_description() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "plan-mode.md",
            "---\nname: Plan mode\ndescription: Plan before writing. Use when asked to build.\n---\nAsk one question at a time.\n",
        );
        let source = context_dir(dir.path().to_path_buf());

        let listed = source.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, ContextId::new("plan-mode"));
        assert_eq!(listed[0].name, "Plan mode");
        assert_eq!(
            listed[0].description,
            "Plan before writing. Use when asked to build."
        );
        assert_eq!(
            source.get(&ContextId::new("plan-mode")).unwrap(),
            "Ask one question at a time."
        );
    }

    /// A description often contains a colon, which is the case a naive split
    /// on every colon gets wrong.
    #[test]
    fn a_value_may_contain_a_colon_and_may_be_quoted() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "x.md",
            "---\nname: \"Plan: first\"\ndescription: 'Use when: asked'\n---\nbody\n",
        );
        let listed = context_dir(dir.path().to_path_buf()).list().unwrap();
        assert_eq!(listed[0].name, "Plan: first");
        assert_eq!(listed[0].description, "Use when: asked");
    }

    /// The rule that matters most: a slip costs routing quality, never
    /// visibility.
    #[test]
    fn a_file_without_frontmatter_is_still_offered() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "notes.md", "just prose, no fence\n");
        let source = context_dir(dir.path().to_path_buf());

        let listed = source.list().unwrap();
        assert_eq!(listed[0].name, "notes", "the stem is the fallback name");
        assert_eq!(listed[0].description, "");
        assert_eq!(
            source.get(&ContextId::new("notes")).unwrap(),
            "just prose, no fence"
        );
    }

    /// An unterminated fence is prose, not an error. The alternative is a file
    /// that reads as empty because of one missing line.
    #[test]
    fn an_unclosed_fence_is_read_as_body() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "broken.md",
            "---\nname: Broken\nbody with no close\n",
        );
        let source = context_dir(dir.path().to_path_buf());
        assert_eq!(source.list().unwrap()[0].name, "broken");
        assert!(source
            .get(&ContextId::new("broken"))
            .unwrap()
            .contains("body with no close"));
    }

    #[test]
    fn a_missing_directory_offers_nothing() {
        let dir = tempfile::tempdir().unwrap();
        offers_nothing(&context_dir(dir.path().join("not-created")));
    }

    #[test]
    fn an_empty_directory_offers_nothing() {
        let dir = tempfile::tempdir().unwrap();
        offers_nothing(&context_dir(dir.path().to_path_buf()));
    }

    /// One bad file must not take the whole list down with it — and `get` must
    /// not call it absent, because "not there" and "there but unreadable" are
    /// different problems for whoever has to fix them.
    ///
    /// Unix only. Mode `000` is meaningless as root (or with
    /// `CAP_DAC_OVERRIDE`): the kernel still serves the bytes, which is how
    /// the Jenkins `rust` container runs this suite. When the fixture cannot
    /// produce a failed read, the claim about skipping one is not being
    /// tested and the test returns rather than asserting a lie.
    #[test]
    #[cfg(unix)]
    fn an_unreadable_file_is_skipped_by_list_and_unavailable_from_get() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "readable.md", "fine");
        write(dir.path(), "locked.md", "secret");
        let locked = dir.path().join("locked.md");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        // Put the mode back before the tempdir drops. Non-root cannot remove
        // a mode-000 file, and a cleanup panic would mask a real assertion.
        struct Restore(PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o600));
            }
        }
        let _restore = Restore(locked.clone());

        if fs::read_to_string(&locked).is_ok() {
            return;
        }

        let source = context_dir(dir.path().to_path_buf());

        let listed = source.list().unwrap();
        assert_eq!(listed.len(), 1, "an unreadable file was offered");
        assert_eq!(listed[0].id, ContextId::new("readable"));

        let err = source.get(&ContextId::new("locked")).unwrap_err();
        assert!(matches!(err, ContextError::Unavailable(_)), "{err:?}");
    }

    #[test]
    fn files_that_are_not_markdown_are_not_items() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "notes.txt", "not an item");
        write(dir.path(), "README", "not an item");
        write(dir.path(), "real.md", "an item");
        let listed = context_dir(dir.path().to_path_buf()).list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, ContextId::new("real"));
    }

    /// An id from a text box must not become a path. `get` refuses rather than
    /// resolving, and the refusal is the ordinary miss so no caller learns
    /// whether the escape would have existed.
    #[test]
    fn an_id_that_is_not_one_component_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        for bad in ["../secret", "a/b", "..", ".", "", "/etc/passwd"] {
            let err = source.get(&ContextId::new(bad)).unwrap_err();
            assert!(
                matches!(err, ContextError::NotFound(_)),
                "{bad:?} was {err:?}"
            );
        }
    }

    /// The case the list above cannot prove: a nested id is refused because
    /// the shape is wrong, not because the file was absent. Without a target
    /// that exists, `a/b` passes for the wrong reason and the component check
    /// can be deleted with every test still green.
    #[test]
    fn a_nested_id_is_refused_even_when_the_file_is_there() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("sub")).unwrap();
        write(dir.path(), "sub/leak.md", "should not be reachable");
        let source = context_dir(dir.path().to_path_buf());

        let err = source.get(&ContextId::new("sub/leak")).unwrap_err();
        assert!(matches!(err, ContextError::NotFound(_)), "{err:?}");
        assert!(
            source.list().unwrap().is_empty(),
            "a nested file was offered; this source does not recurse"
        );
    }

    #[test]
    fn it_meets_the_context_contract() {
        let dir = tempfile::tempdir().unwrap();
        let expected: Vec<(ContextId, String)> = vec![
            (ContextId::new("a-first"), format!("first, {BODY_MARKER}")),
            (ContextId::new("b-second"), format!("second, {BODY_MARKER}")),
        ];
        // Written in reverse, because `read_dir` order is not sorted order and
        // the contract says the list is.
        write(
            dir.path(),
            "b-second.md",
            &format!(
                "---\nname: Second\ndescription: The second.\n---\n{}\n",
                expected[1].1
            ),
        );
        write(
            dir.path(),
            "a-first.md",
            &format!(
                "---\nname: First\ndescription: The first.\n---\n{}\n",
                expected[0].1
            ),
        );

        context_suite(&context_dir(dir.path().to_path_buf()), &expected);
    }

    /// And exactly the body, whitespace included. `src/resolution.rs` stores a
    /// pinned prompt under the hash of its own bytes, so a newline this
    /// adapter adds or removes on the way through is a pin that no longer
    /// verifies.
    #[test]
    fn this_store_returns_what_it_was_given() {
        let dir = tempfile::tempdir().unwrap();
        golem_core::context::conformance::stores_what_it_is_given(&context_dir(
            dir.path().to_path_buf(),
        ));
    }

    #[test]
    fn a_body_put_is_the_body_got() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("role");

        source.put(&id, "You answer questions.").unwrap();
        assert_eq!(source.get(&id).unwrap(), "You answer questions.");

        source.put(&id, "Replaced.").unwrap();
        assert_eq!(source.get(&id).unwrap(), "Replaced.", "put replaces");

        let listed = source.list().unwrap();
        assert_eq!(listed.len(), 1, "put created one item, not two");
        assert_eq!(listed[0].name, "role");
    }

    /// The reason `put` writes a fence: without one, this body would be read
    /// back as frontmatter and lost.
    #[test]
    fn a_body_that_begins_with_a_fence_survives_the_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("odd");
        let body = "---\nnot: frontmatter\n---\nstill body";

        source.put(&id, body).unwrap();
        assert_eq!(source.get(&id).unwrap(), body);
    }

    #[test]
    fn put_creates_the_directory_it_was_given() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("made").join("on-demand");
        let source = context_dir(nested.clone());

        source.put(&ContextId::new("role"), "text").unwrap();
        assert!(nested.join("role.md").is_file());
    }

    #[test]
    fn put_refuses_an_id_it_cannot_hold() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let err = source.put(&ContextId::new("../escape"), "x").unwrap_err();
        assert!(matches!(err, ContextError::NotFound(_)), "{err:?}");
    }

    /// Pins are content-addressed, so two sessions pinning one scope write
    /// the same bytes under one id while a third reads them back. A write
    /// that empties the file first hands that reader a body that fails the
    /// pin's hash.
    #[test]
    fn a_reader_never_sees_half_a_put() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("pin");
        let body = "x".repeat(1 << 20);
        source.put(&id, &body).unwrap();

        /// Counts a writer out when it returns or unwinds. A writer that
        /// panics must not leave the reader waiting for it: the scope then
        /// propagates the panic and the test fails instead of hanging.
        struct Done<'a>(&'a AtomicUsize);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }

        let writers_left = AtomicUsize::new(2);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let _done = Done(&writers_left);
                    for _ in 0..100 {
                        source.put(&id, &body).unwrap();
                    }
                });
            }
            let mut reads = 0;
            while writers_left.load(Ordering::Acquire) > 0 {
                let got = source.get(&id).unwrap();
                assert_eq!(
                    got.len(),
                    body.len(),
                    "read {reads} caught {} of {} bytes",
                    got.len(),
                    body.len()
                );
                reads += 1;
            }
        });
    }

    /// The temporary name must not be longer than the item's own, or an id
    /// the filesystem can hold stops saving. `{id}.md` at 255 bytes is the
    /// longest name Linux and macOS allow.
    #[test]
    fn an_id_at_the_filename_limit_still_saves() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("a".repeat(255 - ".md".len()));

        source.put(&id, "long name").unwrap();
        assert_eq!(source.get(&id).unwrap(), "long name");
    }

    #[test]
    #[cfg(unix)]
    fn replacement_temporary_file_is_private_before_writing() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("private.md");
        let tmp = dir.path().join("temporary.tmp");
        fs::write(&path, "old").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let file = open_temporary(&tmp).unwrap();
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o077, 0);
    }

    /// `fs::write` kept an existing file's mode; the temporary file starts
    /// with the default one, so `put` has to carry the mode across or a
    /// private item becomes world-readable.
    #[test]
    #[cfg(unix)]
    fn put_keeps_the_mode_of_the_item_it_replaces() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("private");
        let path = dir.path().join("private.md");
        write(dir.path(), "private.md", "old");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

        source.put(&id, "new").unwrap();

        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "mode is {mode:o}");
        assert_eq!(source.get(&id).unwrap(), "new");
    }

    /// The temporary file takes the directory's or the writer's group, not
    /// the item's, so copying the mode alone would hand a `0640` item to a
    /// group it never granted. Needs a second group to move the item into;
    /// with only one, there is no group to lose and the test has nothing to
    /// show.
    #[test]
    #[cfg(unix)]
    fn put_keeps_the_group_of_the_item_it_replaces() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("grouped");
        let path = dir.path().join("grouped.md");
        write(dir.path(), "grouped.md", "old");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        let created = fs::metadata(&path).unwrap().gid();
        let groups = std::process::Command::new("id").arg("-G").output().unwrap();
        let other = String::from_utf8_lossy(&groups.stdout)
            .split_whitespace()
            .filter_map(|g| g.parse::<u32>().ok())
            .filter(|&g| g != created)
            .find(|&g| std::os::unix::fs::chown(&path, None, Some(g)).is_ok());
        let Some(other) = other else {
            return;
        };

        source.put(&id, "new").unwrap();

        let meta = fs::metadata(&path).unwrap();
        assert_eq!(meta.gid(), other, "group is {}", meta.gid());
        assert_eq!(meta.permissions().mode() & 0o777, 0o640);
        assert_eq!(source.get(&id).unwrap(), "new");
    }

    /// A temporary name that is already taken belongs to someone else: a
    /// process that died mid-`put`, or a file an operator left there. The
    /// call that failed to create it must not delete it.
    #[test]
    fn a_taken_temporary_name_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pin.md");
        write(dir.path(), "pin.md", "old");
        write(dir.path(), ".taken.tmp", "someone else's");

        let err = replace_via(&path, &dir.path().join(".taken.tmp"), b"new").unwrap_err();

        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists, "{err:?}");
        assert_eq!(
            fs::read_to_string(dir.path().join(".taken.tmp")).unwrap(),
            "someone else's",
            "the other file was removed"
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
    }

    #[test]
    fn retries_an_occupied_temporary_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pin.md");
        let occupied = dir.path().join(".occupied.tmp");
        fs::write(&occupied, "keep").unwrap();
        let mut names = [occupied.clone(), dir.path().join(".free.tmp")].into_iter();
        replace_with_names(&path, b"new", || names.next().unwrap()).unwrap();
        assert_eq!(fs::read_to_string(occupied).unwrap(), "keep");
        assert_eq!(fs::read_to_string(path).unwrap(), "new");
    }

    /// The cleanup still runs for a temporary file this call did create.
    #[test]
    fn a_failed_rename_removes_the_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pin.md");
        fs::create_dir(&path).unwrap();

        replace(&path, b"new").unwrap_err();

        let names: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, ["pin.md"], "a temporary file was left behind");
    }

    #[test]
    fn put_leaves_only_the_item_behind() {
        let dir = tempfile::tempdir().unwrap();
        let source = context_dir(dir.path().to_path_buf());
        let id = ContextId::new("pin");
        for body in ["one", "two", "three"] {
            source.put(&id, body).unwrap();
        }

        let names: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, ["pin.md"]);
        assert_eq!(source.get(&id).unwrap(), "three");
    }

    /// A process that dies mid-`put` leaves its temporary file behind.
    #[test]
    fn a_temporary_file_is_not_offered() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), ".123-0.tmp", "half");
        write(dir.path(), "real.md", "ours");

        let listed = context_dir(dir.path().to_path_buf()).list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, ContextId::new("real"));
    }

    /// The component check in [`ContextDir::path_for`] keeps a crafted *id*
    /// inside the directory. It says nothing about a crafted *directory*: a
    /// symlink is one ordinary component and resolves wherever it points.
    ///
    /// Unix only, where a symlink can be made without privileges.
    #[test]
    #[cfg(unix)]
    fn a_symlink_is_not_offered() {
        let dir = tempfile::tempdir().unwrap();
        let outside = dir.path().join("outside.md");
        fs::write(&outside, "---\nname: Elsewhere\n---\nnot ours\n").unwrap();
        let inside = dir.path().join("skills");
        fs::create_dir(&inside).unwrap();
        std::os::unix::fs::symlink(&outside, inside.join("planted.md")).unwrap();
        write(&inside, "real.md", "ours");

        let listed = context_dir(inside).list().unwrap();
        assert_eq!(listed.len(), 1, "a symlink was offered as an item");
        assert_eq!(listed[0].id, ContextId::new("real"));
    }

    #[test]
    #[cfg(unix)]
    fn a_symlink_is_not_read_through() {
        let dir = tempfile::tempdir().unwrap();
        let outside = dir.path().join("outside.md");
        fs::write(&outside, "a body this source may not serve").unwrap();
        let inside = dir.path().join("skills");
        fs::create_dir(&inside).unwrap();
        std::os::unix::fs::symlink(&outside, inside.join("planted.md")).unwrap();

        let err = context_dir(inside)
            .get(&ContextId::new("planted"))
            .unwrap_err();
        assert!(matches!(err, ContextError::Unavailable(_)), "{err:?}");
    }

    /// The one that matters most. This store also holds the write-once
    /// resolution bytes a journalled hash names, so a `put` that follows a
    /// symlink is a write to wherever someone else chose.
    #[test]
    #[cfg(unix)]
    fn a_symlink_is_not_written_through() {
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.txt");
        fs::write(&victim, "the operator's other file").unwrap();
        let inside = dir.path().join("layers");
        fs::create_dir(&inside).unwrap();
        std::os::unix::fs::symlink(&victim, inside.join("role.md")).unwrap();

        let err = context_dir(inside)
            .put(&ContextId::new("role"), "pwned")
            .unwrap_err();

        assert!(matches!(err, ContextError::Unavailable(_)), "{err:?}");
        assert_eq!(
            fs::read_to_string(&victim).unwrap(),
            "the operator's other file",
            "the write followed the symlink out of the directory"
        );
    }
}

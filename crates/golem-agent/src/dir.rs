//! Safe reads inside a canonical agent directory.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::os::fd::AsFd;
use std::path::{Component, Path, PathBuf};

use rustix::fs::{openat, Mode, OFlags};
use rustix::io::Errno;

/// The agent directory, canonicalized, with every file read so far.
pub struct Dir {
    root: PathBuf,
    root_fd: fs::File,
    read: BTreeMap<String, Vec<u8>>,
}

/// Why a path could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DirError {
    /// The path leaves the agent directory.
    Outside,
    /// Nothing at that path.
    NotFound,
    /// A symlink on the path.
    Symlink,
    /// An underlying I/O failure.
    Io(String),
}

impl Dir {
    /// Open `root`, canonicalized.
    pub fn open(root: &Path) -> io::Result<Self> {
        let root = root.canonicalize()?;
        Ok(Self {
            root_fd: fs::File::open(&root)?,
            root,
            read: BTreeMap::new(),
        })
    }

    /// Read `rel` once and keep its bytes for the bundle. Refuses an absolute
    /// path, any `..` component, and any symlink on the way.
    pub fn read(&mut self, rel: &str) -> Result<&[u8], DirError> {
        let key = normalize_rel(rel)?;
        if !self.read.contains_key(&key) {
            let bytes = read_file(&self.root_fd, &key)?;
            self.read.insert(key.clone(), bytes);
        }
        Ok(self.read.get(&key).map_or(&[] as &[u8], Vec::as_slice))
    }

    /// Every `*.md` directly in `rel`, sorted, without reading them.
    pub fn list_md(&self, rel: &str) -> Result<Vec<String>, DirError> {
        let key = normalize_rel(rel)?;
        let dir = self.resolve(&key)?;
        let entries = fs::read_dir(&dir).map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => DirError::NotFound,
            _ => DirError::Io(e.to_string()),
        })?;
        let mut names = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if entry.file_type().is_ok_and(|t| t.is_symlink()) {
                return Err(DirError::Symlink);
            }
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if key.is_empty() {
                names.push(name.to_string());
            } else {
                names.push(format!("{key}/{name}"));
            }
        }
        names.sort();
        Ok(names)
    }

    /// Every file read, by normalized relative path (`/` separators).
    pub fn files(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.read
    }

    /// Every regular file under the root, for the unbundled-file warning.
    pub fn all_files(&self) -> Vec<String> {
        let mut out = Vec::new();
        let _ = collect_files(&self.root, &self.root, &mut out);
        out.sort();
        out
    }

    /// Warnings when the directory tree cannot be fully listed.
    pub(crate) fn filesystem_read_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        match collect_files(&self.root, &self.root, &mut out) {
            Ok(()) => Vec::new(),
            Err(e) => vec![format!(".: could not be read: {e}")],
        }
    }

    fn resolve(&self, key: &str) -> Result<PathBuf, DirError> {
        let mut current = self.root.clone();
        if key.is_empty() {
            return Ok(current);
        }
        for part in key.split('/') {
            current = current.join(part);
            let meta = fs::symlink_metadata(&current).map_err(|e| match e.kind() {
                io::ErrorKind::NotFound => DirError::NotFound,
                _ => DirError::Io(e.to_string()),
            })?;
            if meta.file_type().is_symlink() {
                return Err(DirError::Symlink);
            }
        }
        Ok(current)
    }
}

fn read_file(root: &fs::File, key: &str) -> Result<Vec<u8>, DirError> {
    let mut current: Option<std::os::fd::OwnedFd> = None;
    let parts: Vec<&str> = key.split('/').collect();
    if parts.is_empty() || (parts.len() == 1 && parts[0].is_empty()) {
        return Err(DirError::NotFound);
    }

    for (index, part) in parts.iter().enumerate() {
        let dirfd = match current.as_ref() {
            Some(fd) => fd.as_fd(),
            None => root.as_fd(),
        };
        let flags = if index + 1 == parts.len() {
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW
        } else {
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::DIRECTORY | OFlags::NOFOLLOW
        };
        let fd = openat(dirfd, *part, flags, Mode::empty()).map_err(rustix_error)?;
        if index + 1 == parts.len() {
            let mut file = fs::File::from(fd);
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).map_err(io_error)?;
            return Ok(bytes);
        }
        current = Some(fd);
    }
    Err(DirError::NotFound)
}

fn io_error(error: io::Error) -> DirError {
    match error.kind() {
        io::ErrorKind::NotFound => DirError::NotFound,
        _ => DirError::Io(error.to_string()),
    }
}

fn rustix_error(error: Errno) -> DirError {
    if error == Errno::NOENT {
        DirError::NotFound
    } else if error == Errno::LOOP {
        DirError::Symlink
    } else {
        DirError::Io(error.to_string())
    }
}

fn normalize_rel(rel: &str) -> Result<String, DirError> {
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(DirError::Outside);
    }
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(name) => parts.push(name.to_string_lossy().into_owned()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(DirError::Outside);
            }
        }
    }
    Ok(parts.join("/"))
}

fn collect_files(dir: &Path, root: &Path, out: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_symlink() {
            continue;
        }
        if path.is_dir() {
            if dir == root && path.file_name().is_some_and(|n| n == "target") {
                continue;
            }
            collect_files(&path, root, out)?;
        } else {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn reads_inside_and_refuses_everything_that_leaves() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("agent");
        std::fs::create_dir_all(root.join("prompts")).unwrap();
        std::fs::write(root.join("prompts/a.md"), "hi").unwrap();
        std::fs::write(outer.path().join("secret.md"), "no").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outer.path().join("secret.md"), root.join("prompts/link.md"))
            .unwrap();
        let mut dir = Dir::open(&root).unwrap();
        assert_eq!(dir.read("prompts/a.md").unwrap(), b"hi");
        assert!(matches!(dir.read("../secret.md"), Err(DirError::Outside)));
        assert!(matches!(
            dir.read("prompts/../../secret.md"),
            Err(DirError::Outside)
        ));
        assert!(matches!(
            dir.read(outer.path().join("secret.md").to_str().unwrap()),
            Err(DirError::Outside)
        ));
        #[cfg(unix)]
        assert!(matches!(
            dir.read("prompts/link.md"),
            Err(DirError::Symlink)
        ));
        assert!(matches!(
            dir.read("prompts/none.md"),
            Err(DirError::NotFound)
        ));
        assert_eq!(dir.files().keys().collect::<Vec<_>>(), vec!["prompts/a.md"]);
    }
}

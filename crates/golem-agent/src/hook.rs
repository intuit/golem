//! Hook paths in agent directories are bundle keys relative to the agent root.

use std::path::{Component, Path, PathBuf};

/// Bundle key for a Python hook declared in `mcp.toml`.
///
/// `hook_path` is relative to the directory that contains `mcp_path` (both
/// relative to the agent root). Only normal and current-directory components
/// are allowed; parent segments are refused so the hook stays beside its
/// config.
///
/// # Errors
///
/// When `hook_path` would escape the config directory or uses unsupported
/// path syntax.
pub fn hook_key(mcp_path: &str, hook_path: &Path) -> Result<String, String> {
    if !hook_path
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(format!(
            "hook path {} must be relative to the config file and stay beside it",
            hook_path.display()
        ));
    }
    let mcp = Path::new(mcp_path);
    let base = mcp.parent().unwrap_or(Path::new(""));
    normalize_key(base.join(hook_path))
}

fn normalize_key(path: PathBuf) -> Result<String, String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(name) => parts.push(name.to_string_lossy().into_owned()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "hook path {} must be relative to the config file and stay beside it",
                    path.display()
                ));
            }
        }
    }
    Ok(parts.join("/"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, missing_docs)]
mod tests {
    use super::*;

    #[test]
    fn dot_segments_normalize_like_dir_read() {
        assert_eq!(
            hook_key("mcp.toml", Path::new("./hooks/x.py")).unwrap(),
            "hooks/x.py"
        );
    }

    #[test]
    fn a_subdirectory_mcp_joins_under_it() {
        assert_eq!(
            hook_key("config/mcp.toml", Path::new("hooks/x.py")).unwrap(),
            "config/hooks/x.py"
        );
    }

    #[test]
    fn parent_segments_are_refused() {
        assert!(hook_key("mcp.toml", Path::new("../x.py")).is_err());
    }
}

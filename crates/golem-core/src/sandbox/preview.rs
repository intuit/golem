//! What a preview made of a write.
//!
//! The write lands in the record first. The preview is told afterwards and
//! may compile the file, report its error, or be out of reach, and none of
//! those undo the write (spec §6). So they ride back on
//! [`Written`](super::Written) rather than as a failure.

use serde_json::{json, Value};

/// What the preview did with a write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewReport {
    /// The files the write pushed, and what became of each.
    Pushed(Vec<FilePreview>),
    /// The preview could not be reached. The write landed.
    Unavailable(String),
}

/// One pushed file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilePreview {
    /// The path as the session wrote it.
    pub path: String,
    /// What the preview made of it.
    pub status: FileStatus,
}

/// What the preview made of one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileStatus {
    /// Compiled; the preview shows it.
    Compiled,
    /// Taken as the layout.
    Layout {
        /// Entries the layout names that have no widget file yet.
        unresolved: Vec<String>,
    },
    /// The compiler refused it. Fix the file.
    Error(CompileError),
    /// The preview could not build it, for a reason that is not the file's.
    Refused(String),
}

/// A compiler's complaint about one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    /// What the compiler said.
    pub message: String,
    /// The file it was about, when it said.
    pub file: Option<String>,
    /// 1-based line, when it said.
    pub line: Option<u32>,
    /// 1-based column, when it said.
    pub column: Option<u32>,
}

impl PreviewReport {
    /// The report as an `apply_patch` result carries it.
    #[must_use]
    pub fn to_json(&self) -> Value {
        match self {
            Self::Unavailable(why) => json!({ "unavailable": why }),
            Self::Pushed(files) => {
                json!({ "pushed": files.iter().map(FilePreview::to_json).collect::<Vec<_>>() })
            }
        }
    }
}

impl FilePreview {
    fn to_json(&self) -> Value {
        let path = &self.path;
        match &self.status {
            FileStatus::Compiled => json!({ "path": path, "compiled": true }),
            FileStatus::Layout { unresolved } if unresolved.is_empty() => {
                json!({ "path": path, "layout": "accepted" })
            }
            FileStatus::Layout { unresolved } => {
                json!({ "path": path, "layout": "accepted", "unresolved": unresolved })
            }
            FileStatus::Error(e) => {
                let mut error = json!({ "message": e.message });
                if let Some(f) = &e.file {
                    error["file"] = json!(f);
                }
                if let Some(l) = e.line {
                    error["line"] = json!(l);
                }
                if let Some(c) = e.column {
                    error["column"] = json!(c);
                }
                json!({ "path": path, "compiled": false, "error": error })
            }
            FileStatus::Refused(why) => json!({ "path": path, "compiled": false, "refused": why }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::Written;
    use serde_json::json;

    fn file(path: &str, status: FileStatus) -> FilePreview {
        FilePreview {
            path: path.to_string(),
            status,
        }
    }

    #[test]
    fn each_status_reads_as_the_model_is_told() {
        let report = PreviewReport::Pushed(vec![
            file("widgets/A.tsx", FileStatus::Compiled),
            file("page.yaml", FileStatus::Layout { unresolved: vec![] }),
            file(
                "page.yaml",
                FileStatus::Layout {
                    unresolved: vec!["B.tsx".into()],
                },
            ),
            file(
                "widgets/C.tsx",
                FileStatus::Error(CompileError {
                    message: "Expected \";\"".into(),
                    file: Some("widgets/C.tsx".into()),
                    line: Some(1),
                    column: Some(5),
                }),
            ),
            file(
                "widgets/D.tsx",
                FileStatus::Error(CompileError {
                    message: "bad".into(),
                    file: None,
                    line: None,
                    column: None,
                }),
            ),
            file(
                "widgets/E.tsx",
                FileStatus::Refused("transformer timed out".into()),
            ),
        ]);
        assert_eq!(
            report.to_json(),
            json!({ "pushed": [
                { "path": "widgets/A.tsx", "compiled": true },
                { "path": "page.yaml", "layout": "accepted" },
                { "path": "page.yaml", "layout": "accepted", "unresolved": ["B.tsx"] },
                { "path": "widgets/C.tsx", "compiled": false,
                  "error": { "message": "Expected \";\"", "file": "widgets/C.tsx", "line": 1, "column": 5 } },
                { "path": "widgets/D.tsx", "compiled": false, "error": { "message": "bad" } },
                { "path": "widgets/E.tsx", "compiled": false, "refused": "transformer timed out" },
            ]})
        );
        assert_eq!(
            PreviewReport::Unavailable("connection refused".into()).to_json(),
            json!({ "unavailable": "connection refused" })
        );
    }

    #[test]
    fn a_write_carries_a_preview_only_when_given_one() {
        assert_eq!(Written::at(3).preview, None);
        let w = Written::at(3).with_preview(PreviewReport::Unavailable("down".into()));
        assert_eq!(w.revision, Some(3));
        assert_eq!(w.preview, Some(PreviewReport::Unavailable("down".into())));
    }
}

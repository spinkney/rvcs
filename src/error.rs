use std::fmt;
use std::io;

#[derive(Debug)]
pub enum RvcsError {
    /// The check has already printed its decision, including any diagnostic.
    Changed,
    Unverified,
    Message(String),
    DiagramLimit(String),
    Io(io::Error),
    Sqlite(rusqlite::Error),
}

impl RvcsError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }

    pub fn is_missing_regular_file(&self) -> bool {
        match self {
            Self::Io(err) => matches!(
                err.kind(),
                io::ErrorKind::NotFound
                    | io::ErrorKind::NotADirectory
                    | io::ErrorKind::IsADirectory
            ),
            _ => false,
        }
    }
}

impl fmt::Display for RvcsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Changed => f.write_str("observed behavior changed"),
            Self::Unverified => f.write_str("behavior could not be verified"),
            Self::Message(s) | Self::DiagramLimit(s) => f.write_str(s),
            Self::Io(e) => write!(f, "{e}"),
            Self::Sqlite(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RvcsError {}

impl From<io::Error> for RvcsError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<rusqlite::Error> for RvcsError {
    fn from(value: rusqlite::Error) -> Self {
        Self::Sqlite(value)
    }
}

pub type Result<T> = std::result::Result<T, RvcsError>;

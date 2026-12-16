//! Small environment helpers shared across modules.

use std::path::PathBuf;
use std::process::Command;

/// Port of `_which`: locate an executable on PATH.
pub fn which(cmd: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(cmd);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Port of `_env_flag`: truthy env parsing (1/true/yes/on).
pub fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(raw) => matches!(
            raw.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => default,
    }
}

/// Port of `_warn`.
pub fn warn(msg: &str) {
    eprintln!("Warning: {msg}");
}

/// Port of `_die`: prints to stderr and returns the exit code.
pub fn die(msg: &str, code: i32) -> i32 {
    eprintln!("Error: {msg}");
    code
}

/// Port of `_atomic_write_text`: write via a temp file in the same
/// directory, then rename.
pub fn atomic_write_text(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("out.md");
    let tmp = path
        .with_file_name(format!(".{file_name}.tmp-{}", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Run a command capturing stdout, returning decoded output.
#[allow(dead_code)] // reservado para los backends externos (fase 2/3)
pub fn run_capture(cmd: &mut Command) -> std::io::Result<String> {
    let out = cmd.output()?;
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}
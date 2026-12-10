//! Codex CLI backend — wraps the `codex exec` binary.

use crate::stream::{EventSink, NullSink, StreamEvent};
use crate::{Backend, Error, Output, TokenUsage};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt};
use tokio::process::Command;

/// Codex CLI backend with builder-pattern configuration.
#[derive(Clone)]
pub struct CodexCli {
    binary: PathBuf,
    model: Option<String>,
    working_dir: Option<PathBuf>,
    timeout: Option<Duration>,
    command_prefix: Vec<String>,
    codex_home: Option<PathBuf>,
    developer_instructions: Option<String>,
    /// Extra `-c key=value` pairs to pass before the `exec` subcommand.
    extra_config: Vec<String>,
}

impl CodexCli {
    /// Create a new CodexCli backend, resolving the binary via PATH.
    pub fn new() -> Result<Self, Error> {
        let binary = which::which("codex")
            .map_err(|e| Error::Spawn(std::io::Error::new(std::io::ErrorKind::NotFound, e)))?;
        Ok(Self::with_binary(binary))
    }

    pub fn with_binary(binary: PathBuf) -> Self {
        Self {
            binary,
            model: None,
            working_dir: None,
            timeout: None,
            command_prefix: Vec::new(),
            codex_home: None,
            developer_instructions: None,
            extra_config: Vec::new(),
        }
    }

    /// Append a `-c key=value` pair to the codex invocation. The value should
    /// already be in TOML form (e.g. `model_reasoning_effort=\"low\"`).
    pub fn extra_config(mut self, kv: impl Into<String>) -> Self {
        self.extra_config.push(kv.into());
        self
    }

    /// Set the developer instructions (system prompt) passed via `-c developer_instructions=...`.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.developer_instructions = Some(prompt.into());
        self
    }

    pub fn codex_home(mut self, path: impl Into<PathBuf>) -> Self {
        self.codex_home = Some(path.into());
        self
    }

    pub fn model(mut self, m: impl Into<String>) -> Self {
        self.model = Some(m.into());
        self
    }

    pub fn working_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.working_dir = Some(dir.into());
        self
    }

    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = Some(t);
        self
    }

    pub fn command_prefix(mut self, prefix: Vec<String>) -> Self {
        self.command_prefix = prefix;
        self
    }

    pub(crate) fn build_command(&self, _prompt: &str) -> Command {
        let mut cmd = self.new_base_command();
        self.add_config_overrides(&mut cmd);
        self.add_exec_args(&mut cmd);
        self.configure_process(&mut cmd);
        // Pass prompt via stdin to avoid shell argument length limits
        cmd.arg("-");
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// Codex binary, run through `command_prefix` when one is set.
    fn new_base_command(&self) -> Command {
        let Some((program, prefix_args)) = self.command_prefix.split_first() else {
            return Command::new(&self.binary);
        };
        let mut cmd = Command::new(program);
        cmd.args(prefix_args);
        cmd.arg(&self.binary);
        cmd
    }

    /// `-c key=value` overrides: developer instructions first, then extra config.
    fn add_config_overrides(&self, cmd: &mut Command) {
        if let Some(ref instructions) = self.developer_instructions {
            cmd.arg("-c");
            cmd.arg(format!(
                "developer_instructions={}",
                toml_quote(instructions)
            ));
        }
        for kv in &self.extra_config {
            cmd.arg("-c");
            cmd.arg(kv);
        }
    }

    fn add_exec_args(&self, cmd: &mut Command) {
        cmd.arg("exec");
        cmd.arg("--json");
        cmd.arg("--ephemeral");
        cmd.arg("--dangerously-bypass-approvals-and-sandbox");
        cmd.arg("--skip-git-repo-check");
        if let Some(ref m) = self.model {
            cmd.arg("--model").arg(m);
        }
    }

    /// Working directory and environment for the spawned process.
    fn configure_process(&self, cmd: &mut Command) {
        if self.command_prefix.is_empty()
            && let Some(ref dir) = self.working_dir
        {
            cmd.current_dir(dir);
        }
        if let Some(ref home) = self.codex_home {
            cmd.env("CODEX_HOME", home);
        }
        // Prevent nesting detection from Claude Code or other harnesses
        cmd.env_remove("CLAUDECODE");
        cmd.env_remove("CLAUDE_CODE_ENTRYPOINT");
    }

    /// Run a completion with an event sink that receives each raw JSON line.
    pub async fn complete_streaming(
        &self,
        prompt: &str,
        sink: &mut dyn EventSink,
    ) -> Result<Output, Error> {
        let cmd = self.build_command(prompt);
        run_streaming(cmd, prompt, self.timeout, sink).await
    }
}

#[async_trait::async_trait]
impl Backend for CodexCli {
    async fn complete(&self, prompt: &str) -> Result<Output, Error> {
        self.complete_streaming(prompt, &mut NullSink).await
    }
}

// ── JSONL event types ─────────────────────────────────────────────────────────

/// Codex exec --json outputs these event types:
/// - `thread.started` / `turn.started` — lifecycle
/// - `item.completed` — agent message or tool call result
/// - `turn.completed` — usage stats for the turn
#[derive(serde::Deserialize)]
#[serde(tag = "type")]
enum CodexEvent {
    #[serde(rename = "error")]
    Error { message: String },
    #[serde(rename = "item.completed")]
    ItemCompleted {
        #[serde(default)]
        item: Option<CodexItem>,
    },
    #[serde(rename = "turn.failed")]
    TurnFailed {
        #[serde(default)]
        error: Option<CodexError>,
    },
    #[serde(rename = "turn.completed")]
    TurnCompleted {
        #[serde(default)]
        usage: Option<CodexUsage>,
    },
    #[serde(other)]
    Other,
}

#[derive(serde::Deserialize)]
struct CodexItem {
    #[serde(default, rename = "type")]
    item_type: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    message: Option<String>,
}

#[derive(serde::Deserialize)]
struct CodexError {
    message: String,
}

#[derive(serde::Deserialize)]
struct CodexUsage {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    cached_input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
}

// ── Streaming execution ───────────────────────────────────────────────────────

async fn run_streaming(
    mut cmd: Command,
    prompt: &str,
    timeout: Option<Duration>,
    sink: &mut dyn EventSink,
) -> Result<Output, Error> {
    tracing::debug!("spawning codex process");
    let mut child = cmd.spawn().map_err(Error::Spawn)?;
    write_stdin(&mut child, prompt).await?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| Error::Spawn(std::io::Error::other("no stdout")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| Error::Spawn(std::io::Error::other("no stderr")))?;

    let stdout_fut = read_jsonl(stdout, timeout, sink);
    let stderr_fut = read_stderr(stderr);
    let (stdout_result, stderr) = tokio::join!(stdout_fut, stderr_fut);
    let status = child.wait().await.map_err(Error::Spawn)?;
    let mut stderr = stderr?;

    if !status.success() {
        if let Ok(output) = &stdout_result {
            append_stdout_errors(&mut stderr, &output.errors);
        }
        return Err(Error::ExitStatus {
            code: status.code().unwrap_or(-1),
            stderr,
        });
    }

    let output = stdout_result?.into_output();
    if output.text.is_empty() && output.usage.is_none() {
        return Err(Error::Parse(format!(
            "codex exited successfully but produced no result; stderr: {}",
            stderr.trim()
        )));
    }
    Ok(output)
}

async fn write_stdin(child: &mut tokio::process::Child, prompt: &str) -> Result<(), Error> {
    use tokio::io::AsyncWriteExt;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(prompt.as_bytes())
            .await
            .map_err(Error::Spawn)?;
        // drop closes stdin, signaling EOF
    }
    Ok(())
}

async fn read_jsonl(
    stdout: tokio::process::ChildStdout,
    timeout: Option<Duration>,
    sink: &mut dyn EventSink,
) -> Result<CodexJsonlResult, Error> {
    let reader = tokio::io::BufReader::new(stdout);
    let mut lines = reader.lines();
    let deadline = timeout.map(|d| tokio::time::Instant::now() + d);

    let mut result = CodexJsonlResult::default();

    loop {
        let line = next_line(&mut lines, deadline).await?;
        let Some(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        sink.on_event(trimmed, &StreamEvent::Other);
        process_codex_line(trimmed, &mut result);
    }

    Ok(result)
}

async fn read_stderr(stderr: tokio::process::ChildStderr) -> Result<String, Error> {
    let mut reader = tokio::io::BufReader::new(stderr);
    let mut buf = String::new();
    reader
        .read_to_string(&mut buf)
        .await
        .map_err(Error::Spawn)?;
    Ok(buf)
}

#[derive(Default)]
struct CodexJsonlResult {
    text_parts: Vec<String>,
    usage: Option<CodexUsage>,
    errors: Vec<String>,
}

impl CodexJsonlResult {
    fn into_output(self) -> Output {
        build_output(self.text_parts, self.usage)
    }
}

fn process_codex_line(line: &str, result: &mut CodexJsonlResult) {
    let event: CodexEvent = match serde_json::from_str(line) {
        Ok(e) => e,
        Err(_) => {
            tracing::trace!(
                "skipping unparseable codex line: {}",
                &line[..line.len().min(200)]
            );
            return;
        }
    };
    match event {
        CodexEvent::Error { message } => {
            result.errors.push(message);
        }
        CodexEvent::ItemCompleted { item: Some(item) } => {
            if item.item_type.as_deref() == Some("agent_message") {
                if let Some(text) = item.text {
                    result.text_parts.push(text);
                }
            } else if item.item_type.as_deref() == Some("error") {
                if let Some(message) = item.message {
                    result.errors.push(message);
                }
            }
        }
        CodexEvent::TurnFailed { error: Some(error) } => {
            if !result
                .errors
                .iter()
                .any(|message| message == &error.message)
            {
                result.errors.push(error.message);
            }
        }
        CodexEvent::TurnCompleted { usage: u } => {
            accumulate_usage(&mut result.usage, u);
        }
        _ => {}
    }
}

fn append_stdout_errors(stderr: &mut String, errors: &[String]) {
    if errors.is_empty() {
        return;
    }
    if !stderr.is_empty() && !stderr.ends_with('\n') {
        stderr.push('\n');
    }
    stderr.push_str(&errors.join("\n"));
}

fn accumulate_usage(total: &mut Option<CodexUsage>, turn: Option<CodexUsage>) {
    let Some(t) = turn else { return };
    match total {
        None => *total = Some(t),
        Some(u) => {
            u.input_tokens = Some(u.input_tokens.unwrap_or(0) + t.input_tokens.unwrap_or(0));
            u.cached_input_tokens =
                Some(u.cached_input_tokens.unwrap_or(0) + t.cached_input_tokens.unwrap_or(0));
            u.output_tokens = Some(u.output_tokens.unwrap_or(0) + t.output_tokens.unwrap_or(0));
        }
    }
}

fn build_output(text_parts: Vec<String>, usage: Option<CodexUsage>) -> Output {
    let text = text_parts.join("");
    let token_usage = usage.map(|u| TokenUsage {
        input_tokens: u.input_tokens.unwrap_or(0),
        output_tokens: u.output_tokens.unwrap_or(0),
        cache_read_input_tokens: u.cached_input_tokens.unwrap_or(0),
        cache_creation_input_tokens: 0,
    });
    Output {
        text,
        usage: token_usage,
        session_id: None,
        cost_usd: None,
    }
}

/// Encode `s` as a TOML basic string (with surrounding `"`).
/// Escapes `\`, `"`, newline, carriage return, and tab.
fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

type StdoutLines = tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStdout>>;

async fn next_line(
    lines: &mut StdoutLines,
    deadline: Option<tokio::time::Instant>,
) -> Result<Option<String>, Error> {
    match deadline {
        Some(dl) => tokio::time::timeout_at(dl, lines.next_line())
            .await
            .map_err(|_| Error::Timeout)?
            .map_err(Error::Spawn),
        None => lines.next_line().await.map_err(Error::Spawn),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_command_includes_exec_and_flags() {
        let cli = CodexCli::with_binary(PathBuf::from("/usr/bin/codex"));
        let cmd = cli.build_command("hello");
        let args: Vec<_> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();
        assert!(args.contains(&"exec".to_string()));
        assert!(args.contains(&"--json".to_string()));
        assert!(args.contains(&"--ephemeral".to_string()));
        assert!(args.contains(&"-".to_string()));
    }

    #[test]
    fn build_command_with_model() {
        let cli = CodexCli::with_binary(PathBuf::from("/usr/bin/codex")).model("o3");
        let cmd = cli.build_command("test");
        let args: Vec<_> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();
        let model_idx = args.iter().position(|a| a == "--model").unwrap();
        assert_eq!(args[model_idx + 1], "o3");
    }

    #[test]
    fn build_output_with_usage() {
        let usage = CodexUsage {
            input_tokens: Some(100),
            cached_input_tokens: Some(20),
            output_tokens: Some(50),
        };
        let out = build_output(vec!["hello".into(), " world".into()], Some(usage));
        assert_eq!(out.text, "hello world");
        let u = out.usage.unwrap();
        assert_eq!(u.input_tokens, 100);
        assert_eq!(u.output_tokens, 50);
        assert_eq!(u.cache_read_input_tokens, 20);
    }

    #[test]
    fn build_output_no_usage() {
        let out = build_output(vec!["hi".into()], None);
        assert_eq!(out.text, "hi");
        assert!(out.usage.is_none());
    }

    #[test]
    fn process_codex_line_item_completed() {
        let line = r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"hello"}}"#;
        let mut result = CodexJsonlResult::default();
        process_codex_line(line, &mut result);
        assert_eq!(result.text_parts, vec!["hello"]);
    }

    #[test]
    fn process_codex_line_turn_completed() {
        let line = r#"{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5,"cached_input_tokens":2}}"#;
        let mut result = CodexJsonlResult::default();
        process_codex_line(line, &mut result);
        assert!(result.usage.is_some());
        assert_eq!(result.usage.as_ref().unwrap().input_tokens, Some(10));
    }

    #[test]
    fn process_codex_line_invalid() {
        let mut result = CodexJsonlResult::default();
        process_codex_line("not json", &mut result);
        assert!(result.text_parts.is_empty());
        assert!(result.usage.is_none());
    }

    #[test]
    fn process_codex_line_top_level_error() {
        let line = r#"{"type":"error","message":"You've hit your usage limit for GPT-5.3-Codex-Spark. Switch to another model now, or try again at 10:36 PM."}"#;
        let mut result = CodexJsonlResult::default();
        process_codex_line(line, &mut result);
        assert_eq!(result.errors.len(), 1);
        assert!(result.errors[0].contains("try again at 10:36 PM"));
    }

    #[test]
    fn append_stdout_errors_preserves_existing_stderr() {
        let mut stderr = "warning".to_string();
        append_stdout_errors(&mut stderr, &["usage limited".to_string()]);
        assert_eq!(stderr, "warning\nusage limited");
    }

    // --- toml_quote ---

    #[test]
    fn toml_quote_plain_ascii() {
        assert_eq!(toml_quote("plain"), "\"plain\"");
    }

    #[test]
    fn toml_quote_embedded_quote() {
        assert_eq!(toml_quote("with \"quote\""), "\"with \\\"quote\\\"\"");
    }

    #[test]
    fn toml_quote_embedded_newline() {
        assert_eq!(toml_quote("line1\nline2"), "\"line1\\nline2\"");
    }

    #[test]
    fn toml_quote_embedded_backslash() {
        assert_eq!(toml_quote("a\\b"), "\"a\\\\b\"");
    }

    // --- system_prompt builder and arg ordering ---

    #[test]
    fn system_prompt_args_before_exec() {
        let cli =
            CodexCli::with_binary(PathBuf::from("/usr/bin/codex")).system_prompt("be concise");
        let cmd = cli.build_command("hello");
        let args: Vec<_> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().to_string())
            .collect();
        let c_idx = args.iter().position(|a| a == "-c").expect("-c not found");
        let val = &args[c_idx + 1];
        assert!(
            val.starts_with("developer_instructions="),
            "expected developer_instructions=..., got {val}"
        );
        let exec_idx = args
            .iter()
            .position(|a| a == "exec")
            .expect("exec not found");
        assert!(
            c_idx < exec_idx,
            "-c (idx {c_idx}) must appear before exec (idx {exec_idx})"
        );
    }
}

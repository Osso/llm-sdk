//! Codex CLI backend — wraps the `codex exec` binary.

use crate::stream::{EventSink, NullSink, StreamEvent};
use crate::{Backend, Error, Output, TokenUsage};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncBufReadExt;
use tokio::process::Command;

/// Codex CLI backend with builder-pattern configuration.
#[derive(Clone)]
pub struct CodexCli {
    binary: PathBuf,
    model: Option<String>,
    working_dir: Option<PathBuf>,
    timeout: Option<Duration>,
    command_prefix: Vec<String>,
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
        }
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

    pub(crate) fn build_command(&self, prompt: &str) -> Command {
        let mut cmd = if self.command_prefix.is_empty() {
            Command::new(&self.binary)
        } else {
            let mut c = Command::new(&self.command_prefix[0]);
            for arg in &self.command_prefix[1..] {
                c.arg(arg);
            }
            c.arg(&self.binary);
            c
        };
        cmd.arg("exec");
        cmd.arg("--json");
        cmd.arg("--ephemeral");
        cmd.arg("--dangerously-bypass-approvals-and-sandbox");
        if let Some(ref m) = self.model {
            cmd.arg("--model").arg(m);
        }
        if let Some(ref dir) = self.working_dir {
            if self.command_prefix.is_empty() {
                cmd.current_dir(dir);
            }
        }
        cmd.arg(prompt);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    /// Run a completion with an event sink that receives each raw JSON line.
    pub async fn complete_streaming(
        &self,
        prompt: &str,
        sink: &mut dyn EventSink,
    ) -> Result<Output, Error> {
        let cmd = self.build_command(prompt);
        run_streaming(cmd, self.timeout, sink).await
    }
}

#[async_trait::async_trait]
impl Backend for CodexCli {
    async fn complete(&self, prompt: &str) -> Result<Output, Error> {
        self.complete_streaming(prompt, &mut NullSink).await
    }
}

// ── JSONL event types ─────────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
#[serde(tag = "type")]
enum CodexEvent {
    #[serde(rename = "message")]
    Message {
        #[serde(default)]
        content: Option<Vec<CodexContent>>,
    },
    #[serde(rename = "summary")]
    Summary {
        #[serde(default)]
        stats: Option<CodexStats>,
    },
    #[serde(other)]
    Other,
}

#[derive(serde::Deserialize)]
#[serde(tag = "type")]
enum CodexContent {
    #[serde(rename = "output_text")]
    OutputText { text: String },
    #[serde(other)]
    Other,
}

#[derive(serde::Deserialize)]
struct CodexStats {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    total_cost: Option<f64>,
}

// ── Streaming execution ───────────────────────────────────────────────────────

async fn run_streaming(
    mut cmd: Command,
    timeout: Option<Duration>,
    sink: &mut dyn EventSink,
) -> Result<Output, Error> {
    tracing::debug!("spawning codex process");
    let mut child = cmd.spawn().map_err(Error::Spawn)?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| Error::Spawn(std::io::Error::other("no stdout")))?;

    let result = read_jsonl(stdout, timeout, sink).await;
    let _ = child.wait().await;
    result
}

async fn read_jsonl(
    stdout: tokio::process::ChildStdout,
    timeout: Option<Duration>,
    sink: &mut dyn EventSink,
) -> Result<Output, Error> {
    let reader = tokio::io::BufReader::new(stdout);
    let mut lines = reader.lines();
    let deadline = timeout.map(|d| tokio::time::Instant::now() + d);

    let mut text_parts: Vec<String> = Vec::new();
    let mut stats: Option<CodexStats> = None;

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
        process_codex_line(trimmed, &mut text_parts, &mut stats);
    }

    Ok(build_output(text_parts, stats))
}

fn process_codex_line(
    line: &str,
    text_parts: &mut Vec<String>,
    stats: &mut Option<CodexStats>,
) {
    let event: CodexEvent = match serde_json::from_str(line) {
        Ok(e) => e,
        Err(_) => {
            tracing::trace!("skipping unparseable codex line: {}", &line[..line.len().min(200)]);
            return;
        }
    };
    match event {
        CodexEvent::Message { content: Some(blocks) } => {
            for block in blocks {
                if let CodexContent::OutputText { text } = block {
                    text_parts.push(text);
                }
            }
        }
        CodexEvent::Summary { stats: s } => {
            *stats = s;
        }
        _ => {}
    }
}

fn build_output(text_parts: Vec<String>, stats: Option<CodexStats>) -> Output {
    let text = text_parts.join("");
    let (usage, cost_usd) = stats
        .map(|s| {
            let usage = TokenUsage {
                input_tokens: s.input_tokens.unwrap_or(0),
                output_tokens: s.output_tokens.unwrap_or(0),
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
            };
            (Some(usage), s.total_cost)
        })
        .unwrap_or((None, None));

    Output { text, usage, session_id: None, cost_usd }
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
        assert!(args.contains(&"hello".to_string()));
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
    fn build_output_with_stats() {
        let stats = CodexStats {
            input_tokens: Some(100),
            output_tokens: Some(50),
            total_cost: Some(0.05),
        };
        let out = build_output(vec!["hello".into(), " world".into()], Some(stats));
        assert_eq!(out.text, "hello world");
        assert_eq!(out.cost_usd, Some(0.05));
        let usage = out.usage.unwrap();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.output_tokens, 50);
    }

    #[test]
    fn build_output_no_stats() {
        let out = build_output(vec!["hi".into()], None);
        assert_eq!(out.text, "hi");
        assert!(out.usage.is_none());
        assert!(out.cost_usd.is_none());
    }

    #[test]
    fn process_codex_line_message() {
        let line = r#"{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}"#;
        let mut parts = Vec::new();
        let mut stats = None;
        process_codex_line(line, &mut parts, &mut stats);
        assert_eq!(parts, vec!["hello"]);
    }

    #[test]
    fn process_codex_line_summary() {
        let line = r#"{"type":"summary","stats":{"input_tokens":10,"output_tokens":5,"total_cost":0.01}}"#;
        let mut parts = Vec::new();
        let mut stats = None;
        process_codex_line(line, &mut parts, &mut stats);
        assert!(stats.is_some());
        assert_eq!(stats.unwrap().input_tokens, Some(10));
    }

    #[test]
    fn process_codex_line_invalid() {
        let mut parts = Vec::new();
        let mut stats = None;
        process_codex_line("not json", &mut parts, &mut stats);
        assert!(parts.is_empty());
        assert!(stats.is_none());
    }
}

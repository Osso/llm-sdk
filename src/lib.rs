#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg_attr(coverage_nightly, coverage(off))]
pub mod anthropic;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod claude;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod codex;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod codex_cli;
pub mod message_log;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod openai;
#[cfg_attr(coverage_nightly, coverage(off))]
mod openai_shared;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod openrouter;
pub mod sandbox;
pub mod session;
pub mod stream;
pub mod tools;
#[cfg_attr(coverage_nightly, coverage(off))]
pub mod vertex;

pub use message_log::{ChatMessage, MessageLog, ToolCallRecord};
pub use session::{LogEntry, LogUsage};

// Re-export agent loop types used by orchestrator for per-turn observation.
pub use llm_agent::{NoObserver, TurnObserver};
pub use llm_agent::{Response as AgentResponse, Usage as AgentUsage};

/// Backend trait for language model completions.
#[async_trait::async_trait]
pub trait Backend: Send + Sync {
    async fn complete(&self, prompt: &str) -> Result<Output, Error>;
}

/// Result of a model completion.
#[derive(Debug)]
pub struct Output {
    pub text: String,
    pub usage: Option<TokenUsage>,
    pub session_id: Option<String>,
    pub cost_usd: Option<f64>,
}

/// Token usage statistics.
#[derive(Debug, Clone, Default)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
}

impl TokenUsage {
    pub fn accumulate(&mut self, other: &TokenUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_input_tokens += other.cache_read_input_tokens;
        self.cache_creation_input_tokens += other.cache_creation_input_tokens;
    }
}

#[cfg(test)]
mod tests {
    use super::TokenUsage;

    #[test]
    fn token_usage_accumulates_all_fields() {
        let mut usage = TokenUsage {
            input_tokens: 10,
            output_tokens: 20,
            cache_read_input_tokens: 30,
            cache_creation_input_tokens: 40,
        };
        let increment = TokenUsage {
            input_tokens: 1,
            output_tokens: 2,
            cache_read_input_tokens: 3,
            cache_creation_input_tokens: 4,
        };

        usage.accumulate(&increment);

        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 22);
        assert_eq!(usage.cache_read_input_tokens, 33);
        assert_eq!(usage.cache_creation_input_tokens, 44);
    }
}

/// Errors that can occur during model completion.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to spawn process: {0}")]
    Spawn(#[source] std::io::Error),
    #[error("timed out")]
    Timeout,
    #[error("process exited with code {code}: {stderr}")]
    ExitStatus { code: i32, stderr: String },
    #[error("session expired")]
    SessionExpired,
    #[error("failed to parse output: {0}")]
    Parse(String),
    #[error("API error (status {status}): {body}")]
    Api { status: u16, body: String },
    #[error("exceeded max turns ({0})")]
    MaxTurns(u32),
}

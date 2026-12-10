use crate::message_log::{ChatMessage, MessageLog, ToolCallRecord};
use crate::openai_shared::{
    NoOpExecutor, ToolSetExecutor, agent_output_to_sdk, build_agent_loop, tools_json_from_tool_set,
};
use crate::tools::ToolSet;
use crate::{Backend, Error, Output, TokenUsage};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

mod conversions;
#[cfg(test)]
mod tests;

use conversions::{
    chat_message_to_input, extract_instructions, has_tool_calls, output_items_to_parts,
    responses_usage_to_token_usage, tools_from_chat_json,
};

const API_URL: &str = "https://chatgpt.com/backend-api/codex/responses";
const TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const DEFAULT_INSTRUCTIONS: &str = "You are a helpful coding assistant.";

// --- Responses API types ---

#[derive(Serialize)]
struct ResponsesRequest {
    model: String,
    instructions: String,
    input: Vec<InputItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ResponsesToolDef>>,
    store: bool,
    stream: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type")]
enum InputItem {
    #[serde(rename = "message")]
    Message { role: String, content: String },
    #[serde(rename = "function_call")]
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    #[serde(rename = "function_call_output")]
    FunctionCallOutput { call_id: String, output: String },
}

#[derive(Serialize, Clone)]
struct ResponsesToolDef {
    #[serde(rename = "type")]
    tool_type: String,
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Deserialize)]
struct ResponsesApiResponse {
    #[serde(default)]
    output: Vec<OutputItem>,
    #[serde(default)]
    usage: Option<ResponsesUsage>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type")]
enum OutputItem {
    #[serde(rename = "message")]
    Message { content: Vec<ContentPart> },
    #[serde(rename = "function_call")]
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "type")]
enum ContentPart {
    #[serde(rename = "output_text")]
    OutputText { text: String },
}

#[derive(Deserialize)]
struct ResponsesUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
}

// --- Auth types ---

/// Codex auth.json format (~/.codex/auth.json)
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AuthFile {
    tokens: Option<AuthFileTokens>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AuthFileTokens {
    access_token: String,
    refresh_token: String,
    account_id: String,
    #[serde(default)]
    expires: u64,
    #[serde(default)]
    id_token: Option<String>,
}

/// Internal token representation with expiry tracking
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct AuthTokens {
    refresh: String,
    access: String,
    expires: u64,
    account_id: String,
    id_token: Option<String>,
}

#[derive(Deserialize)]
struct RefreshResponse {
    access_token: String,
    refresh_token: String,
    expires_in: u64,
    id_token: Option<String>,
}

pub struct Codex {
    client: reqwest::Client,
    model: String,
    system_prompt: Option<String>,
    tool_set: Option<ToolSet>,
    timeout: Option<Duration>,
    max_turns: u32,
    auth_path: PathBuf,
    tokens: tokio::sync::Mutex<Option<AuthTokens>>,
}

impl Codex {
    pub fn new(model: impl Into<String>) -> Self {
        let auth_path = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join(".codex/auth.json");
        Self {
            client: reqwest::Client::new(),
            model: model.into(),
            system_prompt: None,
            tool_set: None,
            timeout: None,
            max_turns: 20,
            auth_path,
            tokens: tokio::sync::Mutex::new(None),
        }
    }

    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn tools(mut self, tool_set: ToolSet) -> Self {
        self.tool_set = Some(tool_set);
        self
    }

    pub fn timeout(mut self, dur: Duration) -> Self {
        self.timeout = Some(dur);
        self
    }

    pub fn max_turns(mut self, n: u32) -> Self {
        self.max_turns = n;
        self
    }

    pub fn auth_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.auth_path = path.into();
        self
    }
}

// --- Auth ---

impl Codex {
    fn read_auth_file(&self) -> Result<AuthTokens, Error> {
        let data = std::fs::read_to_string(&self.auth_path)
            .map_err(|e| Error::Parse(format!("cannot read auth.json: {e}")))?;
        let auth_file: AuthFile = serde_json::from_str(&data)
            .map_err(|e| Error::Parse(format!("invalid auth.json: {e}")))?;
        let t = auth_file
            .tokens
            .ok_or_else(|| Error::Parse("missing 'tokens' key in auth.json".into()))?;
        Ok(AuthTokens {
            refresh: t.refresh_token,
            access: t.access_token,
            expires: t.expires,
            account_id: t.account_id,
            id_token: t.id_token,
        })
    }

    fn write_auth_file(&self, tokens: &AuthTokens) -> Result<(), Error> {
        let data = std::fs::read_to_string(&self.auth_path).unwrap_or_default();
        let mut auth_file: serde_json::Value =
            serde_json::from_str(&data).unwrap_or(serde_json::json!({}));
        auth_file["tokens"] = serde_json::json!({
            "access_token": tokens.access,
            "refresh_token": tokens.refresh,
            "account_id": tokens.account_id,
            "expires": tokens.expires,
            "id_token": tokens.id_token,
        });
        let json = serde_json::to_string_pretty(&auth_file)
            .map_err(|e| Error::Parse(format!("serialize auth file: {e}")))?;
        write_file_0600(&self.auth_path, &json)
    }

    async fn ensure_tokens(&self) -> Result<AuthTokens, Error> {
        let mut guard = self.tokens.lock().await;
        let cached = guard.clone();
        let mut tokens = match self.read_auth_file() {
            Ok(tokens) => tokens,
            Err(err) => {
                if let Some(ref t) = cached {
                    if !is_expired(t) {
                        return Ok(t.clone());
                    }
                }
                return Err(err);
            }
        };
        if is_expired(&tokens) {
            tokens = self.refresh_tokens(&tokens).await?;
            self.write_auth_file(&tokens)?;
        }
        if cached.as_ref() != Some(&tokens) {
            *guard = Some(tokens.clone());
        }
        Ok(tokens)
    }

    async fn refresh_tokens(&self, tokens: &AuthTokens) -> Result<AuthTokens, Error> {
        let body = format!(
            "grant_type=refresh_token&refresh_token={}&client_id={CLIENT_ID}&scope=openid",
            tokens.refresh
        );
        let resp = self
            .client
            .post(TOKEN_URL)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(body)
            .send()
            .await
            .map_err(|e| Error::Api {
                status: 0,
                body: e.to_string(),
            })?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(Error::Api { status, body });
        }
        let r: RefreshResponse = resp
            .json()
            .await
            .map_err(|e| Error::Parse(format!("refresh response: {e}")))?;
        Ok(AuthTokens {
            refresh: r.refresh_token,
            access: r.access_token,
            expires: now_millis() + r.expires_in * 1000,
            account_id: tokens.account_id.clone(),
            id_token: r.id_token,
        })
    }
}

fn is_expired(tokens: &AuthTokens) -> bool {
    now_millis() >= tokens.expires
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn write_file_0600(path: &std::path::Path, content: &str) -> Result<(), Error> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| Error::Parse(format!("create dir: {e}")))?;
    }
    let mut file =
        std::fs::File::create(path).map_err(|e| Error::Parse(format!("create auth file: {e}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| Error::Parse(format!("set permissions: {e}")))?;
    }
    file.write_all(content.as_bytes())
        .map_err(|e| Error::Parse(format!("write auth file: {e}")))?;
    Ok(())
}

// --- SSE parsing ---

async fn parse_sse_response(resp: reqwest::Response) -> Result<ResponsesApiResponse, Error> {
    let body = resp.text().await.map_err(|e| Error::Parse(e.to_string()))?;
    parse_sse_body(&body)
}

/// Reassemble the final response from the Codex Responses SSE stream.
///
/// The ChatGPT Codex backend delivers each output item in its own
/// `response.output_item.done` event and ships a terminal `response.completed`
/// event that carries usage but an empty `output` array. Older backends inlined
/// the full `output` in `response.completed`, so we still fall back to that.
fn parse_sse_body(body: &str) -> Result<ResponsesApiResponse, Error> {
    let mut stream = SseStream::default();
    for event in body.lines().filter_map(parse_sse_data_line) {
        stream.apply_event(&event);
    }
    stream.finish()
}

/// Parse one `data: <json>` SSE line; other lines and invalid JSON yield `None`.
fn parse_sse_data_line(line: &str) -> Option<serde_json::Value> {
    let data = line.trim().strip_prefix("data: ")?;
    serde_json::from_str(data).ok()
}

/// Response state accumulated from SSE events in stream order.
#[derive(Default)]
struct SseStream {
    output: Vec<OutputItem>,
    usage: Option<ResponsesUsage>,
    completed: bool,
}

impl SseStream {
    fn apply_event(&mut self, event: &serde_json::Value) {
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("response.output_item.done") => self.push_output_item(event),
            Some("response.completed") => self.apply_completed(event),
            _ => {}
        }
    }

    /// Each message / function_call item arrives in its own done event.
    /// Non-message items (e.g. reasoning) fail to deserialize and are skipped.
    fn push_output_item(&mut self, event: &serde_json::Value) {
        let parsed = event
            .get("item")
            .and_then(|item| serde_json::from_value::<OutputItem>(item.clone()).ok());
        self.output.extend(parsed);
    }

    fn apply_completed(&mut self, event: &serde_json::Value) {
        self.completed = true;
        let Some(response) = event.get("response") else {
            return;
        };
        self.usage = response
            .get("usage")
            .and_then(|u| serde_json::from_value(u.clone()).ok());
        // Fallback for older backends that still inline output here.
        if self.output.is_empty()
            && let Some(items) = response
                .get("output")
                .and_then(|o| serde_json::from_value::<Vec<OutputItem>>(o.clone()).ok())
        {
            self.output = items;
        }
    }

    fn finish(self) -> Result<ResponsesApiResponse, Error> {
        if !self.completed {
            return Err(Error::Parse(
                "no response.completed event in SSE stream".into(),
            ));
        }
        Ok(ResponsesApiResponse {
            output: self.output,
            usage: self.usage,
        })
    }
}

// --- HTTP transport ---

impl Codex {
    fn build_request(
        &self,
        instructions: &str,
        input: &[InputItem],
        tools: &Option<Vec<ResponsesToolDef>>,
        tokens: &AuthTokens,
    ) -> reqwest::RequestBuilder {
        let body = ResponsesRequest {
            model: self.model.clone(),
            instructions: instructions.to_string(),
            input: input.to_vec(),
            tools: tools.clone(),
            store: false,
            stream: true,
        };
        self.client
            .post(API_URL)
            .header("Authorization", format!("Bearer {}", tokens.access))
            .header("ChatGPT-Account-Id", &tokens.account_id)
            .header("originator", "opencode")
            .json(&body)
    }

    async fn send_request(&self, req: reqwest::RequestBuilder) -> Result<reqwest::Response, Error> {
        let future = req.send();
        let resp = match self.timeout {
            Some(dur) => tokio::time::timeout(dur, future)
                .await
                .map_err(|_| Error::Timeout)?
                .map_err(|e| Error::Api {
                    status: 0,
                    body: e.to_string(),
                })?,
            None => future.await.map_err(|e| Error::Api {
                status: 0,
                body: e.to_string(),
            })?,
        };
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(Error::Api { status, body });
        }
        Ok(resp)
    }

    async fn call_api(
        &self,
        instructions: &str,
        input: &[InputItem],
        tools: &Option<Vec<ResponsesToolDef>>,
    ) -> Result<(ResponsesApiResponse, TokenUsage), Error> {
        let tokens = self.ensure_tokens().await?;
        let req = self.build_request(instructions, input, tools, &tokens);
        let resp = self.send_request(req).await?;
        let api_resp = parse_sse_response(resp).await?;
        let usage = api_resp
            .usage
            .as_ref()
            .map(responses_usage_to_token_usage)
            .unwrap_or_default();
        Ok((api_resp, usage))
    }
}

// --- ChatClient impl for llm-agent ---

#[async_trait::async_trait]
impl llm_agent::ChatClient for Codex {
    async fn chat(
        &self,
        messages: &[llm_agent::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<(llm_agent::Response, llm_agent::Usage), Box<dyn std::error::Error + Send + Sync>>
    {
        let instructions = extract_instructions(messages);
        let input: Vec<InputItem> = messages.iter().flat_map(chat_message_to_input).collect();
        let api_tools = tools_from_chat_json(tools);
        let (resp, usage) = self.call_api(&instructions, &input, &api_tools).await?;
        let parts = output_items_to_parts(&resp.output);
        let finish_reason = if has_tool_calls(&resp.output) {
            "tool_calls"
        } else {
            "stop"
        };
        let agent_usage = llm_agent::Usage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_tokens: 0,
        };
        Ok((
            llm_agent::Response {
                parts,
                finish_reason: finish_reason.to_string(),
            },
            agent_usage,
        ))
    }
}

// --- Backend impl using AgentLoop ---

async fn run_agent<C: llm_agent::ChatClient, T: llm_agent::ToolExecutor>(
    c: &C,
    ex: T,
    turns: u32,
    sp: Option<&str>,
    tj: Option<serde_json::Value>,
    obs: impl llm_agent::TurnObserver,
    prompt: &str,
) -> Result<Output, Error> {
    let agent = build_agent_loop(c, ex, turns, sp, tj).with_observer(obs);
    agent
        .run(prompt)
        .await
        .map(agent_output_to_sdk)
        .map_err(|e| Error::Parse(e.to_string()))
}

fn push_user_message(log: &mut MessageLog, prompt: &str) {
    log.push(ChatMessage {
        role: "user".into(),
        content: Some(prompt.into()),
        tool_calls: None,
        tool_call_id: None,
        timestamp: crate::session::now_utc(),
    });
}

fn append_response_message(log: &mut MessageLog, response: &llm_agent::Response) {
    let content = response.text();
    let tool_calls: Vec<ToolCallRecord> = response
        .tool_calls()
        .into_iter()
        .map(|tc| ToolCallRecord {
            id: tc.id.clone(),
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
        })
        .collect();

    if content.is_none() && tool_calls.is_empty() {
        return;
    }

    log.push(ChatMessage {
        role: "assistant".into(),
        content,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        tool_call_id: None,
        timestamp: crate::session::now_utc(),
    });
}

fn append_tool_result(log: &mut MessageLog, tool_call_id: Option<&str>, output: String) {
    log.push(ChatMessage {
        role: "tool".into(),
        content: Some(output),
        tool_calls: None,
        tool_call_id: tool_call_id.map(str::to_string),
        timestamp: crate::session::now_utc(),
    });
}

#[derive(Clone)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Clone)]
struct CodexLogState {
    log: Arc<Mutex<MessageLog>>,
    pending: Arc<Mutex<VecDeque<PendingToolCall>>>,
}

struct CodexLogObserver {
    state: CodexLogState,
}

impl llm_agent::TurnObserver for CodexLogObserver {
    fn on_turn(&self, _turn: u32, response: &llm_agent::Response, _usage: &llm_agent::Usage) {
        if let Ok(mut log) = self.state.log.lock() {
            append_response_message(&mut log, response);
        }
        if let Ok(mut pending) = self.state.pending.lock() {
            pending.extend(response.tool_calls().into_iter().map(|tc| PendingToolCall {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            }));
        }
    }
}

struct LoggingToolExecutor<'a> {
    tool_set: &'a ToolSet,
    state: CodexLogState,
}

#[async_trait::async_trait]
impl llm_agent::ToolExecutor for LoggingToolExecutor<'_> {
    async fn execute(&self, name: &str, arguments: &str) -> String {
        let call = crate::tools::ToolCall {
            id: String::new(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        };
        let result = self.tool_set.execute(&call).await;
        let tool_call_id = self.state.pending.lock().ok().and_then(|mut pending| {
            pending
                .iter()
                .position(|call| call.name == name && call.arguments == arguments)
                .and_then(|idx| pending.remove(idx))
                .map(|call| call.id)
        });
        if let Ok(mut log) = self.state.log.lock() {
            append_tool_result(&mut log, tool_call_id.as_deref(), result.clone());
        }
        result
    }

    fn supports_parallel(&self, tool_name: &str) -> bool {
        self.tool_set.supports_parallel(tool_name)
    }
}

#[async_trait::async_trait]
impl Backend for Codex {
    async fn complete(&self, prompt: &str) -> Result<Output, Error> {
        self.complete_observed(prompt, llm_agent::NoObserver).await
    }
}

impl Codex {
    pub async fn complete_with_log(
        &self,
        prompt: &str,
        log: Arc<Mutex<MessageLog>>,
    ) -> Result<Output, Error> {
        if let Ok(mut guard) = log.lock() {
            push_user_message(&mut guard, prompt);
        }

        let state = CodexLogState {
            log,
            pending: Arc::new(Mutex::new(VecDeque::new())),
        };
        let observer = CodexLogObserver {
            state: state.clone(),
        };

        let tj = self.tool_set.as_ref().map(tools_json_from_tool_set);
        if let Some(ts) = &self.tool_set {
            run_agent(
                self,
                LoggingToolExecutor {
                    tool_set: ts,
                    state,
                },
                self.max_turns,
                self.system_prompt.as_deref(),
                tj,
                observer,
                prompt,
            )
            .await
        } else {
            run_agent(
                self,
                NoOpExecutor,
                1,
                self.system_prompt.as_deref(),
                None,
                observer,
                prompt,
            )
            .await
        }
    }

    pub async fn complete_observed(
        &self,
        prompt: &str,
        obs: impl llm_agent::TurnObserver,
    ) -> Result<Output, Error> {
        let tj = self.tool_set.as_ref().map(tools_json_from_tool_set);
        if let Some(ts) = &self.tool_set {
            run_agent(
                self,
                ToolSetExecutor { tool_set: ts },
                self.max_turns,
                self.system_prompt.as_deref(),
                tj,
                obs,
                prompt,
            )
            .await
        } else {
            run_agent(
                self,
                NoOpExecutor,
                1,
                self.system_prompt.as_deref(),
                None,
                obs,
                prompt,
            )
            .await
        }
    }
}

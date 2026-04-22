//! Anthropic Messages API client implementing `ChatClient` and `Backend`.

use crate::openai_shared::{
    NoOpExecutor, ToolSetExecutor, agent_output_to_sdk, build_agent_loop, tools_json_from_tool_set,
};
use crate::tools::ToolSet;
use crate::{Backend, Error, Output, TokenUsage};
use serde::{Deserialize, Serialize};
use std::time::Duration;

const API_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

// --- API request/response types ---

#[derive(Serialize)]
struct ApiRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicToolDef>>,
}

#[derive(Serialize, Clone)]
struct ApiMessage {
    role: String,
    content: MessageContent,
}

#[derive(Serialize, Clone)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

#[derive(Serialize, Clone)]
struct AnthropicToolDef {
    name: String,
    description: String,
    input_schema: serde_json::Value,
}

#[derive(Deserialize)]
struct ApiResponse {
    content: Vec<ContentBlock>,
    stop_reason: Option<String>,
    usage: ApiUsage,
}

#[derive(Deserialize)]
struct ApiUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
}

// --- Builder ---

pub struct Anthropic {
    client: reqwest::Client,
    api_key: String,
    model: String,
    system_prompt: Option<String>,
    max_tokens: u32,
    timeout: Option<Duration>,
    tool_set: Option<ToolSet>,
    max_turns: u32,
}

impl Anthropic {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            api_key: String::new(),
            model: model.into(),
            system_prompt: None,
            max_tokens: 16384,
            timeout: None,
            tool_set: None,
            max_turns: 20,
        }
    }

    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = key.into();
        self
    }

    pub fn api_key_env(mut self, var: &str) -> Self {
        self.api_key = std::env::var(var).unwrap_or_default();
        self
    }

    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }

    pub fn max_tokens(mut self, n: u32) -> Self {
        self.max_tokens = n;
        self
    }

    pub fn timeout(mut self, dur: Duration) -> Self {
        self.timeout = Some(dur);
        self
    }

    pub fn tools(mut self, tool_set: ToolSet) -> Self {
        self.tool_set = Some(tool_set);
        self
    }

    pub fn max_turns(mut self, n: u32) -> Self {
        self.max_turns = n;
        self
    }
}

// --- Message conversion ---

fn agent_messages_to_anthropic(
    messages: &[llm_agent::ChatMessage],
) -> (Option<String>, Vec<ApiMessage>) {
    let mut system: Option<String> = None;
    let mut api_messages: Vec<ApiMessage> = Vec::new();

    for msg in messages {
        if msg.role == "system" {
            system = msg.content.clone();
            continue;
        }
        if msg.role == "tool" {
            append_tool_result(&mut api_messages, msg);
            continue;
        }
        if msg.role == "assistant" {
            api_messages.push(build_assistant_message(msg));
            continue;
        }
        // user
        api_messages.push(ApiMessage {
            role: "user".into(),
            content: MessageContent::Text(msg.content.clone().unwrap_or_default()),
        });
    }
    (system, api_messages)
}

fn build_assistant_message(msg: &llm_agent::ChatMessage) -> ApiMessage {
    let mut blocks: Vec<ContentBlock> = Vec::new();
    if let Some(text) = &msg.content {
        if !text.is_empty() {
            blocks.push(ContentBlock::Text { text: text.clone() });
        }
    }
    if let Some(tool_calls) = &msg.tool_calls {
        for tc in tool_calls {
            let input =
                serde_json::from_str(&tc.function.arguments).unwrap_or(serde_json::Value::Null);
            blocks.push(ContentBlock::ToolUse {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                input,
            });
        }
    }
    ApiMessage {
        role: "assistant".into(),
        content: MessageContent::Blocks(blocks),
    }
}

fn append_tool_result(api_messages: &mut Vec<ApiMessage>, msg: &llm_agent::ChatMessage) {
    let block = ContentBlock::ToolResult {
        tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
        content: msg.content.clone().unwrap_or_default(),
    };
    // Batch consecutive tool results into the last user message if it already holds tool results.
    if let Some(last) = api_messages.last_mut() {
        if last.role == "user" {
            if let MessageContent::Blocks(ref mut blocks) = last.content {
                blocks.push(block);
                return;
            }
        }
    }
    api_messages.push(ApiMessage {
        role: "user".into(),
        content: MessageContent::Blocks(vec![block]),
    });
}

// --- Tool conversion (OpenAI format → Anthropic) ---

fn tools_json_to_anthropic(tools: &serde_json::Value) -> Option<Vec<AnthropicToolDef>> {
    let arr = tools.as_array()?;
    let defs: Vec<AnthropicToolDef> = arr
        .iter()
        .filter_map(|t| {
            let func = t.get("function")?;
            Some(AnthropicToolDef {
                name: func.get("name")?.as_str()?.to_string(),
                description: func.get("description")?.as_str()?.to_string(),
                input_schema: func.get("parameters")?.clone(),
            })
        })
        .collect();
    if defs.is_empty() { None } else { Some(defs) }
}

// --- HTTP transport ---

impl Anthropic {
    fn build_request(
        &self,
        system: Option<String>,
        messages: Vec<ApiMessage>,
        tools: Option<Vec<AnthropicToolDef>>,
    ) -> reqwest::RequestBuilder {
        let body = ApiRequest {
            model: self.model.clone(),
            max_tokens: self.max_tokens,
            system,
            messages,
            tools: tools.and_then(|t| if t.is_empty() { None } else { Some(t) }),
        };
        self.client
            .post(API_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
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
        system: Option<String>,
        messages: Vec<ApiMessage>,
        tools: Option<Vec<AnthropicToolDef>>,
    ) -> Result<(ApiResponse, TokenUsage), Error> {
        let req = self.build_request(system, messages, tools);
        let resp = self.send_request(req).await?;
        let api_resp: ApiResponse = resp.json().await.map_err(|e| Error::Parse(e.to_string()))?;
        let usage = TokenUsage {
            input_tokens: api_resp.usage.input_tokens,
            output_tokens: api_resp.usage.output_tokens,
            ..Default::default()
        };
        Ok((api_resp, usage))
    }
}

// --- Response parsing ---

fn parse_api_response(
    resp: ApiResponse,
    usage: TokenUsage,
) -> Result<(llm_agent::Response, llm_agent::Usage), Box<dyn std::error::Error + Send + Sync>> {
    let stop_reason = resp.stop_reason.clone().unwrap_or_default();
    let finish_reason = finish_reason_from_stop_reason(&stop_reason);
    let parts: Vec<llm_agent::Part> = resp
        .content
        .into_iter()
        .filter_map(content_block_to_part)
        .collect();
    let agent_usage = llm_agent::Usage {
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        reasoning_tokens: 0,
    };
    Ok((
        llm_agent::Response {
            parts,
            finish_reason,
        },
        agent_usage,
    ))
}

fn finish_reason_from_stop_reason(stop_reason: &str) -> String {
    if stop_reason == "tool_use" {
        "tool_calls".to_string()
    } else {
        "stop".to_string()
    }
}

fn content_block_to_part(block: ContentBlock) -> Option<llm_agent::Part> {
    match block {
        ContentBlock::Text { text } if !text.is_empty() => Some(llm_agent::Part::Text(text)),
        ContentBlock::ToolUse { id, name, input } => {
            Some(llm_agent::Part::ToolUse(llm_agent::ToolCall {
                id,
                call_type: "function".into(),
                function: llm_agent::FunctionCall {
                    name,
                    arguments: serde_json::to_string(&input).unwrap_or_default(),
                },
            }))
        }
        _ => None,
    }
}

// --- ChatClient impl ---

#[async_trait::async_trait]
impl llm_agent::ChatClient for Anthropic {
    async fn chat(
        &self,
        messages: &[llm_agent::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<(llm_agent::Response, llm_agent::Usage), Box<dyn std::error::Error + Send + Sync>>
    {
        let (system, api_messages) = agent_messages_to_anthropic(messages);
        let effective_system = system.or_else(|| self.system_prompt.clone());
        let api_tools = tools.and_then(tools_json_to_anthropic);
        let (resp, usage) = self
            .call_api(effective_system, api_messages, api_tools)
            .await?;
        parse_api_response(resp, usage)
    }
}

// --- Backend impl ---

#[async_trait::async_trait]
impl Backend for Anthropic {
    async fn complete(&self, prompt: &str) -> Result<Output, Error> {
        let tools_json = self.tool_set.as_ref().map(tools_json_from_tool_set);
        match &self.tool_set {
            Some(ts) => {
                let executor = ToolSetExecutor { tool_set: ts };
                let agent = build_agent_loop(
                    self,
                    executor,
                    self.max_turns,
                    self.system_prompt.as_deref(),
                    tools_json,
                );
                let output = agent
                    .run(prompt)
                    .await
                    .map_err(|e| Error::Parse(e.to_string()))?;
                Ok(agent_output_to_sdk(output))
            }
            None => {
                let agent =
                    build_agent_loop(self, NoOpExecutor, 1, self.system_prompt.as_deref(), None);
                let output = agent
                    .run(prompt)
                    .await
                    .map_err(|e| Error::Parse(e.to_string()))?;
                Ok(agent_output_to_sdk(output))
            }
        }
    }
}

// --- Tests ---

#[cfg(test)]
mod tests {
    use super::*;
    use llm_agent::{ChatMessage, FunctionCall, ToolCall};

    fn user_msg(content: &str) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    fn assistant_msg(content: Option<&str>, tool_calls: Option<Vec<ToolCall>>) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            content: content.map(|s| s.into()),
            tool_calls,
            tool_call_id: None,
        }
    }

    fn tool_result_msg(id: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: "tool".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(id.into()),
        }
    }

    fn make_tool_call(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            call_type: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: args.into(),
            },
        }
    }

    #[test]
    fn converts_user_message() {
        let msgs = vec![user_msg("hello")];
        let (system, api) = agent_messages_to_anthropic(&msgs);
        assert!(system.is_none());
        assert_eq!(api.len(), 1);
        assert_eq!(api[0].role, "user");
        assert!(matches!(api[0].content, MessageContent::Text(ref t) if t == "hello"));
    }

    #[test]
    fn extracts_system_message() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Be helpful".into()),
                tool_calls: None,
                tool_call_id: None,
            },
            user_msg("hi"),
        ];
        let (system, api) = agent_messages_to_anthropic(&msgs);
        assert_eq!(system.as_deref(), Some("Be helpful"));
        assert_eq!(api.len(), 1);
    }

    #[test]
    fn converts_assistant_with_tool_calls() {
        let tc = make_tool_call("toolu_1", "Bash", r#"{"command":"ls"}"#);
        let msgs = vec![assistant_msg(Some("Let me check"), Some(vec![tc]))];
        let (_, api) = agent_messages_to_anthropic(&msgs);
        assert_eq!(api.len(), 1);
        assert_eq!(api[0].role, "assistant");
        if let MessageContent::Blocks(blocks) = &api[0].content {
            assert_eq!(blocks.len(), 2);
            assert!(matches!(blocks[0], ContentBlock::Text { .. }));
            assert!(matches!(blocks[1], ContentBlock::ToolUse { ref name, .. } if name == "Bash"));
        } else {
            panic!("expected Blocks");
        }
    }

    #[test]
    fn batches_consecutive_tool_results() {
        let tc1 = make_tool_call("id1", "Bash", "{}");
        let tc2 = make_tool_call("id2", "Read", "{}");
        let msgs = vec![
            assistant_msg(None, Some(vec![tc1, tc2])),
            tool_result_msg("id1", "result1"),
            tool_result_msg("id2", "result2"),
        ];
        let (_, api) = agent_messages_to_anthropic(&msgs);
        // assistant + one batched user message
        assert_eq!(api.len(), 2);
        assert_eq!(api[1].role, "user");
        if let MessageContent::Blocks(blocks) = &api[1].content {
            assert_eq!(blocks.len(), 2);
        } else {
            panic!("expected Blocks");
        }
    }

    #[test]
    fn converts_openai_tools_to_anthropic() {
        let tools_json = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
            }
        }]);
        let defs = tools_json_to_anthropic(&tools_json).unwrap();
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name, "Bash");
        assert_eq!(defs[0].description, "Run a shell command");
        assert_eq!(defs[0].input_schema["type"], "object");
    }

    #[test]
    fn tool_set_produces_non_none_api_tools() {
        use crate::openai_shared::tools_json_from_tool_set;
        use crate::tools::ToolSet;

        let tool_set = ToolSet::standard();
        let tools_json = tools_json_from_tool_set(&tool_set);
        // Must round-trip through tools_json_to_anthropic and yield non-None
        let api_tools = tools_json_to_anthropic(&tools_json);
        assert!(api_tools.is_some(), "api_tools should not be None");
        let defs = api_tools.unwrap();
        // standard() has 5 tools: Read, Write, Glob, Grep, Bash
        assert_eq!(defs.len(), 5);
        assert!(defs.iter().any(|d| d.name == "Bash"));
    }

    #[test]
    fn builder_defaults() {
        let a = Anthropic::new("claude-opus-4-6");
        assert_eq!(a.model, "claude-opus-4-6");
        assert_eq!(a.max_tokens, 16384);
        assert_eq!(a.max_turns, 20);
        assert!(a.system_prompt.is_none());
        assert!(a.tool_set.is_none());
    }

    #[test]
    fn builder_chaining() {
        let a = Anthropic::new("model")
            .api_key("sk-test")
            .system_prompt("Be helpful")
            .max_tokens(4096)
            .max_turns(5);
        assert_eq!(a.api_key, "sk-test");
        assert_eq!(a.system_prompt.as_deref(), Some("Be helpful"));
        assert_eq!(a.max_tokens, 4096);
        assert_eq!(a.max_turns, 5);
    }
}

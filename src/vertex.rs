//! Vertex AI Gemini `generateContent` backend.

use crate::openai_shared::{
    NoOpExecutor, ToolSetExecutor, agent_output_to_sdk, build_agent_loop, tools_json_from_tool_set,
};
use crate::tools::ToolSet;
use crate::{Backend, Error, Output};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ApiRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<Content>,
    contents: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<VertexTool>>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Content {
    #[serde(skip_serializing_if = "String::is_empty", default)]
    role: String,
    parts: Vec<Part>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
struct Part {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function_call: Option<FunctionCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    function_response: Option<FunctionResponse>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct FunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    name: String,
    args: serde_json::Value,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct FunctionResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    name: String,
    response: serde_json::Value,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
struct VertexTool {
    function_declarations: Vec<FunctionDeclaration>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct FunctionDeclaration {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiResponse {
    #[serde(default)]
    candidates: Vec<Candidate>,
    #[serde(default)]
    usage_metadata: UsageMetadata,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    content: Content,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct UsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
}

pub struct Vertex {
    client: reqwest::Client,
    base_url: String,
    project_id: String,
    location: String,
    access_token: String,
    model: String,
    system_prompt: Option<String>,
    tool_set: Option<ToolSet>,
    timeout: Option<Duration>,
    max_turns: u32,
}

impl Vertex {
    pub fn new(
        project_id: impl Into<String>,
        location: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        let location = location.into();
        Self {
            client: reqwest::Client::new(),
            base_url: format!("https://{location}-aiplatform.googleapis.com/v1"),
            project_id: project_id.into(),
            location,
            access_token: String::new(),
            model: model.into(),
            system_prompt: None,
            tool_set: None,
            timeout: None,
            max_turns: 20,
        }
    }

    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    pub fn access_token(mut self, token: impl Into<String>) -> Self {
        self.access_token = token.into();
        self
    }

    pub fn access_token_env(mut self, var: &str) -> Self {
        self.access_token = std::env::var(var).unwrap_or_default();
        self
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
}

fn agent_messages_to_vertex(
    messages: &[llm_agent::ChatMessage],
) -> (Option<Content>, Vec<Content>) {
    let mut system_parts = Vec::new();
    let mut contents = Vec::new();
    let mut tool_names_by_id = HashMap::new();

    for msg in messages {
        match msg.role.as_str() {
            "system" => push_text_part(&mut system_parts, msg.content.as_deref()),
            "user" => contents.push(text_content("user", msg.content.as_deref())),
            "assistant" => {
                remember_tool_names(msg, &mut tool_names_by_id);
                contents.push(assistant_message_to_vertex(msg));
            }
            "tool" => contents.push(tool_result_to_vertex(msg, &tool_names_by_id)),
            _ => {}
        }
    }

    let system_instruction = if system_parts.is_empty() {
        None
    } else {
        Some(Content {
            role: String::new(),
            parts: system_parts,
        })
    };
    (system_instruction, contents)
}

fn remember_tool_names(
    msg: &llm_agent::ChatMessage,
    tool_names_by_id: &mut HashMap<String, String>,
) {
    for call in msg.tool_calls.as_deref().unwrap_or_default() {
        if !call.id.is_empty() {
            tool_names_by_id.insert(call.id.clone(), call.function.name.clone());
        }
    }
}

fn push_text_part(parts: &mut Vec<Part>, text: Option<&str>) {
    if let Some(text) = text {
        if !text.is_empty() {
            parts.push(Part {
                text: Some(text.to_string()),
                ..Default::default()
            });
        }
    }
}

fn text_content(role: &str, text: Option<&str>) -> Content {
    let mut parts = Vec::new();
    push_text_part(&mut parts, text);
    Content {
        role: role.to_string(),
        parts,
    }
}

fn assistant_message_to_vertex(msg: &llm_agent::ChatMessage) -> Content {
    let mut parts = Vec::new();
    push_text_part(&mut parts, msg.content.as_deref());
    for call in msg.tool_calls.as_deref().unwrap_or_default() {
        parts.push(Part {
            function_call: Some(FunctionCall {
                id: non_empty_string(call.id.clone()),
                name: call.function.name.clone(),
                args: parse_arguments(&call.function.arguments),
            }),
            ..Default::default()
        });
    }
    Content {
        role: "model".into(),
        parts,
    }
}

fn tool_result_to_vertex(
    msg: &llm_agent::ChatMessage,
    tool_names_by_id: &HashMap<String, String>,
) -> Content {
    let id = msg.tool_call_id.clone().unwrap_or_default();
    let name = tool_names_by_id
        .get(&id)
        .cloned()
        .unwrap_or_else(|| id.clone());
    let response = serde_json::json!({ "content": msg.content.clone().unwrap_or_default() });
    Content {
        role: "user".into(),
        parts: vec![Part {
            function_response: Some(FunctionResponse {
                id: non_empty_string(id),
                name,
                response,
            }),
            ..Default::default()
        }],
    }
}

fn parse_arguments(arguments: &str) -> serde_json::Value {
    serde_json::from_str(arguments)
        .unwrap_or_else(|_| serde_json::json!({ "arguments": arguments }))
}

fn non_empty_string(value: String) -> Option<String> {
    if value.is_empty() { None } else { Some(value) }
}

fn tools_json_to_vertex(tools: &serde_json::Value) -> Option<Vec<VertexTool>> {
    let declarations: Vec<FunctionDeclaration> = tools
        .as_array()?
        .iter()
        .filter_map(tool_json_to_declaration)
        .collect();
    if declarations.is_empty() {
        None
    } else {
        Some(vec![VertexTool {
            function_declarations: declarations,
        }])
    }
}

fn tool_json_to_declaration(tool: &serde_json::Value) -> Option<FunctionDeclaration> {
    let function = tool.get("function")?;
    Some(FunctionDeclaration {
        name: function.get("name")?.as_str()?.to_string(),
        description: function
            .get("description")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string(),
        parameters: function.get("parameters")?.clone(),
    })
}

fn parse_api_response(
    resp: ApiResponse,
) -> Result<(llm_agent::Response, llm_agent::Usage), Box<dyn std::error::Error + Send + Sync>> {
    let candidate = resp
        .candidates
        .into_iter()
        .next()
        .ok_or_else(|| Error::Parse("no candidates in response".into()))?;
    let parts: Vec<llm_agent::Part> = candidate
        .content
        .parts
        .into_iter()
        .filter_map(vertex_part_to_agent)
        .collect();
    let has_tool_calls = parts
        .iter()
        .any(|part| matches!(part, llm_agent::Part::ToolUse(_)));
    let finish_reason = if has_tool_calls {
        "tool_calls".to_string()
    } else {
        finish_reason_from_vertex(candidate.finish_reason.as_deref())
    };
    let usage = llm_agent::Usage {
        input_tokens: resp.usage_metadata.prompt_token_count,
        output_tokens: resp.usage_metadata.candidates_token_count,
        reasoning_tokens: resp.usage_metadata.thoughts_token_count,
    };

    Ok((
        llm_agent::Response {
            parts,
            finish_reason,
        },
        usage,
    ))
}

fn vertex_part_to_agent(part: Part) -> Option<llm_agent::Part> {
    if let Some(text) = part.text {
        if !text.is_empty() {
            return Some(llm_agent::Part::Text(text));
        }
    }
    part.function_call
        .map(|call| llm_agent::Part::ToolUse(function_call_to_agent(call)))
}

fn function_call_to_agent(call: FunctionCall) -> llm_agent::ToolCall {
    llm_agent::ToolCall {
        id: call.id.unwrap_or_default(),
        call_type: "function".into(),
        function: llm_agent::FunctionCall {
            name: call.name,
            arguments: serde_json::to_string(&call.args).unwrap_or_default(),
        },
    }
}

fn finish_reason_from_vertex(reason: Option<&str>) -> String {
    match reason.unwrap_or_default() {
        "MAX_TOKENS" => "length".to_string(),
        _ => "stop".to_string(),
    }
}

impl Vertex {
    fn generate_content_url(&self) -> String {
        format!(
            "{}/projects/{}/locations/{}/publishers/google/models/{}:generateContent",
            self.base_url, self.project_id, self.location, self.model
        )
    }

    fn build_request(
        &self,
        system_instruction: Option<Content>,
        contents: Vec<Content>,
        tools: Option<Vec<VertexTool>>,
    ) -> reqwest::RequestBuilder {
        let body = ApiRequest {
            system_instruction,
            contents,
            tools,
        };
        self.client
            .post(self.generate_content_url())
            .header("Authorization", format!("Bearer {}", self.access_token))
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
        system_instruction: Option<Content>,
        contents: Vec<Content>,
        tools: Option<Vec<VertexTool>>,
    ) -> Result<ApiResponse, Error> {
        let req = self.build_request(system_instruction, contents, tools);
        let resp = self.send_request(req).await?;
        resp.json().await.map_err(|e| Error::Parse(e.to_string()))
    }
}

#[async_trait::async_trait]
impl llm_agent::ChatClient for Vertex {
    async fn chat(
        &self,
        messages: &[llm_agent::ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<(llm_agent::Response, llm_agent::Usage), Box<dyn std::error::Error + Send + Sync>>
    {
        let (system_instruction, contents) = agent_messages_to_vertex(messages);
        let effective_system = system_instruction.or_else(|| {
            self.system_prompt
                .as_deref()
                .map(|prompt| text_content("", Some(prompt)))
        });
        let api_tools = tools.and_then(tools_json_to_vertex);
        let resp = self.call_api(effective_system, contents, api_tools).await?;
        parse_api_response(resp)
    }
}

#[async_trait::async_trait]
impl Backend for Vertex {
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

#[cfg(test)]
mod tests {
    use super::*;
    use llm_agent::{ChatMessage, FunctionCall, Part, ToolCall};

    fn user_message(text: &str) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: Some(text.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn builder_defaults_to_location_endpoint() {
        let vertex = Vertex::new("my-project", "us-central1", "gemini-2.5-pro");

        assert_eq!(vertex.project_id, "my-project");
        assert_eq!(vertex.location, "us-central1");
        assert_eq!(vertex.model, "gemini-2.5-pro");
        assert_eq!(
            vertex.base_url,
            "https://us-central1-aiplatform.googleapis.com/v1"
        );
        assert_eq!(vertex.max_turns, 20);
        assert!(vertex.access_token.is_empty());
        assert!(vertex.system_prompt.is_none());
        assert!(vertex.tool_set.is_none());
    }

    #[test]
    fn builder_chaining_sets_auth_and_runtime_options() {
        let vertex = Vertex::new("project", "global", "gemini-2.5-flash")
            .base_url("https://aiplatform.googleapis.com/v1")
            .access_token("ya29.test")
            .system_prompt("Be useful")
            .max_turns(5);

        assert_eq!(vertex.base_url, "https://aiplatform.googleapis.com/v1");
        assert_eq!(vertex.access_token, "ya29.test");
        assert_eq!(vertex.system_prompt.as_deref(), Some("Be useful"));
        assert_eq!(vertex.max_turns, 5);
    }

    #[test]
    fn request_url_targets_publisher_model_generate_content() {
        let vertex = Vertex::new("project-123", "europe-west4", "gemini-2.5-flash");

        assert_eq!(
            vertex.generate_content_url(),
            "https://europe-west4-aiplatform.googleapis.com/v1/projects/project-123/locations/europe-west4/publishers/google/models/gemini-2.5-flash:generateContent"
        );
    }

    #[test]
    fn user_and_system_messages_convert_to_vertex_contents() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Stay terse".into()),
                tool_calls: None,
                tool_call_id: None,
            },
            user_message("Hello"),
        ];

        let (system_instruction, contents) = agent_messages_to_vertex(&messages);

        assert_eq!(
            system_instruction.unwrap().parts[0].text.as_deref(),
            Some("Stay terse")
        );
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0].role, "user");
        assert_eq!(contents[0].parts[0].text.as_deref(), Some("Hello"));
    }

    #[test]
    fn assistant_tool_calls_and_tool_results_convert_to_vertex_parts() {
        let messages = vec![
            ChatMessage {
                role: "assistant".into(),
                content: Some("Checking".into()),
                tool_calls: Some(vec![ToolCall {
                    id: "call-1".into(),
                    call_type: "function".into(),
                    function: FunctionCall {
                        name: "Read".into(),
                        arguments: r#"{"file_path":"Cargo.toml"}"#.into(),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some("file contents".into()),
                tool_calls: None,
                tool_call_id: Some("call-1".into()),
            },
        ];

        let (_system_instruction, contents) = agent_messages_to_vertex(&messages);

        assert_eq!(contents[0].role, "model");
        assert_eq!(contents[0].parts[0].text.as_deref(), Some("Checking"));
        assert_eq!(
            contents[0].parts[1].function_call.as_ref().unwrap().name,
            "Read"
        );
        assert_eq!(contents[1].role, "user");
        assert_eq!(
            contents[1].parts[0]
                .function_response
                .as_ref()
                .unwrap()
                .name,
            "Read"
        );
        assert_eq!(
            contents[1].parts[0]
                .function_response
                .as_ref()
                .unwrap()
                .response["content"],
            "file contents"
        );
    }

    #[test]
    fn parses_text_function_calls_and_usage_from_vertex_response() {
        let api_response: ApiResponse = serde_json::from_value(serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        { "text": "Need a file" },
                        {
                            "functionCall": {
                                "id": "call-1",
                                "name": "Read",
                                "args": { "file_path": "Cargo.toml" }
                            }
                        }
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 7
            }
        }))
        .unwrap();

        let (response, usage) = parse_api_response(api_response).unwrap();

        assert_eq!(usage.input_tokens, 12);
        assert_eq!(usage.output_tokens, 7);
        assert_eq!(response.finish_reason, "tool_calls");
        assert!(matches!(&response.parts[0], Part::Text(text) if text == "Need a file"));
        let tool_call = response.tool_calls()[0];
        assert_eq!(tool_call.id, "call-1");
        assert_eq!(tool_call.function.name, "Read");
        assert_eq!(
            tool_call.function.arguments,
            r#"{"file_path":"Cargo.toml"}"#
        );
    }
}

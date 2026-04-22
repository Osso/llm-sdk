use crate::TokenUsage;

use super::{
    ContentPart, DEFAULT_INSTRUCTIONS, InputItem, OutputItem, ResponsesToolDef, ResponsesUsage,
};

pub(super) fn extract_instructions(messages: &[llm_agent::ChatMessage]) -> String {
    messages
        .iter()
        .find(|m| m.role == "system")
        .and_then(|m| m.content.clone())
        .unwrap_or_else(|| DEFAULT_INSTRUCTIONS.to_string())
}

pub(super) fn chat_message_to_input(msg: &llm_agent::ChatMessage) -> Vec<InputItem> {
    match msg.role.as_str() {
        "system" => vec![],
        "user" => {
            let content = msg.content.clone().unwrap_or_default();
            vec![InputItem::Message {
                role: "user".into(),
                content,
            }]
        }
        "assistant" => assistant_msg_to_input(msg),
        "tool" => {
            let call_id = msg.tool_call_id.clone().unwrap_or_default();
            let output = msg.content.clone().unwrap_or_default();
            vec![InputItem::FunctionCallOutput { call_id, output }]
        }
        _ => vec![],
    }
}

fn assistant_msg_to_input(msg: &llm_agent::ChatMessage) -> Vec<InputItem> {
    let mut items = Vec::new();
    if let Some(ref text) = msg.content {
        if !text.is_empty() {
            items.push(InputItem::Message {
                role: "assistant".into(),
                content: text.clone(),
            });
        }
    }
    if let Some(ref tcs) = msg.tool_calls {
        for tc in tcs {
            items.push(InputItem::FunctionCall {
                call_id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            });
        }
    }
    items
}

pub(super) fn tools_from_chat_json(
    tools: Option<&serde_json::Value>,
) -> Option<Vec<ResponsesToolDef>> {
    let arr = tools?.as_array()?;
    let defs: Vec<ResponsesToolDef> = arr.iter().filter_map(chat_tool_json_to_responses).collect();
    if defs.is_empty() { None } else { Some(defs) }
}

/// Convert a Chat Completions tool JSON to Responses API format.
fn chat_tool_json_to_responses(v: &serde_json::Value) -> Option<ResponsesToolDef> {
    let func = v.get("function")?;
    Some(ResponsesToolDef {
        tool_type: "function".into(),
        name: func.get("name")?.as_str()?.to_string(),
        description: func.get("description")?.as_str()?.to_string(),
        parameters: func
            .get("parameters")
            .cloned()
            .unwrap_or(serde_json::json!({})),
    })
}

pub(super) fn responses_usage_to_token_usage(u: &ResponsesUsage) -> TokenUsage {
    TokenUsage {
        input_tokens: u.input_tokens,
        output_tokens: u.output_tokens,
        ..Default::default()
    }
}

pub(super) fn output_items_to_parts(items: &[OutputItem]) -> Vec<llm_agent::Part> {
    items.iter().flat_map(output_item_to_parts).collect()
}

fn output_item_to_parts(item: &OutputItem) -> Vec<llm_agent::Part> {
    match item {
        OutputItem::Message { content } => content
            .iter()
            .map(|c| match c {
                ContentPart::OutputText { text } => llm_agent::Part::Text(text.clone()),
            })
            .collect(),
        OutputItem::FunctionCall {
            call_id,
            name,
            arguments,
        } => {
            vec![llm_agent::Part::ToolUse(llm_agent::ToolCall {
                id: call_id.clone(),
                call_type: "function".into(),
                function: llm_agent::FunctionCall {
                    name: name.clone(),
                    arguments: arguments.clone(),
                },
            })]
        }
    }
}

pub(super) fn has_tool_calls(items: &[OutputItem]) -> bool {
    items
        .iter()
        .any(|i| matches!(i, OutputItem::FunctionCall { .. }))
}

use super::*;

fn temp_dir(prefix: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}-{unique}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn builder_defaults() {
    let c = Codex::new("gpt-5.4");
    assert_eq!(c.model, "gpt-5.4");
    assert_eq!(c.max_turns, 20);
    assert!(c.system_prompt.is_none());
    assert!(c.tool_set.is_none());
}

#[test]
fn builder_chaining() {
    let c = Codex::new("gpt-5.4")
        .system_prompt("Be helpful")
        .max_turns(10)
        .auth_path("/tmp/test-auth.json");
    assert_eq!(c.model, "gpt-5.4");
    assert_eq!(c.system_prompt.as_deref(), Some("Be helpful"));
    assert_eq!(c.max_turns, 10);
    assert_eq!(c.auth_path, PathBuf::from("/tmp/test-auth.json"));
}

#[test]
fn auth_tokens_deserialization() {
    let json = r#"{
        "auth_mode": "chatgpt",
        "tokens": {
            "access_token": "eyJ_test",
            "refresh_token": "rt_test",
            "account_id": "fe2de890-test"
        }
    }"#;
    let auth: AuthFile = serde_json::from_str(json).unwrap();
    let tokens = auth.tokens.unwrap();
    assert_eq!(tokens.refresh_token, "rt_test");
    assert_eq!(tokens.account_id, "fe2de890-test");
}

#[test]
fn is_expired_check() {
    let tokens = AuthTokens {
        refresh: String::new(),
        access: String::new(),
        expires: 0,
        account_id: String::new(),
        id_token: None,
    };
    assert!(is_expired(&tokens));

    let future_tokens = AuthTokens {
        expires: now_millis() + 3_600_000,
        ..tokens
    };
    assert!(!is_expired(&future_tokens));
}

#[tokio::test]
async fn ensure_tokens_rereads_updated_auth_file() {
    let dir = temp_dir("codex-auth-reread");
    let auth_path = dir.join("auth.json");
    let codex = Codex::new("gpt-5.4").auth_path(&auth_path);

    let first = AuthTokens {
        refresh: "rt_first".into(),
        access: "access_first".into(),
        expires: now_millis() + 60_000,
        account_id: "acct_first".into(),
        id_token: Some("id_first".into()),
    };
    codex.write_auth_file(&first).unwrap();

    let loaded = codex.ensure_tokens().await.unwrap();
    assert_eq!(loaded.access, "access_first");

    let second = AuthTokens {
        refresh: "rt_second".into(),
        access: "access_second".into(),
        expires: now_millis() + 120_000,
        account_id: "acct_second".into(),
        id_token: Some("id_second".into()),
    };
    codex.write_auth_file(&second).unwrap();

    let reloaded = codex.ensure_tokens().await.unwrap();
    assert_eq!(reloaded.access, "access_second");
    assert_eq!(reloaded.refresh, "rt_second");
    assert_eq!(reloaded.account_id, "acct_second");
    assert_eq!(reloaded.id_token.as_deref(), Some("id_second"));
}

#[test]
fn extract_instructions_from_messages() {
    let system_msg = llm_agent::ChatMessage {
        role: "system".into(),
        content: Some("Custom".into()),
        tool_calls: None,
        tool_call_id: None,
    };
    let user_msg = llm_agent::ChatMessage {
        role: "user".into(),
        content: Some("hello".into()),
        tool_calls: None,
        tool_call_id: None,
    };
    assert_eq!(
        extract_instructions(&[system_msg, user_msg.clone()]),
        "Custom"
    );
    assert_eq!(extract_instructions(&[user_msg]), DEFAULT_INSTRUCTIONS);
}

#[test]
fn chat_message_to_input_user() {
    let msg = llm_agent::ChatMessage {
        role: "user".into(),
        content: Some("hi".into()),
        tool_calls: None,
        tool_call_id: None,
    };
    let items = chat_message_to_input(&msg);
    assert_eq!(items.len(), 1);
    let json = serde_json::to_value(&items[0]).unwrap();
    assert_eq!(json["type"], "message");
    assert_eq!(json["role"], "user");
    assert_eq!(json["content"], "hi");
}

#[test]
fn chat_message_to_input_tool_result() {
    let msg = llm_agent::ChatMessage {
        role: "tool".into(),
        content: Some("result text".into()),
        tool_calls: None,
        tool_call_id: Some("call_123".into()),
    };
    let items = chat_message_to_input(&msg);
    assert_eq!(items.len(), 1);
    let json = serde_json::to_value(&items[0]).unwrap();
    assert_eq!(json["type"], "function_call_output");
    assert_eq!(json["call_id"], "call_123");
    assert_eq!(json["output"], "result text");
}

#[test]
fn chat_message_to_input_assistant_with_tool_calls() {
    let msg = llm_agent::ChatMessage {
        role: "assistant".into(),
        content: Some("thinking...".into()),
        tool_calls: Some(vec![llm_agent::ToolCall {
            id: "call_abc".into(),
            call_type: "function".into(),
            function: llm_agent::FunctionCall {
                name: "Bash".into(),
                arguments: r#"{"command":"ls"}"#.into(),
            },
        }]),
        tool_call_id: None,
    };
    let items = chat_message_to_input(&msg);
    assert_eq!(items.len(), 2);
    let json0 = serde_json::to_value(&items[0]).unwrap();
    assert_eq!(json0["type"], "message");
    assert_eq!(json0["content"], "thinking...");
    let json1 = serde_json::to_value(&items[1]).unwrap();
    assert_eq!(json1["type"], "function_call");
    assert_eq!(json1["call_id"], "call_abc");
    assert_eq!(json1["name"], "Bash");
}

#[test]
fn chat_message_system_skipped() {
    let msg = llm_agent::ChatMessage {
        role: "system".into(),
        content: Some("system prompt".into()),
        tool_calls: None,
        tool_call_id: None,
    };
    let items = chat_message_to_input(&msg);
    assert!(items.is_empty());
}

#[test]
fn tools_from_chat_json_conversion() {
    let chat_tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Run a command",
            "parameters": {"type": "object"}
        }
    }]);
    let defs = tools_from_chat_json(Some(&chat_tools)).unwrap();
    assert_eq!(defs.len(), 1);
    assert_eq!(defs[0].name, "Bash");
    assert_eq!(defs[0].description, "Run a command");
    assert_eq!(defs[0].tool_type, "function");
}

#[test]
fn output_item_text_to_parts() {
    let items = vec![OutputItem::Message {
        content: vec![ContentPart::OutputText {
            text: "Hello".into(),
        }],
    }];
    let parts = output_items_to_parts(&items);
    assert_eq!(parts.len(), 1);
    assert!(matches!(&parts[0], llm_agent::Part::Text(t) if t == "Hello"));
}

#[test]
fn output_item_function_call_to_parts() {
    let items = vec![OutputItem::FunctionCall {
        call_id: "call_1".into(),
        name: "Bash".into(),
        arguments: r#"{"cmd":"ls"}"#.into(),
    }];
    let parts = output_items_to_parts(&items);
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        llm_agent::Part::ToolUse(tc) => {
            assert_eq!(tc.id, "call_1");
            assert_eq!(tc.function.name, "Bash");
        }
        _ => panic!("expected ToolUse"),
    }
    assert!(has_tool_calls(&items));
}

#[test]
fn parse_sse_body_reads_output_item_done_when_completed_is_empty() {
    // Current ChatGPT Codex backend: text arrives in response.output_item.done;
    // response.completed carries usage but an empty output array.
    let body = "\
data: {\"type\":\"response.created\",\"response\":{}}\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"PO\"}\n\
data: {\"type\":\"response.output_text.delta\",\"delta\":\"NG\"}\n\
data: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"PONG\",\"annotations\":[]}]}}\n\
data: {\"type\":\"response.completed\",\"response\":{\"output\":[],\"usage\":{\"input_tokens\":11,\"output_tokens\":7}}}\n";

    let resp = parse_sse_body(body).expect("should parse");
    let parts = output_items_to_parts(&resp.output);
    assert_eq!(parts.len(), 1);
    assert!(matches!(&parts[0], llm_agent::Part::Text(t) if t == "PONG"));
    let usage = resp.usage.expect("usage present");
    assert_eq!(usage.input_tokens, 11);
    assert_eq!(usage.output_tokens, 7);
}

#[test]
fn parse_sse_body_falls_back_to_inline_completed_output() {
    // Older backend shape: full output inlined in response.completed.
    let body = "\
data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":2}}}\n";

    let resp = parse_sse_body(body).expect("should parse");
    let parts = output_items_to_parts(&resp.output);
    assert_eq!(parts.len(), 1);
    assert!(matches!(&parts[0], llm_agent::Part::Text(t) if t == "hi"));
}

#[test]
fn parse_sse_body_errors_without_completed_event() {
    let body = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n";
    assert!(parse_sse_body(body).is_err());
}

#[test]
fn parse_sse_body_skips_reasoning_items() {
    // Reasoning items don't match the OutputItem enum and must be ignored.
    let body = "\
data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n\
data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}}\n\
data: {\"type\":\"response.completed\",\"response\":{\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n";

    let resp = parse_sse_body(body).expect("should parse");
    let parts = output_items_to_parts(&resp.output);
    assert_eq!(parts.len(), 1);
    assert!(matches!(&parts[0], llm_agent::Part::Text(t) if t == "ok"));
}

#[test]
fn append_response_message_records_tool_calls() {
    let dir = temp_dir("codex-msglog");
    let mut log = MessageLog::load(&dir, "codex");
    let response = llm_agent::Response {
        parts: vec![
            llm_agent::Part::Text("Checking".into()),
            llm_agent::Part::ToolUse(llm_agent::ToolCall {
                id: "call_1".into(),
                call_type: "function".into(),
                function: llm_agent::FunctionCall {
                    name: "Bash".into(),
                    arguments: r#"{"command":"pwd"}"#.into(),
                },
            }),
        ],
        finish_reason: "tool_calls".into(),
    };

    append_response_message(&mut log, &response);

    assert_eq!(log.messages().len(), 1);
    assert_eq!(log.messages()[0].role, "assistant");
    assert_eq!(log.messages()[0].content.as_deref(), Some("Checking"));
    assert_eq!(
        log.messages()[0].tool_calls.as_ref().unwrap()[0].name,
        "Bash"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn append_tool_result_records_tool_output() {
    let dir = temp_dir("codex-tool-msglog");
    let mut log = MessageLog::load(&dir, "codex");

    append_tool_result(&mut log, Some("call_1"), "ok".into());

    assert_eq!(log.messages().len(), 1);
    assert_eq!(log.messages()[0].role, "tool");
    assert_eq!(log.messages()[0].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(log.messages()[0].content.as_deref(), Some("ok"));

    let _ = std::fs::remove_dir_all(&dir);
}

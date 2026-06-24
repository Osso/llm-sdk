use llm_agent::{
    AgentLoop, ChatClient, ChatMessage, FunctionCall, HookContext, HookDecision, Part, Response,
    ToolCall, ToolExecutor, ToolHook, TurnObserver, Usage,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

fn text_response(text: &str) -> Response {
    Response {
        parts: vec![Part::Text(text.into())],
        finish_reason: "stop".into(),
    }
}

fn tool_call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        call_type: "function".into(),
        function: FunctionCall {
            name: name.into(),
            arguments: arguments.into(),
        },
    }
}

fn tool_response(calls: Vec<ToolCall>) -> Response {
    Response {
        parts: calls.into_iter().map(Part::ToolUse).collect(),
        finish_reason: "tool_calls".into(),
    }
}

struct MockClient {
    responses: Mutex<Vec<Response>>,
    calls: AtomicU32,
    messages: Mutex<Vec<Vec<ChatMessage>>>,
    tools: Mutex<Vec<Option<serde_json::Value>>>,
}

impl MockClient {
    fn new(responses: Vec<Response>) -> Self {
        Self {
            responses: Mutex::new(responses),
            calls: AtomicU32::new(0),
            messages: Mutex::new(Vec::new()),
            tools: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait::async_trait]
impl ChatClient for MockClient {
    async fn chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
    ) -> Result<(Response, Usage), Box<dyn std::error::Error + Send + Sync>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.messages.lock().unwrap().push(messages.to_vec());
        self.tools.lock().unwrap().push(tools.cloned());
        Ok((
            self.responses.lock().unwrap().remove(0),
            Usage {
                input_tokens: 10,
                output_tokens: 5,
                reasoning_tokens: 1,
            },
        ))
    }
}

struct RecordingExecutor {
    calls: Mutex<Vec<(String, String)>>,
    parallel: bool,
}

#[async_trait::async_trait]
impl ToolExecutor for RecordingExecutor {
    async fn execute(&self, name: &str, arguments: &str) -> String {
        self.calls
            .lock()
            .unwrap()
            .push((name.into(), arguments.into()));
        format!("{name}={arguments}")
    }

    fn supports_parallel(&self, _tool_name: &str) -> bool {
        self.parallel
    }
}

#[tokio::test]
async fn agent_loop_forwards_options_and_accumulates_usage() {
    let client = MockClient::new(vec![
        tool_response(vec![tool_call("c1", "Read", r#"{"path":"a"}"#)]),
        text_response("done"),
    ]);
    let executor = RecordingExecutor {
        calls: Mutex::new(Vec::new()),
        parallel: false,
    };
    let tools = serde_json::json!([{"name": "Read"}]);
    let output = AgentLoop::new(&client, &executor)
        .system_prompt("system")
        .tools_json(tools.clone())
        .run("prompt")
        .await
        .unwrap();

    assert_eq!(output.text(), "done");
    assert_eq!(output.usage.input_tokens, 20);
    assert_eq!(output.usage.output_tokens, 10);
    assert_eq!(client.calls.load(Ordering::SeqCst), 2);
    assert_eq!(client.tools.lock().unwrap()[0], Some(tools));
    assert_eq!(client.messages.lock().unwrap()[0][0].role, "system");
    assert_eq!(executor.calls.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn agent_loop_executes_parallel_safe_tools_together() {
    let client = MockClient::new(vec![
        tool_response(vec![
            tool_call("c1", "Read", r#"{"path":"a"}"#),
            tool_call("c2", "Glob", r#"{"pattern":"*.rs"}"#),
        ]),
        text_response("done"),
    ]);
    let executor = RecordingExecutor {
        calls: Mutex::new(Vec::new()),
        parallel: true,
    };

    AgentLoop::new(&client, &executor)
        .run("prompt")
        .await
        .unwrap();

    let calls = executor.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().any(|(name, _)| name == "Read"));
    assert!(calls.iter().any(|(name, _)| name == "Glob"));
}

#[tokio::test]
async fn hook_can_block_or_allow_tool_calls() {
    struct BlockingHook;

    #[async_trait::async_trait]
    impl ToolHook for BlockingHook {
        async fn pre_execute(
            &self,
            context: &HookContext<'_>,
        ) -> Result<HookDecision, Box<dyn std::error::Error + Send + Sync>> {
            if context.tool_name == "Blocked" {
                Ok(HookDecision::Block(format!(
                    "blocked turn {}",
                    context.turn
                )))
            } else {
                Ok(HookDecision::Allow)
            }
        }
    }

    let client = MockClient::new(vec![
        tool_response(vec![
            tool_call("c1", "Allowed", "{}"),
            tool_call("c2", "Blocked", "{}"),
        ]),
        text_response("done"),
    ]);
    let executor = RecordingExecutor {
        calls: Mutex::new(Vec::new()),
        parallel: false,
    };

    AgentLoop::new(&client, &executor)
        .with_hook(BlockingHook)
        .run("prompt")
        .await
        .unwrap();

    let calls = executor.calls.lock().unwrap();
    assert_eq!(calls.as_slice(), &[("Allowed".into(), "{}".into())]);
    let messages = client.messages.lock().unwrap();
    assert!(messages[1].iter().any(|message| {
        message.role == "tool" && message.content.as_deref() == Some("blocked turn 0")
    }));
}

#[tokio::test]
async fn observer_receives_turns_and_max_turns_stops_loop() {
    struct Observer {
        turns: Arc<Mutex<Vec<(u32, String, u64)>>>,
    }

    impl TurnObserver for Observer {
        fn on_turn(&self, turn: u32, response: &Response, usage: &Usage) {
            self.turns.lock().unwrap().push((
                turn,
                response.finish_reason.clone(),
                usage.input_tokens,
            ));
        }
    }

    let turns = Arc::new(Mutex::new(Vec::new()));
    let client = MockClient::new(vec![
        tool_response(vec![tool_call("c1", "Read", "{}")]),
        tool_response(vec![tool_call("c2", "Read", "{}")]),
    ]);
    let executor = RecordingExecutor {
        calls: Mutex::new(Vec::new()),
        parallel: false,
    };
    let err = AgentLoop::new(&client, executor)
        .with_observer(Observer {
            turns: Arc::clone(&turns),
        })
        .max_turns(1)
        .run("prompt")
        .await
        .unwrap_err();

    assert_eq!(err.to_string(), "exceeded max turns (1)");
    assert_eq!(
        turns.lock().unwrap().as_slice(),
        &[(0, "tool_calls".into(), 10)]
    );
}

#[test]
fn response_helpers_extract_parts() {
    let call = tool_call("c1", "Read", "{}");
    let response = Response {
        parts: vec![
            Part::Reasoning("think".into()),
            Part::Text("hello".into()),
            Part::ToolUse(call.clone()),
        ],
        finish_reason: "tool_calls".into(),
    };
    let mut usage = Usage::default();

    usage.accumulate(&Usage {
        input_tokens: 1,
        output_tokens: 2,
        reasoning_tokens: 3,
    });

    assert_eq!(response.text(), Some("hello".into()));
    assert_eq!(response.reasoning(), Some("think".into()));
    let tool_calls = response.tool_calls();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, call.id);
    assert!(response.has_tool_calls());
    assert_eq!(usage.reasoning_tokens, 3);
}

use axum::{extract::State, http::HeaderMap, routing::post, Json, Router};
use crucible_core::{Message, ModelProvider, ModelRequest, StepTag};
use crucible_llm::{
    AnthropicProvider, HybridRouter, OllamaProvider, OpenAiProvider, RoutingPolicy,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;

#[tokio::test]
async fn hybrid_router_routes_local_and_escalates_on_invalid_json_or_critical() {
    let local_calls = Arc::new(AtomicUsize::new(0));
    let cloud_calls = Arc::new(AtomicUsize::new(0));
    let return_bad_json = Arc::new(std::sync::atomic::AtomicBool::new(false));

    #[derive(Clone)]
    struct LocalState {
        calls: Arc<AtomicUsize>,
        bad_json: Arc<std::sync::atomic::AtomicBool>,
    }
    async fn mock_ollama(State(st): State<LocalState>, Json(_req): Json<Value>) -> Json<Value> {
        st.calls.fetch_add(1, Ordering::SeqCst);
        let content = if st.bad_json.load(Ordering::SeqCst) {
            "sorry I cannot format json"
        } else {
            r#"{"category":"billing"}"#
        };
        Json(json!({
            "model": "llama3.2",
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": 15,
            "eval_count": 10
        }))
    }

    async fn mock_openai(
        State(calls): State<Arc<AtomicUsize>>,
        Json(_req): Json<Value>,
    ) -> Json<Value> {
        calls.fetch_add(1, Ordering::SeqCst);
        Json(json!({
            "model": "gpt-4o-mini",
            "choices": [{"message": {"role": "assistant", "content": r#"{"category":"escalated"}"#}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32}
        }))
    }

    let l_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let l_addr = l_listener.local_addr().unwrap();
    let l_app = Router::new().route("/api/chat", post(mock_ollama)).with_state(LocalState {
        calls: local_calls.clone(),
        bad_json: return_bad_json.clone(),
    });
    let _l_srv = tokio::spawn(async move {
        let _ = axum::serve(l_listener, l_app).await;
    });

    let c_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let c_addr = c_listener.local_addr().unwrap();
    let c_app = Router::new()
        .route("/v1/chat/completions", post(mock_openai))
        .with_state(cloud_calls.clone());
    let _c_srv = tokio::spawn(async move {
        let _ = axum::serve(c_listener, c_app).await;
    });

    let local = Arc::new(OllamaProvider::new(format!("http://{l_addr}")));
    let cloud = Arc::new(OpenAiProvider::with_base_url(
        "openai",
        format!("http://{c_addr}/v1"),
        "sk-test",
    ));
    let router = HybridRouter::new(local, cloud, RoutingPolicy::default());

    // 1. Classification step routes locally with $0 cost
    let r1 = router
        .complete(&ModelRequest {
            model: "gpt-4o-mini".into(),
            messages: vec![Message::user("classify invoice")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            step_tag: StepTag::Classification,
            require_json: true,
        })
        .await
        .unwrap();
    assert_eq!(r1.provider, "ollama");
    assert_eq!(r1.cost_usd, Some(0.0));
    assert_eq!(local_calls.load(Ordering::SeqCst), 1);
    assert_eq!(cloud_calls.load(Ordering::SeqCst), 0);

    // 2. Local returns invalid JSON when require_json=true -> escalates to cloud
    return_bad_json.store(true, Ordering::SeqCst);
    let r2 = router
        .complete(&ModelRequest {
            model: "gpt-4o-mini".into(),
            messages: vec![Message::user("classify complex")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            step_tag: StepTag::Classification,
            require_json: true,
        })
        .await
        .unwrap();
    assert_eq!(r2.provider, "openai");
    assert_eq!(r2.content, r#"{"category":"escalated"}"#);
    assert_eq!(local_calls.load(Ordering::SeqCst), 2);
    assert_eq!(cloud_calls.load(Ordering::SeqCst), 1);

    // 3. Critical step goes straight to cloud
    let r3 = router
        .complete(&ModelRequest {
            model: "gpt-4o-mini".into(),
            messages: vec![Message::user("execute critical reasoning")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            step_tag: StepTag::Critical,
            require_json: false,
        })
        .await
        .unwrap();
    assert_eq!(r3.provider, "openai");
    assert_eq!(local_calls.load(Ordering::SeqCst), 2);
    assert_eq!(cloud_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn anthropic_provider_parses_text_and_tool_use() {
    async fn mock_anthropic(headers: HeaderMap, Json(_req): Json<Value>) -> Json<Value> {
        assert_eq!(headers.get("x-api-key").unwrap(), "ant-key");
        assert_eq!(headers.get("anthropic-version").unwrap(), "2023-06-01");
        Json(json!({
            "model": "claude-3-5-sonnet-20241022",
            "content": [
                {"type": "text", "text": "Checking file"},
                {"type": "tool_use", "id": "toolu_1", "name": "read_doc", "input": {"path": "/docs/a.md"}}
            ],
            "usage": {"input_tokens": 50, "output_tokens": 25}
        }))
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route("/v1/messages", post(mock_anthropic));
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let prov = AnthropicProvider::with_base_url(format!("http://{addr}"), "ant-key");
    let resp = prov
        .complete(&ModelRequest {
            model: "claude-3-5-sonnet-20241022".into(),
            messages: vec![Message::system("Be concise"), Message::user("Read a.md")],
            tools: vec![],
            temperature: Some(0.0),
            max_tokens: Some(512),
            step_tag: StepTag::General,
            require_json: false,
        })
        .await
        .unwrap();

    assert_eq!(resp.provider, "anthropic");
    assert_eq!(resp.content, "Checking file");
    assert_eq!(resp.tool_calls.len(), 1);
    assert_eq!(resp.tool_calls[0].name, "read_doc");
    assert_eq!(resp.usage.total_tokens, 75);
}

#[tokio::test]
async fn openai_provider_streams_sse_token_deltas() {
    use axum::response::sse::{Event, Sse};
    use futures::stream;
    use std::convert::Infallible;

    async fn mock_sse() -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
        let chunks = vec![
            Ok(Event::default().data(r#"{"model":"gpt-4o-mini","choices":[{"delta":{"content":"Hello "}}]}"#)),
            Ok(Event::default().data(r#"{"model":"gpt-4o-mini","choices":[{"delta":{"content":"Crucible!"}}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#)),
            Ok(Event::default().data("[DONE]")),
        ];
        Sse::new(stream::iter(chunks))
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route("/v1/chat/completions", post(mock_sse));
    let _srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let prov = OpenAiProvider::with_base_url("openai", format!("http://{addr}/v1"), "sk-test");
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let resp = prov
        .complete_stream(
            &ModelRequest {
                model: "gpt-4o-mini".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                temperature: None,
                max_tokens: None,
                step_tag: StepTag::General,
                require_json: false,
            },
            tx,
        )
        .await
        .unwrap();

    let mut deltas = Vec::new();
    while let Ok(d) = rx.try_recv() {
        deltas.push(d);
    }
    assert_eq!(deltas, vec!["Hello ", "Crucible!"]);
    assert_eq!(resp.content, "Hello Crucible!");
    assert_eq!(resp.usage.total_tokens, 14);
}

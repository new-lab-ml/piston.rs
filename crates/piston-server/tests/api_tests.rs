use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use piston_db::ModelParams;
use piston_server::build_router;
use piston_server::state::{
    AppState, InferenceBackend, InferenceRequest, InferenceSummary, ModelEntry, StreamEvent,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

struct MockBackend {
    chunks: Vec<String>,
    prompt_tokens: usize,
    generated_tokens: usize,
    finish_reason: &'static str,
    recorded_requests: Mutex<Vec<InferenceRequest>>,
}

impl MockBackend {
    fn with_chunks(
        chunks: Vec<&str>,
        generated_tokens: usize,
        finish_reason: &'static str,
    ) -> Self {
        Self {
            chunks: chunks.into_iter().map(String::from).collect(),
            prompt_tokens: 16,
            generated_tokens,
            finish_reason,
            recorded_requests: Mutex::new(Vec::new()),
        }
    }
}

impl InferenceBackend for MockBackend {
    fn stream_generate(
        &self,
        _entry: ModelEntry,
        request: InferenceRequest,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) {
        self.recorded_requests.lock().unwrap().push(request.clone());
        let mut matcher =
            piston_server::reasoning::StopSequenceMatcher::new(request.stop_sequences);
        let mut hit_stop = false;

        for piece in &self.chunks {
            let (emit, stopped) = matcher.push(piece);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Chunk(emit));
            }
            if stopped {
                hit_stop = true;
                break;
            }
        }
        if !hit_stop {
            let tail = matcher.finish();
            if !tail.is_empty() {
                let _ = tx.send(StreamEvent::Chunk(tail));
            }
        }
        let finish_reason = if hit_stop { "stop" } else { self.finish_reason };
        let _ = tx.send(StreamEvent::Finished(InferenceSummary {
            prompt_tokens: self.prompt_tokens,
            generated_tokens: self.generated_tokens,
            finish_reason,
        }));
    }
}

fn test_models() -> Vec<ModelEntry> {
    vec![
        ModelEntry {
            id: "phi4".to_string(),
            gguf_path: PathBuf::from("/tmp/phi4.gguf"),
            system_prompt: Some("You are helpful.".to_string()),
            params: ModelParams::default(),
            created_at: 1_700_000_000,
        },
        ModelEntry {
            id: "qwen3".to_string(),
            gguf_path: PathBuf::from("/tmp/qwen3.gguf"),
            system_prompt: None,
            params: ModelParams::default(),
            created_at: 1_700_000_100,
        },
    ]
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

async fn body_text(resp: axum::response::Response) -> String {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn models_and_health_endpoints() {
    let backend = Arc::new(MockBackend::with_chunks(vec!["ok"], 1, "stop"));
    let app = build_router(AppState::new(test_models(), backend));

    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json = body_json(resp).await;
    assert_eq!(json["status"], "ok");
    assert_eq!(json["models"], json!(["phi4", "qwen3"]));

    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json = body_json(resp).await;
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"][0]["id"], "phi4");
    assert_eq!(json["data"][1]["id"], "qwen3");

    let resp = app
        .clone()
        .oneshot(Request::get("/v1/models/phi4").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_json(resp).await["id"], "phi4");

    let resp = app
        .oneshot(
            Request::get("/v1/models/missing")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let err = body_json(resp).await;
    assert_eq!(err["error"]["code"], "model_not_found");
    assert_eq!(err["error"]["param"], "model");
}

#[tokio::test]
async fn chat_completions_extracts_reasoning_and_respects_stop() {
    let backend = Arc::new(MockBackend::with_chunks(
        vec![
            "<th",
            "ink>\n2+2 is 4",
            "</thi",
            "nk>\nAnswer: 4",
            "STOP_HERE",
            "ignored",
        ],
        12,
        "stop",
    ));
    let app = build_router(AppState::new(test_models(), backend));

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "phi4",
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "stop": "STOP_HERE"
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_json(resp).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "2+2 is 4"
    );
    assert_eq!(body["choices"][0]["message"]["content"], "Answer: 4");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
}

#[tokio::test]
async fn chat_completions_streaming_emits_reasoning_content_and_usage() {
    let backend = Arc::new(MockBackend::with_chunks(
        vec!["<think>plan</think>\n", "Hello!"],
        6,
        "stop",
    ));
    let app = build_router(AppState::new(test_models(), backend));

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "qwen3",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": true,
                "stream_options": {"include_usage": true}
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = body_text(resp).await;
    assert!(sse.contains("\"reasoning_content\":\"plan\""));
    assert!(sse.contains("\"content\":\"Hello!\""));
    assert!(sse.contains("\"finish_reason\":\"stop\""));
    assert!(sse.contains("\"total_tokens\":22"));
    assert!(sse.contains("data: [DONE]"));
}

#[tokio::test]
async fn responses_api_non_streaming_store_and_previous_response_id() {
    let backend = Arc::new(MockBackend::with_chunks(
        vec!["<thought>deduce</thought>\nParis."],
        8,
        "stop",
    ));
    let app = build_router(AppState::new(test_models(), backend.clone()));

    let req1 = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "phi4",
                "input": "Capital of France?",
                "reasoning": {"effort": "medium"}
            })
            .to_string(),
        ))
        .unwrap();

    let resp1 = app.clone().oneshot(req1).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1 = body_json(resp1).await;
    let resp_id = body1["id"].as_str().unwrap().to_string();
    assert_eq!(body1["object"], "response");
    assert_eq!(body1["status"], "completed");
    assert_eq!(body1["output_text"], "Paris.");
    assert_eq!(body1["output"][0]["type"], "reasoning");
    assert_eq!(body1["output"][1]["type"], "message");

    // Retrieve stored response
    let get_resp = app
        .clone()
        .oneshot(
            Request::get(format!("/v1/responses/{resp_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);

    // Follow-up using previous_response_id
    let req2 = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "phi4",
                "previous_response_id": resp_id,
                "input": "And its population?"
            })
            .to_string(),
        ))
        .unwrap();
    let resp2 = app.clone().oneshot(req2).await.unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);

    {
        let recorded = backend.recorded_requests.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[1].messages.len() >= 4); // system + user1 + assistant1 + user2
    }

    // Delete stored response
    let del_resp = app
        .clone()
        .oneshot(
            Request::delete(format!("/v1/responses/{resp_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_resp.status(), StatusCode::OK);
    assert_eq!(body_json(del_resp).await["deleted"], true);

    let get_after_del = app
        .oneshot(
            Request::get(format!("/v1/responses/{resp_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_after_del.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn responses_api_streaming_events() {
    let backend = Arc::new(MockBackend::with_chunks(
        vec!["<think>hmm</think>\nDone"],
        5,
        "stop",
    ));
    let app = build_router(AppState::new(test_models(), backend));

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "phi4",
                "input": [{"role": "user", "content": "Hello"}],
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse = body_text(resp).await;
    assert!(sse.contains("event: response.created"));
    assert!(sse.contains("event: response.reasoning_text.delta"));
    assert!(sse.contains("event: response.output_text.delta"));
    assert!(sse.contains("event: response.completed"));
}

#[tokio::test]
async fn custom_openai_error_handling() {
    let backend = Arc::new(MockBackend::with_chunks(vec!["ok"], 1, "stop"));
    let app = build_router(AppState::new(test_models(), backend));

    // Missing Content-Type -> 415
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .body(Body::from("{}"))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(
        body_json(resp).await["error"]["code"],
        "unsupported_media_type"
    );

    // Malformed JSON -> 400
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("{bad json"))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(body_json(resp).await["error"]["code"], "invalid_json");

    // Invalid temperature -> 400 with param
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "phi4",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 9.9
            })
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err = body_json(resp).await;
    assert_eq!(err["error"]["param"], "temperature");
    assert_eq!(err["error"]["type"], "invalid_request_error");

    // Unknown endpoint -> 404 JSON
    let resp = app
        .clone()
        .oneshot(Request::get("/v1/nonexistent").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(body_json(resp).await["error"]["code"], "unknown_endpoint");

    // Method not allowed -> 405 JSON
    let resp = app
        .oneshot(Request::delete("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(body_json(resp).await["error"]["code"], "method_not_allowed");
}

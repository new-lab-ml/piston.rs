use std::convert::Infallible;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use tokio::sync::mpsc;

use crate::error::{ApiJson, ServerError};
use crate::prompt::{normalize_chat_messages, validate_generation_params};
use crate::reasoning::{ParsedSegment, ReasoningStreamParser};
use crate::state::{AppState, InferenceRequest, StreamEvent, next_id, unix_timestamp};
use crate::types::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatResponseMessage, CompletionTokensDetails, Usage,
};

pub async fn chat_completions(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<ChatCompletionRequest>,
) -> Result<Response, ServerError> {
    if let Some(n) = req.n
        && n != 1
    {
        return Err(ServerError::invalid_param(
            "n",
            "unsupported_value",
            "Only `n = 1` is supported",
        ));
    }

    let entry = state.get_model(&req.model)?;
    let messages = normalize_chat_messages(
        &req.messages,
        entry.system_prompt.as_deref(),
        req.reasoning_effort,
    )?;

    let validated = validate_generation_params(
        &entry.params,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.max_completion_tokens.or(req.max_tokens),
        req.seed,
        req.stop,
    )?;

    let inference_req = InferenceRequest {
        messages,
        max_tokens: validated.max_tokens,
        sampler: validated.sampler,
        stop_sequences: validated.stop_sequences,
    };

    let include_reasoning = req.include_reasoning.unwrap_or(true);
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel();
    state
        .backend
        .stream_generate(entry.clone(), inference_req, tx);

    let id = next_id("chatcmpl-");
    let created = unix_timestamp();
    let model = entry.id;

    if !stream {
        let mut parser = ReasoningStreamParser::new();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut summary = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Chunk(piece) => {
                    for seg in parser.push(&piece) {
                        collect_segment(&seg, include_reasoning, &mut reasoning, &mut content);
                    }
                }
                StreamEvent::Finished(s) => {
                    for seg in parser.finish() {
                        collect_segment(&seg, include_reasoning, &mut reasoning, &mut content);
                    }
                    summary = Some(s);
                    break;
                }
                StreamEvent::Error(err) => return Err(err),
            }
        }

        let summary = summary.ok_or_else(|| ServerError::Internal {
            message: "Inference stream terminated unexpectedly".to_string(),
        })?;

        let usage = build_usage(summary.prompt_tokens, summary.generated_tokens, &reasoning);
        let resp = ChatCompletionResponse {
            id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant",
                    content,
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                },
                finish_reason: summary.finish_reason,
            }],
            usage,
            system_fingerprint: Some("piston".to_string()),
        };
        return Ok(Json(resp).into_response());
    }

    let sse_stream =
        build_chat_sse_stream(id, created, model, include_reasoning, include_usage, rx);
    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}

fn collect_segment(
    seg: &ParsedSegment,
    include_reasoning: bool,
    reasoning: &mut String,
    content: &mut String,
) {
    match seg {
        ParsedSegment::Reasoning(t) => {
            if include_reasoning {
                reasoning.push_str(t);
            }
        }
        ParsedSegment::Content(t) => content.push_str(t),
    }
}

fn build_usage(prompt_tokens: usize, completion_tokens: usize, reasoning: &str) -> Usage {
    let reasoning_tokens = estimate_reasoning_tokens(reasoning, completion_tokens);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
        completion_tokens_details: (reasoning_tokens > 0)
            .then_some(CompletionTokensDetails { reasoning_tokens }),
    }
}

pub(crate) fn estimate_reasoning_tokens(reasoning: &str, completion_tokens: usize) -> usize {
    if reasoning.is_empty() || completion_tokens == 0 {
        return 0;
    }
    reasoning.chars().count().div_ceil(4).min(completion_tokens)
}

fn build_chat_sse_stream(
    id: String,
    created: i64,
    model: String,
    include_reasoning: bool,
    include_usage: bool,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (out_tx, out_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let mut parser = ReasoningStreamParser::new();
        let mut reasoning_chars = 0usize;

        let role_chunk = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant"),
                    content: Some(String::new()),
                    reasoning_content: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if !send_json_event(&out_tx, &role_chunk) {
            return;
        }

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Chunk(piece) => {
                    for seg in parser.push(&piece) {
                        if !emit_segment_chunk(
                            &out_tx,
                            &id,
                            created,
                            &model,
                            seg,
                            include_reasoning,
                            &mut reasoning_chars,
                        ) {
                            return;
                        }
                    }
                }
                StreamEvent::Finished(summary) => {
                    for seg in parser.finish() {
                        if !emit_segment_chunk(
                            &out_tx,
                            &id,
                            created,
                            &model,
                            seg,
                            include_reasoning,
                            &mut reasoning_chars,
                        ) {
                            return;
                        }
                    }

                    let final_chunk = ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta::default(),
                            finish_reason: Some(summary.finish_reason),
                        }],
                        usage: None,
                    };
                    if !send_json_event(&out_tx, &final_chunk) {
                        return;
                    }

                    if include_usage {
                        let reasoning_tokens =
                            if reasoning_chars > 0 && summary.generated_tokens > 0 {
                                reasoning_chars.div_ceil(4).min(summary.generated_tokens)
                            } else {
                                0
                            };
                        let usage_chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model.clone(),
                            choices: Vec::new(),
                            usage: Some(Usage {
                                prompt_tokens: summary.prompt_tokens,
                                completion_tokens: summary.generated_tokens,
                                total_tokens: summary.prompt_tokens + summary.generated_tokens,
                                completion_tokens_details: (reasoning_tokens > 0)
                                    .then_some(CompletionTokensDetails { reasoning_tokens }),
                            }),
                        };
                        if !send_json_event(&out_tx, &usage_chunk) {
                            return;
                        }
                    }

                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
                StreamEvent::Error(err) => {
                    let (_, body) = err.status_and_body();
                    let _ = send_json_event(&out_tx, &body);
                    let _ = out_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }
    });

    tokio_stream::wrappers::UnboundedReceiverStream::new(out_rx)
}

fn emit_segment_chunk(
    out_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    id: &str,
    created: i64,
    model: &str,
    seg: ParsedSegment,
    include_reasoning: bool,
    reasoning_chars: &mut usize,
) -> bool {
    let delta = match seg {
        ParsedSegment::Reasoning(text) => {
            if !include_reasoning || text.is_empty() {
                return true;
            }
            *reasoning_chars += text.chars().count();
            ChatDelta {
                role: None,
                content: None,
                reasoning_content: Some(text),
            }
        }
        ParsedSegment::Content(text) => {
            if text.is_empty() {
                return true;
            }
            ChatDelta {
                role: None,
                content: Some(text),
                reasoning_content: None,
            }
        }
    };

    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason: None,
        }],
        usage: None,
    };
    send_json_event(out_tx, &chunk)
}

fn send_json_event<T: serde::Serialize>(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    value: &T,
) -> bool {
    match Event::default().json_data(value) {
        Ok(ev) => tx.send(Ok(ev)).is_ok(),
        Err(_) => false,
    }
}

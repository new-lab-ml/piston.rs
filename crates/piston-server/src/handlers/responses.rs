use std::convert::Infallible;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::error::{ApiJson, ServerError};
use crate::handlers::chat::estimate_reasoning_tokens;
use crate::prompt::{
    NormalizedMessage, Role, normalize_response_input, validate_generation_params,
};
use crate::reasoning::{ParsedSegment, ReasoningStreamParser};
use crate::state::{AppState, InferenceRequest, StreamEvent, next_id, unix_timestamp};
use crate::types::{
    CreateResponseRequest, DeleteResponseResult, IncompleteDetails, OutputContentPart,
    OutputTokensDetails, ReasoningConfig, ReasoningSummaryPart, ReasoningTextPart, ResponseObject,
    ResponseOutputItem, ResponseUsage,
};

pub async fn create_response(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<CreateResponseRequest>,
) -> Result<Response, ServerError> {
    let entry = state.get_model(&req.model)?;

    let prior_history = match req.previous_response_id.as_deref() {
        Some(prev_id) => {
            let stored = state
                .responses
                .get(prev_id)
                .ok_or_else(|| ServerError::NotFound {
                    message: format!("Response `{prev_id}` not found"),
                    code: Some("response_not_found".to_string()),
                })?;
            Some(stored.history)
        }
        None => None,
    };

    let reasoning_effort = req.reasoning.as_ref().and_then(|r| r.effort);
    let messages = normalize_response_input(
        &req.input,
        req.instructions.as_deref(),
        entry.system_prompt.as_deref(),
        prior_history.as_deref(),
        reasoning_effort,
    )?;

    let validated = validate_generation_params(
        &entry.params,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repetition_penalty,
        req.max_output_tokens,
        req.seed,
        req.stop,
    )?;

    let temperature = validated.sampler.temperature;
    let top_p = validated.sampler.top_p;
    let inference_req = InferenceRequest {
        messages: messages.clone(),
        max_tokens: validated.max_tokens,
        sampler: validated.sampler,
        stop_sequences: validated.stop_sequences,
    };

    let store = req.store.unwrap_or(true);
    let stream = req.stream.unwrap_or(false);
    let resp_id = next_id("resp_");
    let created_at = unix_timestamp();

    let (tx, mut rx) = mpsc::unbounded_channel();
    state
        .backend
        .stream_generate(entry.clone(), inference_req, tx);

    let ctx = ResponseBuildCtx {
        resp_id,
        created_at,
        model: entry.id,
        instructions: req.instructions,
        max_output_tokens: req.max_output_tokens,
        previous_response_id: req.previous_response_id,
        reasoning: req.reasoning,
        temperature,
        top_p,
        metadata: req.metadata,
        store,
        history: messages,
    };

    if !stream {
        let mut parser = ReasoningStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut summary = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Chunk(piece) => {
                    for seg in parser.push(&piece) {
                        match seg {
                            ParsedSegment::Reasoning(t) => reasoning.push_str(&t),
                            ParsedSegment::Content(t) => content.push_str(&t),
                        }
                    }
                }
                StreamEvent::Finished(s) => {
                    for seg in parser.finish() {
                        match seg {
                            ParsedSegment::Reasoning(t) => reasoning.push_str(&t),
                            ParsedSegment::Content(t) => content.push_str(&t),
                        }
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

        let response = finalize_response_object(
            &ctx,
            &reasoning,
            &content,
            summary.prompt_tokens,
            summary.generated_tokens,
            summary.finish_reason,
        );

        if ctx.store {
            let mut full_history = ctx.history;
            full_history.push(NormalizedMessage {
                role: Role::Assistant,
                content,
            });
            state.responses.insert(response.clone(), full_history);
        }

        return Ok(Json(response).into_response());
    }

    let sse_stream = build_responses_sse_stream(state, ctx, rx);
    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response())
}

pub async fn get_response(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
) -> Result<Json<ResponseObject>, ServerError> {
    let stored = state
        .responses
        .get(&response_id)
        .ok_or_else(|| ServerError::NotFound {
            message: format!("Response `{response_id}` not found"),
            code: Some("response_not_found".to_string()),
        })?;
    Ok(Json(stored.response))
}

pub async fn delete_response(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
) -> Result<Json<DeleteResponseResult>, ServerError> {
    if !state.responses.delete(&response_id) {
        return Err(ServerError::NotFound {
            message: format!("Response `{response_id}` not found"),
            code: Some("response_not_found".to_string()),
        });
    }
    Ok(Json(DeleteResponseResult {
        id: response_id,
        object: "response",
        deleted: true,
    }))
}

struct ResponseBuildCtx {
    resp_id: String,
    created_at: i64,
    model: String,
    instructions: Option<String>,
    max_output_tokens: Option<usize>,
    previous_response_id: Option<String>,
    reasoning: Option<ReasoningConfig>,
    temperature: f32,
    top_p: f32,
    metadata: Option<Value>,
    store: bool,
    history: Vec<NormalizedMessage>,
}

fn finalize_response_object(
    ctx: &ResponseBuildCtx,
    reasoning: &str,
    content: &str,
    prompt_tokens: usize,
    generated_tokens: usize,
    finish_reason: &'static str,
) -> ResponseObject {
    let (status, incomplete_details) = if finish_reason == "length" {
        (
            "incomplete",
            Some(IncompleteDetails {
                reason: "max_output_tokens",
            }),
        )
    } else {
        ("completed", None)
    };

    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(ResponseOutputItem::Reasoning {
            id: next_id("rs_"),
            status: "completed",
            summary: vec![ReasoningSummaryPart {
                part_type: "summary_text",
                text: reasoning.to_string(),
            }],
            content: vec![ReasoningTextPart {
                part_type: "reasoning_text",
                text: reasoning.to_string(),
            }],
        });
    }

    output.push(ResponseOutputItem::Message {
        id: next_id("msg_"),
        status: "completed",
        role: "assistant",
        content: vec![OutputContentPart {
            part_type: "output_text",
            text: content.to_string(),
            annotations: Vec::new(),
        }],
    });

    let reasoning_tokens = estimate_reasoning_tokens(reasoning, generated_tokens);
    let usage = ResponseUsage {
        input_tokens: prompt_tokens,
        output_tokens: generated_tokens,
        total_tokens: prompt_tokens + generated_tokens,
        output_tokens_details: (reasoning_tokens > 0)
            .then_some(OutputTokensDetails { reasoning_tokens }),
    };

    ResponseObject {
        id: ctx.resp_id.clone(),
        object: "response",
        created_at: ctx.created_at,
        status,
        error: None,
        incomplete_details,
        instructions: ctx.instructions.clone(),
        max_output_tokens: ctx.max_output_tokens,
        model: ctx.model.clone(),
        output,
        output_text: content.to_string(),
        previous_response_id: ctx.previous_response_id.clone(),
        reasoning: ctx.reasoning.clone(),
        temperature: ctx.temperature,
        top_p: ctx.top_p,
        usage: Some(usage),
        metadata: ctx.metadata.clone(),
    }
}

fn build_responses_sse_stream(
    state: AppState,
    ctx: ResponseBuildCtx,
    mut rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let (out_tx, out_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let mut seq = 0u64;
        let mut next_seq = || {
            let s = seq;
            seq += 1;
            s
        };

        let initial_resp = ResponseObject {
            id: ctx.resp_id.clone(),
            object: "response",
            created_at: ctx.created_at,
            status: "in_progress",
            error: None,
            incomplete_details: None,
            instructions: ctx.instructions.clone(),
            max_output_tokens: ctx.max_output_tokens,
            model: ctx.model.clone(),
            output: Vec::new(),
            output_text: String::new(),
            previous_response_id: ctx.previous_response_id.clone(),
            reasoning: ctx.reasoning.clone(),
            temperature: ctx.temperature,
            top_p: ctx.top_p,
            usage: None,
            metadata: ctx.metadata.clone(),
        };

        if !emit_named_event(
            &out_tx,
            "response.created",
            &json!({
                "type": "response.created",
                "sequence_number": next_seq(),
                "response": initial_resp,
            }),
        ) || !emit_named_event(
            &out_tx,
            "response.in_progress",
            &json!({
                "type": "response.in_progress",
                "sequence_number": next_seq(),
                "response": initial_resp,
            }),
        ) {
            return;
        }

        let mut parser = ReasoningStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();

        let mut next_output_index = 0usize;
        let mut reasoning_item_id: Option<String> = None;
        let mut reasoning_output_index: Option<usize> = None;
        let mut message_item_id: Option<String> = None;
        let mut message_output_index: Option<usize> = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Chunk(piece) => {
                    for seg in parser.push(&piece) {
                        if !handle_stream_segment(
                            &out_tx,
                            &mut next_seq,
                            seg,
                            &mut reasoning,
                            &mut content,
                            &mut next_output_index,
                            &mut reasoning_item_id,
                            &mut reasoning_output_index,
                            &mut message_item_id,
                            &mut message_output_index,
                        ) {
                            return;
                        }
                    }
                }
                StreamEvent::Finished(summary) => {
                    for seg in parser.finish() {
                        if !handle_stream_segment(
                            &out_tx,
                            &mut next_seq,
                            seg,
                            &mut reasoning,
                            &mut content,
                            &mut next_output_index,
                            &mut reasoning_item_id,
                            &mut reasoning_output_index,
                            &mut message_item_id,
                            &mut message_output_index,
                        ) {
                            return;
                        }
                    }

                    // Close reasoning item if opened.
                    if let (Some(rs_id), Some(rs_idx)) =
                        (reasoning_item_id.take(), reasoning_output_index.take())
                    {
                        let item = ResponseOutputItem::Reasoning {
                            id: rs_id.clone(),
                            status: "completed",
                            summary: vec![ReasoningSummaryPart {
                                part_type: "summary_text",
                                text: reasoning.clone(),
                            }],
                            content: vec![ReasoningTextPart {
                                part_type: "reasoning_text",
                                text: reasoning.clone(),
                            }],
                        };
                        if !emit_named_event(
                            &out_tx,
                            "response.reasoning_text.done",
                            &json!({
                                "type": "response.reasoning_text.done",
                                "sequence_number": next_seq(),
                                "item_id": rs_id,
                                "output_index": rs_idx,
                                "content_index": 0,
                                "text": reasoning,
                            }),
                        ) || !emit_named_event(
                            &out_tx,
                            "response.output_item.done",
                            &json!({
                                "type": "response.output_item.done",
                                "sequence_number": next_seq(),
                                "output_index": rs_idx,
                                "item": item,
                            }),
                        ) {
                            return;
                        }
                    }

                    // Ensure message item exists even if output_text was empty.
                    if message_item_id.is_none()
                        && !ensure_message_opened(
                            &out_tx,
                            &mut next_seq,
                            &mut next_output_index,
                            &mut message_item_id,
                            &mut message_output_index,
                        )
                    {
                        return;
                    }

                    if let (Some(msg_id), Some(msg_idx)) =
                        (message_item_id.take(), message_output_index.take())
                    {
                        let part = OutputContentPart {
                            part_type: "output_text",
                            text: content.clone(),
                            annotations: Vec::new(),
                        };
                        let item = ResponseOutputItem::Message {
                            id: msg_id.clone(),
                            status: "completed",
                            role: "assistant",
                            content: vec![part.clone()],
                        };
                        if !emit_named_event(
                            &out_tx,
                            "response.output_text.done",
                            &json!({
                                "type": "response.output_text.done",
                                "sequence_number": next_seq(),
                                "item_id": msg_id,
                                "output_index": msg_idx,
                                "content_index": 0,
                                "text": content,
                            }),
                        ) || !emit_named_event(
                            &out_tx,
                            "response.content_part.done",
                            &json!({
                                "type": "response.content_part.done",
                                "sequence_number": next_seq(),
                                "item_id": msg_id,
                                "output_index": msg_idx,
                                "content_index": 0,
                                "part": part,
                            }),
                        ) || !emit_named_event(
                            &out_tx,
                            "response.output_item.done",
                            &json!({
                                "type": "response.output_item.done",
                                "sequence_number": next_seq(),
                                "output_index": msg_idx,
                                "item": item,
                            }),
                        ) {
                            return;
                        }
                    }

                    let final_resp = finalize_response_object(
                        &ctx,
                        &reasoning,
                        &content,
                        summary.prompt_tokens,
                        summary.generated_tokens,
                        summary.finish_reason,
                    );

                    if ctx.store {
                        let mut full_history = ctx.history;
                        full_history.push(NormalizedMessage {
                            role: Role::Assistant,
                            content,
                        });
                        state.responses.insert(final_resp.clone(), full_history);
                    }

                    let done_event = if final_resp.status == "incomplete" {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    let _ = emit_named_event(
                        &out_tx,
                        done_event,
                        &json!({
                            "type": done_event,
                            "sequence_number": next_seq(),
                            "response": final_resp,
                        }),
                    );
                    return;
                }
                StreamEvent::Error(err) => {
                    let (_, body) = err.status_and_body();
                    let _ = emit_named_event(
                        &out_tx,
                        "error",
                        &json!({
                            "type": "error",
                            "sequence_number": next_seq(),
                            "code": body.error.code,
                            "message": body.error.message,
                            "param": body.error.param,
                        }),
                    );
                    return;
                }
            }
        }
    });

    tokio_stream::wrappers::UnboundedReceiverStream::new(out_rx)
}

#[allow(clippy::too_many_arguments)]
fn handle_stream_segment(
    out_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    next_seq: &mut impl FnMut() -> u64,
    seg: ParsedSegment,
    reasoning: &mut String,
    content: &mut String,
    next_output_index: &mut usize,
    reasoning_item_id: &mut Option<String>,
    reasoning_output_index: &mut Option<usize>,
    message_item_id: &mut Option<String>,
    message_output_index: &mut Option<usize>,
) -> bool {
    match seg {
        ParsedSegment::Reasoning(delta) => {
            if delta.is_empty() {
                return true;
            }
            if reasoning_item_id.is_none() {
                let id = next_id("rs_");
                let idx = *next_output_index;
                *next_output_index += 1;
                *reasoning_item_id = Some(id.clone());
                *reasoning_output_index = Some(idx);
                let item = ResponseOutputItem::Reasoning {
                    id,
                    status: "in_progress",
                    summary: Vec::new(),
                    content: Vec::new(),
                };
                if !emit_named_event(
                    out_tx,
                    "response.output_item.added",
                    &json!({
                        "type": "response.output_item.added",
                        "sequence_number": next_seq(),
                        "output_index": idx,
                        "item": item,
                    }),
                ) {
                    return false;
                }
            }
            reasoning.push_str(&delta);
            let rs_id = reasoning_item_id.as_deref().unwrap_or_default();
            let rs_idx = reasoning_output_index.unwrap_or(0);
            emit_named_event(
                out_tx,
                "response.reasoning_text.delta",
                &json!({
                    "type": "response.reasoning_text.delta",
                    "sequence_number": next_seq(),
                    "item_id": rs_id,
                    "output_index": rs_idx,
                    "content_index": 0,
                    "delta": delta,
                }),
            )
        }
        ParsedSegment::Content(delta) => {
            if delta.is_empty() {
                return true;
            }
            if message_item_id.is_none()
                && !ensure_message_opened(
                    out_tx,
                    next_seq,
                    next_output_index,
                    message_item_id,
                    message_output_index,
                )
            {
                return false;
            }
            content.push_str(&delta);
            let msg_id = message_item_id.as_deref().unwrap_or_default();
            let msg_idx = message_output_index.unwrap_or(0);
            emit_named_event(
                out_tx,
                "response.output_text.delta",
                &json!({
                    "type": "response.output_text.delta",
                    "sequence_number": next_seq(),
                    "item_id": msg_id,
                    "output_index": msg_idx,
                    "content_index": 0,
                    "delta": delta,
                }),
            )
        }
    }
}

fn ensure_message_opened(
    out_tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    next_seq: &mut impl FnMut() -> u64,
    next_output_index: &mut usize,
    message_item_id: &mut Option<String>,
    message_output_index: &mut Option<usize>,
) -> bool {
    let id = next_id("msg_");
    let idx = *next_output_index;
    *next_output_index += 1;
    *message_item_id = Some(id.clone());
    *message_output_index = Some(idx);

    let item = ResponseOutputItem::Message {
        id: id.clone(),
        status: "in_progress",
        role: "assistant",
        content: Vec::new(),
    };
    let part = OutputContentPart {
        part_type: "output_text",
        text: String::new(),
        annotations: Vec::new(),
    };

    emit_named_event(
        out_tx,
        "response.output_item.added",
        &json!({
            "type": "response.output_item.added",
            "sequence_number": next_seq(),
            "output_index": idx,
            "item": item,
        }),
    ) && emit_named_event(
        out_tx,
        "response.content_part.added",
        &json!({
            "type": "response.content_part.added",
            "sequence_number": next_seq(),
            "item_id": id,
            "output_index": idx,
            "content_index": 0,
            "part": part,
        }),
    )
}

fn emit_named_event(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    event_name: &str,
    payload: &Value,
) -> bool {
    match Event::default().event(event_name).json_data(payload) {
        Ok(ev) => tx.send(Ok(ev)).is_ok(),
        Err(_) => false,
    }
}

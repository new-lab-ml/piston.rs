use piston_db::ModelParams;
use piston_engine::{SamplerConfig, Tokenizer};

use crate::error::ServerError;
use crate::types::{ChatMessage, InputItem, ReasoningEffort, ResponseInput, StopCondition};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn parse(raw: &str) -> Result<Self, ServerError> {
        match raw {
            "system" | "developer" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => Err(ServerError::invalid_param(
                "messages",
                "invalid_role",
                format!(
                    "Unsupported message role `{other}`; expected system, developer, user, assistant, or tool"
                ),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    Phi { no_newline: bool },
    ChatMl,
    Llama3,
    Gemma,
    Plain,
}

impl ChatTemplateKind {
    /// Detects the chat template format from the loaded model's tokenizer.
    pub fn detect(tokenizer: &Tokenizer) -> Self {
        if tokenizer.encode("<|user|>", false).len() == 1 {
            let no_newline = tokenizer
                .chat_template
                .as_deref()
                .is_some_and(|tpl| tpl.contains("'|>' + message['content']"));
            return Self::Phi { no_newline };
        }
        if tokenizer.encode("<|im_start|>", false).len() == 1 {
            return Self::ChatMl;
        }
        if tokenizer.encode("<|start_header_id|>", false).len() == 1 {
            return Self::Llama3;
        }
        if tokenizer.encode("<start_of_turn>", false).len() == 1 {
            return Self::Gemma;
        }
        Self::Plain
    }
}

/// Formats a full multi-turn conversation into a prompt string ending with the assistant turn prefix.
pub fn format_messages(template: ChatTemplateKind, messages: &[NormalizedMessage]) -> String {
    let mut out = String::new();
    match template {
        ChatTemplateKind::Phi { no_newline } => {
            for msg in messages {
                let tag = match msg.role {
                    Role::System => "<|system|>",
                    Role::User | Role::Tool => "<|user|>",
                    Role::Assistant => "<|assistant|>",
                };
                if no_newline {
                    out.push_str(tag);
                    out.push_str(&msg.content);
                    out.push_str("<|end|>");
                } else {
                    out.push_str(tag);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|end|>\n");
                }
            }
            if no_newline {
                out.push_str("<|assistant|>");
            } else {
                out.push_str("<|assistant|>\n");
            }
        }
        ChatTemplateKind::ChatMl => {
            for msg in messages {
                let role = match msg.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
        ChatTemplateKind::Llama3 => {
            for msg in messages {
                let role = match msg.role {
                    Role::System => "system",
                    Role::User | Role::Tool => "user",
                    Role::Assistant => "assistant",
                };
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplateKind::Gemma => {
            let mut pending_sys: Option<&str> = None;
            for msg in messages {
                match msg.role {
                    Role::System => {
                        pending_sys = Some(msg.content.as_str());
                    }
                    Role::User | Role::Tool => {
                        out.push_str("<start_of_turn>user\n");
                        if let Some(sys) = pending_sys.take() {
                            out.push_str(sys);
                            out.push_str("\n\n");
                        }
                        out.push_str(&msg.content);
                        out.push_str("<end_of_turn>\n");
                    }
                    Role::Assistant => {
                        out.push_str("<start_of_turn>model\n");
                        out.push_str(&msg.content);
                        out.push_str("<end_of_turn>\n");
                    }
                }
            }
            if let Some(sys) = pending_sys {
                out.push_str("<start_of_turn>user\n");
                out.push_str(sys);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
        }
        ChatTemplateKind::Plain => {
            for msg in messages {
                match msg.role {
                    Role::System => {
                        out.push_str("System: ");
                        out.push_str(&msg.content);
                        out.push_str("\n\n");
                    }
                    Role::User | Role::Tool => {
                        out.push_str("User: ");
                        out.push_str(&msg.content);
                        out.push('\n');
                    }
                    Role::Assistant => {
                        out.push_str("Assistant: ");
                        out.push_str(&msg.content);
                        out.push('\n');
                    }
                }
            }
            out.push_str("Assistant: ");
        }
    }
    out
}

pub fn normalize_chat_messages(
    messages: &[ChatMessage],
    default_system_prompt: Option<&str>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<Vec<NormalizedMessage>, ServerError> {
    if messages.is_empty() {
        return Err(ServerError::invalid_param(
            "messages",
            "empty_messages",
            "`messages` must contain at least one message",
        ));
    }

    let mut normalized = Vec::with_capacity(messages.len() + 1);
    let has_system = messages
        .iter()
        .any(|m| matches!(m.role.as_str(), "system" | "developer"));

    if !has_system
        && let Some(sys) = default_system_prompt
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        normalized.push(NormalizedMessage {
            role: Role::System,
            content: sys.to_string(),
        });
    }

    for msg in messages {
        let role = Role::parse(&msg.role)?;
        let content = msg
            .content
            .as_ref()
            .map(|c| c.extract_text())
            .unwrap_or_default();
        normalized.push(NormalizedMessage { role, content });
    }

    apply_reasoning_hint(&mut normalized, reasoning_effort);
    Ok(normalized)
}

pub fn normalize_response_input(
    input: &ResponseInput,
    instructions: Option<&str>,
    default_system_prompt: Option<&str>,
    prior_messages: Option<&[NormalizedMessage]>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<Vec<NormalizedMessage>, ServerError> {
    let mut normalized = Vec::new();

    if let Some(prior) = prior_messages {
        normalized.extend(prior.iter().cloned());
    } else {
        let sys = instructions
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                default_system_prompt
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
        if let Some(s) = sys {
            normalized.push(NormalizedMessage {
                role: Role::System,
                content: s.to_string(),
            });
        }
    }

    match input {
        ResponseInput::Text(text) => {
            if text.is_empty() {
                return Err(ServerError::invalid_param(
                    "input",
                    "empty_input",
                    "`input` must not be empty",
                ));
            }
            normalized.push(NormalizedMessage {
                role: Role::User,
                content: text.clone(),
            });
        }
        ResponseInput::Items(items) => {
            if items.is_empty() {
                return Err(ServerError::invalid_param(
                    "input",
                    "empty_input",
                    "`input` array must contain at least one item",
                ));
            }
            for item in items {
                normalized.push(normalize_input_item(item)?);
            }
        }
    }

    apply_reasoning_hint(&mut normalized, reasoning_effort);
    Ok(normalized)
}

fn normalize_input_item(item: &InputItem) -> Result<NormalizedMessage, ServerError> {
    if let Some(t) = item.item_type.as_deref()
        && t != "message"
    {
        return Err(ServerError::invalid_param(
            "input",
            "unsupported_input_type",
            format!("Unsupported input item type `{t}`; expected `message`"),
        ));
    }
    let role_str = item.role.as_deref().unwrap_or("user");
    let role = Role::parse(role_str)?;
    let content = item
        .content
        .as_ref()
        .map(|c| c.extract_text())
        .unwrap_or_default();
    Ok(NormalizedMessage { role, content })
}

fn apply_reasoning_hint(messages: &mut Vec<NormalizedMessage>, effort: Option<ReasoningEffort>) {
    let Some(effort) = effort else {
        return;
    };
    let hint = match effort {
        ReasoningEffort::None => None,
        ReasoningEffort::Minimal => {
            Some("Keep your internal reasoning in <think>...</think> very brief.")
        }
        ReasoningEffort::Low => {
            Some("Use brief internal reasoning in <think>...</think> before answering.")
        }
        ReasoningEffort::Medium => {
            Some("Think step by step inside <think>...</think> before giving your final answer.")
        }
        ReasoningEffort::High => Some(
            "Think thoroughly and verify your reasoning step by step inside <think>...</think> before answering.",
        ),
    };
    if let Some(hint_text) = hint {
        if let Some(first_sys) = messages.iter_mut().find(|m| m.role == Role::System) {
            if !first_sys.content.contains("<think>") {
                first_sys.content.push_str("\n\n");
                first_sys.content.push_str(hint_text);
            }
        } else {
            messages.insert(
                0,
                NormalizedMessage {
                    role: Role::System,
                    content: hint_text.to_string(),
                },
            );
        }
    }
}

pub struct ValidatedGenerationParams {
    pub sampler: SamplerConfig,
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn validate_generation_params(
    model_defaults: &ModelParams,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    stop: Option<StopCondition>,
) -> Result<ValidatedGenerationParams, ServerError> {
    let defaults = SamplerConfig::default();

    let temperature = temperature
        .or(model_defaults.temperature)
        .unwrap_or(defaults.temperature);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(ServerError::invalid_param(
            "temperature",
            "invalid_value",
            "`temperature` must be between 0.0 and 2.0",
        ));
    }

    let top_p = top_p.or(model_defaults.top_p).unwrap_or(defaults.top_p);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(ServerError::invalid_param(
            "top_p",
            "invalid_value",
            "`top_p` must be in (0.0, 1.0]",
        ));
    }

    let min_p = min_p.or(model_defaults.min_p).unwrap_or(defaults.min_p);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(ServerError::invalid_param(
            "min_p",
            "invalid_value",
            "`min_p` must be between 0.0 and 1.0",
        ));
    }

    let repeat_penalty = repetition_penalty
        .or(model_defaults.repeat_penalty)
        .unwrap_or(defaults.repeat_penalty);
    if !repeat_penalty.is_finite() || repeat_penalty <= 0.0 {
        return Err(ServerError::invalid_param(
            "repetition_penalty",
            "invalid_value",
            "`repetition_penalty` must be greater than 0.0",
        ));
    }

    let top_k = top_k.or(model_defaults.top_k).unwrap_or(defaults.top_k);
    let max_tokens = max_tokens
        .or(model_defaults.max_tokens)
        .unwrap_or(usize::MAX);
    if max_tokens == 0 {
        return Err(ServerError::invalid_param(
            "max_tokens",
            "invalid_value",
            "`max_tokens` must be at least 1",
        ));
    }

    let stop_sequences = stop.map(StopCondition::into_vec).unwrap_or_default();
    if stop_sequences.len() > 4 {
        return Err(ServerError::invalid_param(
            "stop",
            "too_many_stop_sequences",
            "`stop` supports at most 4 sequences",
        ));
    }

    Ok(ValidatedGenerationParams {
        sampler: SamplerConfig {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            seed: seed.unwrap_or(defaults.seed),
        },
        max_tokens,
        stop_sequences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_phi_and_chatml_multi_turn() {
        let msgs = vec![
            NormalizedMessage {
                role: Role::System,
                content: "Be concise.".into(),
            },
            NormalizedMessage {
                role: Role::User,
                content: "Hi".into(),
            },
            NormalizedMessage {
                role: Role::Assistant,
                content: "Hello!".into(),
            },
            NormalizedMessage {
                role: Role::User,
                content: "2+2?".into(),
            },
        ];

        let phi = format_messages(ChatTemplateKind::Phi { no_newline: false }, &msgs);
        assert!(phi.starts_with("<|system|>\nBe concise.<|end|>\n"));
        assert!(phi.ends_with("<|user|>\n2+2?<|end|>\n<|assistant|>\n"));

        let chatml = format_messages(ChatTemplateKind::ChatMl, &msgs);
        assert!(chatml.starts_with("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(chatml.ends_with("<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"));
    }

    #[test]
    fn rejects_invalid_temperature_and_top_p() {
        let err = validate_generation_params(
            &ModelParams::default(),
            Some(2.5),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .err()
        .unwrap();
        let (status, body) = err.status_and_body();
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(body.error.param.as_deref(), Some("temperature"));
    }
}

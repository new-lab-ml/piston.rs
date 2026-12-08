use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{SystemTime, UNIX_EPOCH};

use piston_db::ModelParams;
use piston_engine::{Engine, SamplerConfig};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

use crate::error::ServerError;
use crate::prompt::{ChatTemplateKind, NormalizedMessage, format_messages};
use crate::reasoning::StopSequenceMatcher;
use crate::types::ResponseObject;

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub id: String,
    pub gguf_path: PathBuf,
    pub system_prompt: Option<String>,
    pub params: ModelParams,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub messages: Vec<NormalizedMessage>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_sequences: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct InferenceSummary {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: &'static str,
}

#[derive(Debug)]
pub enum StreamEvent {
    Chunk(String),
    Finished(InferenceSummary),
    Error(ServerError),
}

/// Abstraction over model execution so HTTP handlers and SSE streaming can be
/// tested end-to-end without loading multi-gigabyte GGUF weights.
pub trait InferenceBackend: Send + Sync + 'static {
    fn stream_generate(
        &self,
        entry: ModelEntry,
        request: InferenceRequest,
        tx: mpsc::UnboundedSender<StreamEvent>,
    );
}

struct ActiveEngine {
    model_id: String,
    engine: Engine,
}

/// Real inference backend backed by `piston_engine::Engine` with a single
/// active-model slot to keep memory usage bounded on consumer hardware.
pub struct PistonInferenceBackend {
    active: Arc<AsyncMutex<Option<ActiveEngine>>>,
    threads_override: Option<usize>,
}

impl PistonInferenceBackend {
    pub fn new(threads_override: Option<usize>) -> Self {
        Self {
            active: Arc::new(AsyncMutex::new(None)),
            threads_override,
        }
    }
}

impl InferenceBackend for PistonInferenceBackend {
    fn stream_generate(
        &self,
        entry: ModelEntry,
        request: InferenceRequest,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) {
        let active = Arc::clone(&self.active);
        let threads_override = self.threads_override;

        tokio::task::spawn_blocking(move || {
            let mut guard = active.blocking_lock();

            let needs_load = guard
                .as_ref()
                .is_none_or(|loaded| loaded.model_id != entry.id);

            if needs_load {
                // Drop previous model first so its RAM budget is freed before loading the next.
                *guard = None;
                let threads = threads_override.or(entry.params.threads);
                match Engine::load(&entry.gguf_path, threads) {
                    Ok(engine) => {
                        *guard = Some(ActiveEngine {
                            model_id: entry.id.clone(),
                            engine,
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(StreamEvent::Error(ServerError::Engine(err)));
                        return;
                    }
                }
            }

            let Some(loaded) = guard.as_mut() else {
                let _ = tx.send(StreamEvent::Error(ServerError::Internal {
                    message: "Active engine slot unexpectedly empty".to_string(),
                }));
                return;
            };

            loaded.engine.reset_context();
            let template = ChatTemplateKind::detect(&loaded.engine.tokenizer);
            let prompt = format_messages(template, &request.messages);

            let mut stop_matcher = StopSequenceMatcher::new(request.stop_sequences);
            let mut hit_stop = false;

            let effective_max = request.max_tokens.min(
                loaded
                    .engine
                    .max_context_tokens()
                    .saturating_sub(loaded.engine.context_used())
                    .max(1),
            );
            let result = loaded
                .engine
                .generate(&prompt, effective_max, request.sampler, |piece| {
                    if hit_stop {
                        return;
                    }
                    let (emit, stopped) = stop_matcher.push(piece);
                    if !emit.is_empty() {
                        let _ = tx.send(StreamEvent::Chunk(emit));
                    }
                    if stopped {
                        hit_stop = true;
                    }
                });

            match result {
                Ok(stats) => {
                    if !hit_stop {
                        let tail = stop_matcher.finish();
                        if !tail.is_empty() {
                            let _ = tx.send(StreamEvent::Chunk(tail));
                        }
                    }
                    let finish_reason = if hit_stop || stats.generated_tokens < effective_max {
                        "stop"
                    } else {
                        "length"
                    };
                    let _ = tx.send(StreamEvent::Finished(InferenceSummary {
                        prompt_tokens: stats.prompt_tokens,
                        generated_tokens: stats.generated_tokens,
                        finish_reason,
                    }));
                }
                Err(err) => {
                    let _ = tx.send(StreamEvent::Error(ServerError::Engine(err)));
                }
            }
        });
    }
}

#[derive(Clone)]
pub struct StoredResponse {
    pub response: ResponseObject,
    pub history: Vec<NormalizedMessage>,
}

const MAX_STORED_RESPONSES: usize = 256;

#[derive(Default)]
struct ResponseStoreInner {
    order: VecDeque<String>,
    entries: HashMap<String, StoredResponse>,
}

/// Bounded in-memory store for `/v1/responses/{id}` and `previous_response_id`.
#[derive(Default)]
pub struct ResponseStore {
    inner: StdMutex<ResponseStoreInner>,
}

impl ResponseStore {
    pub fn insert(&self, response: ResponseObject, history: Vec<NormalizedMessage>) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let id = response.id.clone();
        if !guard.entries.contains_key(&id) {
            if guard.order.len() >= MAX_STORED_RESPONSES
                && let Some(oldest) = guard.order.pop_front()
            {
                guard.entries.remove(&oldest);
            }
            guard.order.push_back(id.clone());
        }
        guard
            .entries
            .insert(id, StoredResponse { response, history });
    }

    pub fn get(&self, id: &str) -> Option<StoredResponse> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.get(id).cloned()
    }

    pub fn delete(&self, id: &str) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.entries.remove(id).is_some() {
            guard.order.retain(|x| x != id);
            true
        } else {
            false
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub models: Arc<HashMap<String, ModelEntry>>,
    pub model_order: Arc<Vec<String>>,
    pub backend: Arc<dyn InferenceBackend>,
    pub responses: Arc<ResponseStore>,
}

impl AppState {
    pub fn new(entries: Vec<ModelEntry>, backend: Arc<dyn InferenceBackend>) -> Self {
        let mut models = HashMap::with_capacity(entries.len());
        let mut model_order = Vec::with_capacity(entries.len());
        for entry in entries {
            if !models.contains_key(&entry.id) {
                model_order.push(entry.id.clone());
                models.insert(entry.id.clone(), entry);
            }
        }
        Self {
            models: Arc::new(models),
            model_order: Arc::new(model_order),
            backend,
            responses: Arc::new(ResponseStore::default()),
        }
    }

    pub fn get_model(&self, id: &str) -> Result<ModelEntry, ServerError> {
        self.models
            .get(id)
            .cloned()
            .ok_or_else(|| ServerError::ModelNotFound {
                model: id.to_string(),
            })
    }
}

pub fn unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn next_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{prefix}{ts:x}{seq:04x}")
}

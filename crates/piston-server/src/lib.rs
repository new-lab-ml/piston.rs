//! OpenAI-compatible localhost HTTP API server for `piston.rs`.
//!
//! Supports:
//! - `GET /health`
//! - `GET /v1/models` and `GET /v1/models/{model}`
//! - `POST /v1/chat/completions` (streaming & non-streaming, reasoning extraction)
//! - `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` (streaming & non-streaming, reasoning items, `previous_response_id`)

pub mod error;
pub mod handlers;
pub mod prompt;
pub mod reasoning;
pub mod routes;
pub mod state;
pub mod types;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;

use tokio::net::TcpListener;

pub use error::{OpenAiErrorBody, OpenAiErrorResponse, ServerError};
pub use routes::build_router;
pub use state::{AppState, InferenceBackend, ModelEntry, PistonInferenceBackend};

/// Configuration for [`serve`]. Always binds strictly to `127.0.0.1` (localhost) with no auth.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub threads: Option<usize>,
    pub models: Vec<ModelEntry>,
}

/// Binds to `127.0.0.1:<port>` and serves the OpenAI-compatible API until Ctrl-C / SIGTERM.
pub async fn serve(config: ServerConfig) -> Result<(), ServerError> {
    if config.models.is_empty() {
        return Err(ServerError::invalid_request(
            "No models configured for server",
        ));
    }

    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, config.port));
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| ServerError::Internal {
            message: format!("Failed to bind {addr}: {e}"),
        })?;

    let backend = Arc::new(PistonInferenceBackend::new(config.threads));
    let state = AppState::new(config.models, backend);
    let app = build_router(state);

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| ServerError::Internal {
            message: format!("Server error: {e}"),
        })
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

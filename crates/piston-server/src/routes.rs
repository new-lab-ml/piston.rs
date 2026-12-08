use axum::Router;
use axum::http::{Method, Uri};
use axum::routing::{get, post};
use tower_http::cors::{Any, CorsLayer};

use crate::error::ServerError;
use crate::handlers::{chat, models, responses};
use crate::state::AppState;

/// Builds the Axum router with all OpenAI-compatible endpoints, CORS, and OpenAI JSON 404/405 handling.
pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers(Any);

    Router::new()
        .route("/health", get(models::health))
        .route("/v1/models", get(models::list_models))
        .route("/v1/models/{model_id}", get(models::get_model))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/responses", post(responses::create_response))
        .route(
            "/v1/responses/{response_id}",
            get(responses::get_response).delete(responses::delete_response),
        )
        .fallback(fallback_handler)
        .method_not_allowed_fallback(method_not_allowed_handler)
        .layer(cors)
        .with_state(state)
}

async fn fallback_handler(method: Method, uri: Uri) -> ServerError {
    ServerError::NotFound {
        message: format!("Invalid URL ({method} {uri})"),
        code: Some("unknown_endpoint".to_string()),
    }
}

async fn method_not_allowed_handler(method: Method, uri: Uri) -> ServerError {
    ServerError::MethodNotAllowed {
        message: format!("Method {method} not allowed for {uri}"),
    }
}

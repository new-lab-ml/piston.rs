use std::error::Error as StdError;

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use piston_engine::EngineError;
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

/// OpenAI-compatible error envelope: `{"error": {...}}`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiErrorBody,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

/// Unified error type for all `piston-server` HTTP endpoints.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error("{message}")]
    InvalidRequest {
        message: String,
        param: Option<String>,
        code: Option<String>,
    },

    #[error("The model `{model}` does not exist")]
    ModelNotFound { model: String },

    #[error("{message}")]
    NotFound {
        message: String,
        code: Option<String>,
    },

    #[error("{message}")]
    MethodNotAllowed { message: String },

    #[error("{message}")]
    UnsupportedMediaType { message: String },

    #[error("Engine error: {0}")]
    Engine(#[from] EngineError),

    #[error("Internal server error: {message}")]
    Internal { message: String },

    #[error("Service unavailable: {message}")]
    ServiceUnavailable { message: String },
}

impl ServerError {
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest {
            message: message.into(),
            param: None,
            code: Some("invalid_request".to_string()),
        }
    }

    pub fn invalid_param(
        param: impl Into<String>,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self::InvalidRequest {
            message: message.into(),
            param: Some(param.into()),
            code: Some(code.into()),
        }
    }

    pub fn status_and_body(&self) -> (StatusCode, OpenAiErrorResponse) {
        let (status, error_type, message, param, code) = match self {
            Self::InvalidRequest {
                message,
                param,
                code,
            } => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                message.clone(),
                param.clone(),
                code.clone(),
            ),
            Self::ModelNotFound { model } => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                format!("The model `{model}` does not exist"),
                Some("model".to_string()),
                Some("model_not_found".to_string()),
            ),
            Self::NotFound { message, code } => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                message.clone(),
                None,
                code.clone(),
            ),
            Self::MethodNotAllowed { message } => (
                StatusCode::METHOD_NOT_ALLOWED,
                "invalid_request_error",
                message.clone(),
                None,
                Some("method_not_allowed".to_string()),
            ),
            Self::UnsupportedMediaType { message } => (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                message.clone(),
                None,
                Some("unsupported_media_type".to_string()),
            ),
            Self::Engine(EngineError::InvalidConfig(msg)) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg.clone(),
                None,
                Some("invalid_request".to_string()),
            ),
            Self::Engine(err) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                err.to_string(),
                None,
                Some("engine_error".to_string()),
            ),
            Self::Internal { message } => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                message.clone(),
                None,
                Some("internal_error".to_string()),
            ),
            Self::ServiceUnavailable { message } => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                message.clone(),
                None,
                Some("service_unavailable".to_string()),
            ),
        };

        (
            status,
            OpenAiErrorResponse {
                error: OpenAiErrorBody {
                    message,
                    error_type: error_type.to_string(),
                    param,
                    code,
                },
            },
        )
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let (status, body) = self.status_and_body();
        (status, Json(body)).into_response()
    }
}

/// Custom JSON extractor that converts Axum `JsonRejection` into OpenAI-formatted `ServerError`.
pub struct ApiJson<T>(pub T);

impl<S, T> FromRequest<S> for ApiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ServerError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => Err(map_json_rejection(rejection)),
        }
    }
}

fn map_json_rejection(rejection: JsonRejection) -> ServerError {
    match rejection {
        JsonRejection::MissingJsonContentType(_) => ServerError::UnsupportedMediaType {
            message: "Expected request with `Content-Type: application/json`".to_string(),
        },
        JsonRejection::JsonSyntaxError(err) => {
            let detail = extract_serde_detail(&err).unwrap_or_else(|| err.body_text());
            ServerError::InvalidRequest {
                message: format!("Malformed JSON in request body: {detail}"),
                param: None,
                code: Some("invalid_json".to_string()),
            }
        }
        JsonRejection::JsonDataError(err) => {
            let detail = extract_serde_detail(&err).unwrap_or_else(|| err.body_text());
            ServerError::InvalidRequest {
                message: format!("Invalid request body: {detail}"),
                param: None,
                code: Some("invalid_request_body".to_string()),
            }
        }
        JsonRejection::BytesRejection(err) => ServerError::InvalidRequest {
            message: format!("Failed to read request body: {}", err.body_text()),
            param: None,
            code: Some("invalid_body".to_string()),
        },
        other => ServerError::InvalidRequest {
            message: other.body_text(),
            param: None,
            code: Some("invalid_request".to_string()),
        },
    }
}

fn extract_serde_detail(err: &(dyn StdError + 'static)) -> Option<String> {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(err);
    let mut deepest = None;
    while let Some(e) = cur {
        deepest = Some(e.to_string());
        cur = e.source();
    }
    deepest
}

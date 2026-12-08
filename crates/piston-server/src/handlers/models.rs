use axum::Json;
use axum::extract::{Path, State};
use serde::Serialize;

use crate::error::ServerError;
use crate::state::AppState;
use crate::types::{ModelListResponse, ModelObject};

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub models: Vec<String>,
}

pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        models: state.model_order.iter().cloned().collect(),
    })
}

pub async fn list_models(State(state): State<AppState>) -> Json<ModelListResponse> {
    let data = state
        .model_order
        .iter()
        .filter_map(|id| state.models.get(id))
        .map(|entry| ModelObject {
            id: entry.id.clone(),
            object: "model",
            created: entry.created_at,
            owned_by: "piston",
            root: entry.id.clone(),
            parent: None,
        })
        .collect();

    Json(ModelListResponse {
        object: "list",
        data,
    })
}

pub async fn get_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelObject>, ServerError> {
    let entry = state.get_model(&model_id)?;
    Ok(Json(ModelObject {
        id: entry.id.clone(),
        object: "model",
        created: entry.created_at,
        owned_by: "piston",
        root: entry.id,
        parent: None,
    }))
}

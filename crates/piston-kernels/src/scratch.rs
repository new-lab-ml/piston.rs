/// Pre-allocated activation scratchpad reused across layers and tokens
/// to guarantee zero heap allocations on the token generation hot path.
#[derive(Debug, Clone)]
pub struct ScratchBuffer {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub att: Vec<f32>,
    pub hb: Vec<f32>,
    pub hb2: Vec<f32>,
    pub logits: Vec<f32>,
    pub moe_logits: Vec<f32>,
    pub expert_accum: Vec<f32>,
}

impl ScratchBuffer {
    /// Allocates all intermediate buffers for the given model dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        embd_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        head_count: usize,
        max_ctx: usize,
        vocab_size: usize,
        expert_count: usize,
    ) -> Self {
        Self {
            x: vec![0.0; embd_dim],
            xb: vec![0.0; embd_dim.max(q_dim)],
            xb2: vec![0.0; embd_dim],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; head_count * max_ctx],
            hb: vec![0.0; ffn_dim],
            hb2: vec![0.0; ffn_dim],
            logits: vec![0.0; vocab_size],
            moe_logits: vec![0.0; expert_count],
            expert_accum: vec![0.0; if expert_count > 0 { embd_dim } else { 0 }],
        }
    }
}

use std::collections::HashMap;

use piston_gguf::{GgufFile, MetadataValue};

use crate::error::EngineError;

/// Universal GGUF tokenizer supporting GPT-2 byte-level BPE (Phi/Qwen/Llama-3)
/// and SentencePiece BPE (Llama-2/Mistral).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    scores: Vec<f32>,
    is_gpt2: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub stop_token_ids: Vec<u32>,
    pub add_bos_token: bool,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    /// Builds a tokenizer directly from `tokenizer.ggml.*` GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(MetadataValue::as_str)
            .unwrap_or("gpt2");
        let is_gpt2 = model_kind == "gpt2";

        let tokens_arr = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(MetadataValue::Array(items)) => items,
            _ => return Err(EngineError::MissingMetadata("tokenizer.ggml.tokens".into())),
        };

        let mut vocab = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        for (idx, item) in tokens_arr.iter().enumerate() {
            let tok = item.as_str().unwrap_or("").to_string();
            token_to_id.insert(tok.clone(), idx as u32);
            vocab.push(tok);
        }

        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(MetadataValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    MetadataValue::Float32(f) => *f,
                    MetadataValue::Float64(f) => *f as f32,
                    _ => 0.0,
                })
                .collect(),
            _ => vec![0.0; vocab.len()],
        };

        let mut merges = HashMap::new();
        if let Some(MetadataValue::Array(merge_items)) = gguf.metadata.get("tokenizer.ggml.merges")
        {
            for (rank, item) in merge_items.iter().enumerate() {
                if let Some(line) = item.as_str()
                    && let Some((a, b)) = line.split_once(' ')
                {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let mut special_tokens = Vec::new();
        if let Some(MetadataValue::Array(types)) = gguf.metadata.get("tokenizer.ggml.token_type") {
            for (idx, t) in types.iter().enumerate() {
                // 3 = control, 4 = user_defined
                if matches!(t.as_u64(), Some(3 | 4))
                    && let Some(tok) = vocab.get(idx)
                    && !tok.is_empty()
                {
                    special_tokens.push((tok.clone(), idx as u32));
                }
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(MetadataValue::as_u64)
            .map(|v| v as u32);
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(MetadataValue::as_u64)
            .map(|v| v as u32);
        let add_bos_token = matches!(
            gguf.metadata.get("tokenizer.ggml.add_bos_token"),
            Some(MetadataValue::Bool(true))
        );

        let mut stop_token_ids = Vec::new();
        if let Some(eos) = eos_token_id {
            stop_token_ids.push(eos);
        }
        for candidate in [
            "<|end|>",
            "<|im_end|>",
            "<|eot_id|>",
            "</s>",
            "<|endoftext|>",
        ] {
            if let Some(&id) = token_to_id.get(candidate)
                && !stop_token_ids.contains(&id)
            {
                stop_token_ids.push(id);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            scores,
            is_gpt2,
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            add_bos_token,
            special_tokens,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encodes `text` into token IDs, matching special tokens verbatim and running BPE on text spans.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && let Some(bos) = self.bos_token_id {
            out.push(bos);
        }

        let mut rest = text;
        while !rest.is_empty() {
            if let Some((tok, id)) = self
                .special_tokens
                .iter()
                .find(|(s, _)| rest.starts_with(s.as_str()))
            {
                out.push(*id);
                rest = &rest[tok.len()..];
                continue;
            }

            // Find next special token boundary
            let mut next_special = rest.len();
            for (s, _) in &self.special_tokens {
                if let Some(pos) = rest.find(s.as_str()) {
                    next_special = next_special.min(pos);
                }
            }

            let span = &rest[..next_special];
            self.encode_plain_span(span, &mut out);
            rest = &rest[next_special..];
        }

        out
    }

    fn encode_plain_span(&self, span: &str, out: &mut Vec<u32>) {
        if span.is_empty() {
            return;
        }
        let encoded: String = if self.is_gpt2 {
            span.as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize])
                .collect()
        } else {
            span.replace(' ', "\u{2581}")
        };

        let mut pieces: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        if pieces.is_empty() {
            return;
        }

        loop {
            if pieces.len() < 2 {
                break;
            }
            let mut best_idx = None;
            let mut best_rank = usize::MAX;
            let mut best_score = f32::NEG_INFINITY;

            for i in 0..pieces.len() - 1 {
                if !self.merges.is_empty() {
                    if let Some(&rank) =
                        self.merges.get(&(pieces[i].clone(), pieces[i + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                } else {
                    let merged = format!("{}{}", pieces[i], pieces[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&merged) {
                        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        if score > best_score {
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                }
            }

            match best_idx {
                Some(i) => {
                    let merged = format!("{}{}", pieces[i], pieces[i + 1]);
                    pieces[i] = merged;
                    pieces.remove(i + 1);
                }
                None => break,
            }
        }

        for p in pieces {
            if let Some(&id) = self.token_to_id.get(&p) {
                out.push(id);
            } else if !self.is_gpt2 {
                for b in p.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Decodes a sequence of token IDs back into UTF-8 text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes = Vec::new();
        let mut spm_text = String::new();

        for &id in ids {
            if self.is_stop_token(id) {
                continue;
            }
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                continue;
            }
            if self.is_gpt2 {
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        raw_bytes.push(b);
                    } else {
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                }
            } else if piece.starts_with("<0x")
                && piece.ends_with('>')
                && piece.len() == 6
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                raw_bytes.push(b);
            } else {
                if !raw_bytes.is_empty() {
                    spm_text.push_str(&String::from_utf8_lossy(&raw_bytes));
                    raw_bytes.clear();
                }
                spm_text.push_str(&piece.replace('\u{2581}', " "));
            }
        }

        if self.is_gpt2 {
            String::from_utf8_lossy(&raw_bytes).into_owned()
        } else {
            if !raw_bytes.is_empty() {
                spm_text.push_str(&String::from_utf8_lossy(&raw_bytes));
            }
            spm_text
        }
    }
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);

    let mut extra = 0u32;
    for b in 0..=255u8 {
        let is_printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let ch = if is_printable {
            char::from(b)
        } else {
            let c = char::from_u32(256 + extra).unwrap_or('?');
            extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }

    (byte_to_char, char_to_byte)
}

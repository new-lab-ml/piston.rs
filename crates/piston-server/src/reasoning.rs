/// Output segment produced by [`ReasoningStreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedSegment {
    Reasoning(String),
    Content(String),
}

const OPEN_TAGS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserState {
    /// Before any non-whitespace content; watching for an opening reasoning tag.
    Leading,
    /// Inside a reasoning block, watching for the matching `close_tag`.
    InReasoning { close_tag: &'static str },
    /// After reasoning (or no reasoning tag was found); emitting normal content.
    InContent,
}

/// Stateful streaming parser that separates `<think>...</think>` / `<thought>...</thought>`
/// blocks from regular assistant content, even when tags are split across token chunks.
pub struct ReasoningStreamParser {
    state: ParserState,
    buffer: String,
    trim_leading_newlines_after_close: bool,
}

impl ReasoningStreamParser {
    pub fn new() -> Self {
        Self {
            state: ParserState::Leading,
            buffer: String::new(),
            trim_leading_newlines_after_close: false,
        }
    }

    /// Feeds a decoded text chunk and returns any complete segments ready to emit.
    pub fn push(&mut self, chunk: &str) -> Vec<ParsedSegment> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buffer.push_str(chunk);
        self.drain(false)
    }

    /// Flushes any buffered partial tags at end-of-stream.
    pub fn finish(&mut self) -> Vec<ParsedSegment> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<ParsedSegment> {
        let mut out = Vec::new();

        loop {
            match self.state {
                ParserState::Leading => {
                    let trimmed_start = self.buffer.trim_start();
                    if trimmed_start.is_empty() {
                        if eof && !self.buffer.is_empty() {
                            let rest = std::mem::take(&mut self.buffer);
                            push_segment(&mut out, ParsedSegment::Content(rest));
                            self.state = ParserState::InContent;
                        }
                        break;
                    }

                    // Check if trimmed_start matches any full open tag.
                    if let Some(&(open, close)) = OPEN_TAGS
                        .iter()
                        .find(|(open, _)| trimmed_start.starts_with(open))
                    {
                        let leading_ws_len = self.buffer.len() - trimmed_start.len();
                        self.buffer.drain(..leading_ws_len + open.len());
                        // Trim a single immediate newline right after `<think>\n`.
                        if self.buffer.starts_with('\n') {
                            self.buffer.drain(..1);
                        } else if self.buffer.starts_with("\r\n") {
                            self.buffer.drain(..2);
                        }
                        self.state = ParserState::InReasoning { close_tag: close };
                        continue;
                    }

                    // Support models (e.g. Qwen3.5) that start reasoning with
                    // "Thinking Process:" when `<think>` was part of the prompt.
                    if trimmed_start.starts_with("Thinking Process:") {
                        self.state = ParserState::InReasoning {
                            close_tag: "</think>",
                        };
                        continue;
                    }

                    // Check if trimmed_start could still become an open tag.
                    if !eof
                        && (OPEN_TAGS
                            .iter()
                            .any(|(open, _)| open.starts_with(trimmed_start))
                            || "Thinking Process:".starts_with(trimmed_start))
                    {
                        break;
                    }

                    // Not a reasoning tag: transition to InContent and emit buffer.
                    self.state = ParserState::InContent;
                }

                ParserState::InReasoning { close_tag } => {
                    if let Some(idx) = self.buffer.find(close_tag) {
                        if idx > 0 {
                            let reasoning: String = self.buffer.drain(..idx).collect();
                            push_segment(&mut out, ParsedSegment::Reasoning(reasoning));
                        }
                        self.buffer.drain(..close_tag.len());
                        self.trim_leading_newlines_after_close = true;
                        self.state = ParserState::InContent;
                        continue;
                    }

                    if eof {
                        if !self.buffer.is_empty() {
                            let rest = std::mem::take(&mut self.buffer);
                            push_segment(&mut out, ParsedSegment::Reasoning(rest));
                        }
                        break;
                    }

                    // Keep only the longest suffix that is a prefix of `close_tag`.
                    let hold = longest_prefix_suffix(&self.buffer, close_tag);
                    let emit_len = self.buffer.len() - hold;
                    if emit_len > 0 {
                        let emit: String = self.buffer.drain(..emit_len).collect();
                        push_segment(&mut out, ParsedSegment::Reasoning(emit));
                    }
                    break;
                }

                ParserState::InContent => {
                    if self.trim_leading_newlines_after_close {
                        let trimmed = self.buffer.trim_start_matches(['\r', '\n']);
                        if trimmed.is_empty() {
                            if !eof {
                                self.buffer.clear();
                                break;
                            }
                            self.buffer.clear();
                            self.trim_leading_newlines_after_close = false;
                            break;
                        }
                        let drop_len = self.buffer.len() - trimmed.len();
                        self.buffer.drain(..drop_len);
                        self.trim_leading_newlines_after_close = false;
                    }

                    if !self.buffer.is_empty() {
                        let rest = std::mem::take(&mut self.buffer);
                        push_segment(&mut out, ParsedSegment::Content(rest));
                    }
                    break;
                }
            }
        }

        out
    }
}

impl Default for ReasoningStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

fn push_segment(out: &mut Vec<ParsedSegment>, seg: ParsedSegment) {
    match (out.last_mut(), seg) {
        (Some(ParsedSegment::Reasoning(prev)), ParsedSegment::Reasoning(next)) => {
            prev.push_str(&next);
        }
        (Some(ParsedSegment::Content(prev)), ParsedSegment::Content(next)) => {
            prev.push_str(&next);
        }
        (_, seg) => out.push(seg),
    }
}

/// Returns the byte length of the longest suffix of `haystack` that is a prefix of `needle`.
fn longest_prefix_suffix(haystack: &str, needle: &str) -> usize {
    let max_check = haystack.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && needle.starts_with(&haystack[start..]) {
            return len;
        }
    }
    0
}

/// Stateful stop-sequence matcher that buffers only as many bytes as needed to avoid
/// emitting a partial stop sequence before it completes.
pub struct StopSequenceMatcher {
    stops: Vec<String>,
    max_len: usize,
    buffer: String,
    stopped: bool,
}

impl StopSequenceMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            buffer: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feeds a chunk and returns `(text_to_emit, hit_stop_sequence)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (chunk.to_string(), false);
        }

        self.buffer.push_str(chunk);

        // Find the earliest occurrence of any stop sequence in `self.buffer`.
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(idx) = self.buffer.find(stop.as_str()) {
                earliest = Some(earliest.map_or(idx, |prev| prev.min(idx)));
            }
        }

        if let Some(idx) = earliest {
            let emit: String = self.buffer.drain(..idx).collect();
            self.buffer.clear();
            self.stopped = true;
            return (emit, true);
        }

        // Hold back at most the longest suffix that is a prefix of any stop sequence.
        let mut hold = 0usize;
        for stop in &self.stops {
            hold = hold.max(longest_prefix_suffix(&self.buffer, stop));
        }
        hold = hold.min(self.max_len.saturating_sub(1));

        let emit_len = self.buffer.len() - hold;
        let emit = if emit_len > 0 {
            self.buffer.drain(..emit_len).collect()
        } else {
            String::new()
        };
        (emit, false)
    }

    /// Flushes any remaining buffered text if generation ended without hitting a stop sequence.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.buffer.clear();
            return String::new();
        }
        std::mem::take(&mut self.buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_content_without_reasoning() {
        let mut p = ReasoningStreamParser::new();
        let mut segs = p.push("Hello, world!");
        segs.extend(p.finish());
        assert_eq!(segs, vec![ParsedSegment::Content("Hello, world!".into())]);
    }

    #[test]
    fn parses_split_think_tags_across_chunks() {
        let mut p = ReasoningStreamParser::new();
        let chunks = [
            "  <th",
            "ink>\n",
            "step 1",
            " -> step 2",
            "</th",
            "ink>\n\nFinal ",
            "answer.",
        ];
        let mut out = Vec::new();
        for c in chunks {
            out.extend(p.push(c));
        }
        out.extend(p.finish());

        let reasoning: String = out
            .iter()
            .filter_map(|s| match s {
                ParsedSegment::Reasoning(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        let content: String = out
            .iter()
            .filter_map(|s| match s {
                ParsedSegment::Content(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();

        assert_eq!(reasoning, "step 1 -> step 2");
        assert_eq!(content, "Final answer.");
    }

    #[test]
    fn parses_thought_tag_and_unclosed_reasoning_at_eof() {
        let mut p = ReasoningStreamParser::new();
        let mut out = p.push("<thought>still thinking...");
        out.extend(p.finish());
        assert_eq!(
            out,
            vec![ParsedSegment::Reasoning("still thinking...".into())]
        );
    }

    #[test]
    fn stop_matcher_handles_split_stop_sequence() {
        let mut m = StopSequenceMatcher::new(vec!["STOP!".to_string()]);
        assert_eq!(m.push("hello ST"), ("hello ".to_string(), false));
        assert_eq!(m.push("OP! extra"), ("".to_string(), true));
        assert!(m.is_stopped());
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn stop_matcher_flushes_false_alarm_prefix() {
        let mut m = StopSequenceMatcher::new(vec!["END".to_string()]);
        assert_eq!(m.push("the E"), ("the ".to_string(), false));
        assert_eq!(m.push("lephant"), ("Elephant".to_string(), false));
        assert_eq!(m.finish(), "");
    }
}

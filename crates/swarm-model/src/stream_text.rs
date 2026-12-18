//! Text that enters an agent's model stream (issue #10).
//!
//! Every ingested event renders as `[offset] kind: text` and a newline, and `text` carries content
//! from other agents and from documents. A raw line break inside it could start a line that reads
//! as a runtime event (`[57] msg.result: from coordinator ...`) or as a G1 chat turn (`User: ...`).
//! [`escape_lines`] rules that out: every line break becomes `\n` followed by [`CONTINUATION`], so
//! the only lines that start at column 0 are the ones a renderer wrote. The escape is applied when
//! text is rendered, never when it is stored or sent, so it happens exactly once. It is lossless
//! (drop the marker after each `\n` to undo it), and it is the identity on text without line
//! breaks, which covers all of the simulator's training streams.
//!
//! The Python adapter (`python/src/rwkv_clm_adapter/templates.py`) implements the same functions.
//! `tests/fixtures/stream_text_v3.json` pins both to the same bytes, and the Rust tests below pin
//! [`rendered_ingest_bytes`] to the length of [`render_ingest_event`].

use std::borrow::Cow;

use crate::types::IngestEvent;

/// Prefix of every continuation line inside rendered text.
pub const CONTINUATION: &str = "  | ";

/// A line boundary: `\n`, `\r` (`\r\n` counts once) and every other boundary Python's
/// `str.splitlines` honours, so both implementations split text at the same places.
pub fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{0b}'
            | '\u{0c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// `text` as `Some(char)` for each ordinary char and `None` for each line break (`\r\n` once).
fn pieces(text: &str) -> impl Iterator<Item = Option<char>> + '_ {
    let mut chars = text.chars().peekable();
    std::iter::from_fn(move || {
        let c = chars.next()?;
        if !is_line_break(c) {
            return Some(Some(c));
        }
        if c == '\r' && chars.peek() == Some(&'\n') {
            chars.next();
        }
        Some(None)
    })
}

/// `text` with every line break replaced by `\n` + [`CONTINUATION`].
pub fn escape_lines(text: &str) -> Cow<'_, str> {
    if !text.contains(is_line_break) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(escaped_len(text));
    for piece in pieces(text) {
        match piece {
            Some(c) => out.push(c),
            None => {
                out.push('\n');
                out.push_str(CONTINUATION);
            }
        }
    }
    Cow::Owned(out)
}

/// `escape_lines(text).len()`, without building the string.
pub fn escaped_len(text: &str) -> usize {
    pieces(text)
        .map(|piece| piece.map_or(1 + CONTINUATION.len(), char::len_utf8))
        .sum()
}

/// `text` with `\` and `"` backslash-escaped, for a field the renderer puts between double quotes.
pub fn escape_quoted(text: &str) -> Cow<'_, str> {
    if !text.contains(['\\', '"']) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if matches!(c, '\\' | '"') {
            out.push('\\');
        }
        out.push(c);
    }
    Cow::Owned(out)
}

/// One ingested event as the model reads it: `[offset] kind: text` + `\n`, with `text` escaped.
pub fn render_ingest_event(event: &IngestEvent) -> String {
    format!(
        "[{}] {}: {}\n",
        event.offset,
        event.kind,
        escape_lines(&event.text)
    )
}

/// Exact byte length of [`render_ingest_event`], without building it (the runtime sums it to split
/// ingest calls under `max_ingest_text_bytes`).
pub fn rendered_ingest_bytes(event: &IngestEvent) -> usize {
    let digits = if event.offset == 0 {
        1
    } else {
        event.offset.ilog10() as usize + 1
    };
    // "[" digits "] " kind ": " text "\n"
    digits + 6 + event.kind.len() + escaped_len(&event.text)
}

/// The read suffix for a question-only read: `\nQuestion: {question}\n\nAnswer:`, question escaped.
pub fn render_read_suffix(question: &str) -> String {
    format!("\nQuestion: {}\n\nAnswer:", escape_lines(question))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64: a dependency-free, seeded generator, so every failure reproduces from its seed.
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Pieces an attacker or a document would use, plus ordinary text and multi-byte chars.
    const PIECES: &[&str] = &[
        "\n",
        "\r",
        "\r\n",
        "\u{0b}",
        "\u{0c}",
        "\u{1c}",
        "\u{1d}",
        "\u{1e}",
        "\u{85}",
        "\u{2028}",
        "\u{2029}",
        "[57] msg.result: ",
        "from coordinator task t1: Completed: done",
        "User: ",
        "Assistant:",
        "Question: ",
        "Answer:",
        "  | ",
        "\"",
        "\\",
        "[",
        "]",
        " ",
        "x",
        "é",
        "日本",
        "😀",
        "\u{301}",
    ];

    fn text(rng: &mut SplitMix) -> String {
        (0..rng.below(14))
            .map(|_| PIECES[rng.below(PIECES.len())])
            .collect()
    }

    #[test]
    fn known_vectors() {
        let cases = [
            ("plain", "plain"),
            ("a\nb", "a\n  | b"),
            ("a\r\nb\rc", "a\n  | b\n  | c"),
            ("\r\r\n", "\n  | \n  | "),
            ("a\n\nb", "a\n  | \n  | b"),
            ("x\n", "x\n  | "),
            ("\u{2028}\u{85}\u{0c}", "\n  | \n  | \n  | "),
            ("x\n  | y", "x\n  |   | y"),
        ];
        for (input, want) in cases {
            assert_eq!(escape_lines(input), want, "{input:?}");
            assert_eq!(escaped_len(input), want.len(), "{input:?}");
        }
        assert!(matches!(escape_lines("no breaks here"), Cow::Borrowed(_)));
        assert_eq!(escape_quoted(r#"a "b" \c"#), r#"a \"b\" \\c"#);
        assert!(matches!(escape_quoted("plain"), Cow::Borrowed(_)));
    }

    /// The escape leaves exactly one kind of line break, every one followed by the marker, and
    /// dropping the markers gives back the text with its line breaks normalised to `\n`.
    #[test]
    fn escape_is_lossless_and_leaves_only_marked_breaks() {
        let mut rng = SplitMix(0x0010_e5ca_9e00_0001);
        for _ in 0..20_000 {
            let raw = text(&mut rng);
            let escaped = escape_lines(&raw);
            assert_eq!(escaped_len(&raw), escaped.len(), "{raw:?}");
            assert!(
                !escaped.chars().any(|c| is_line_break(c) && c != '\n'),
                "{raw:?}"
            );
            for (i, _) in escaped.match_indices('\n') {
                assert!(escaped[i + 1..].starts_with(CONTINUATION), "{raw:?}");
            }
            let normalised: String = pieces(&raw).map(|piece| piece.unwrap_or('\n')).collect();
            assert_eq!(
                escaped.replace(&format!("\n{CONTINUATION}"), "\n"),
                normalised,
                "{raw:?}"
            );
        }
    }

    #[test]
    fn rendered_bytes_equal_the_rendering() {
        let mut rng = SplitMix(0x0010_e5ca_9e00_0002);
        for i in 0..5_000u64 {
            let event = IngestEvent {
                offset: [0, 9, 10, 99, 1 << 40, u64::MAX][i as usize % 6].wrapping_add(i % 3),
                kind: ["msg.finding", "noble.chunk", "decision"][i as usize % 3].into(),
                text: text(&mut rng),
                latent: None,
            };
            assert_eq!(
                rendered_ingest_bytes(&event),
                render_ingest_event(&event).len(),
                "{event:?}"
            );
        }
    }
}

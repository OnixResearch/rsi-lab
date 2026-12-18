//! Issue #10: the native renderers agree with the shared, hand-written fixture byte for byte. The
//! Python renderer is checked against the same file by `python/tests/test_stream_text.py`, so this
//! one fixture pins all three renderers of the model stream.

use serde::Deserialize;
use swarm_model::{
    CONTINUATION, IngestEvent, render_ingest_event, render_read_suffix, rendered_ingest_bytes,
};

#[derive(Deserialize)]
struct EventCase {
    offset: u64,
    kind: String,
    text: String,
    rendered: String,
}

#[derive(Deserialize)]
struct ReadCase {
    question: String,
    rendered: String,
}

#[derive(Deserialize)]
struct Fixture {
    continuation: String,
    events: Vec<EventCase>,
    read_suffixes: Vec<ReadCase>,
}

fn fixture() -> Fixture {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/stream_text_v3.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("fixture JSON")
}

#[test]
fn native_renderers_match_the_shared_fixture() {
    let fixture = fixture();
    assert_eq!(fixture.continuation, CONTINUATION);
    for case in &fixture.events {
        let event = IngestEvent {
            offset: case.offset,
            kind: case.kind.clone(),
            text: case.text.clone(),
            latent: None,
        };
        assert_eq!(
            render_ingest_event(&event),
            case.rendered,
            "{:?}",
            case.text
        );
        assert_eq!(
            rendered_ingest_bytes(&event),
            case.rendered.len(),
            "{:?}",
            case.text
        );
    }
    for case in &fixture.read_suffixes {
        assert_eq!(
            render_read_suffix(&case.question),
            case.rendered,
            "{:?}",
            case.question
        );
    }
}

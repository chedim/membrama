//! The answer schema of a request becomes a grammar the sampler follows (docs/design.md, "An answer that follows a schema").
use membrama::engine::grammar_of;

#[test]
fn a_json_schema_becomes_a_grammar_with_a_root_and_a_text_that_is_not_a_schema_is_an_error() {
    let g = grammar_of(r#"{"type": "array", "items": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}}"#).unwrap();
    assert!(g.contains("root ::="), "{g}");
    assert!(grammar_of("not json").is_err());
}

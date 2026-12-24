use super::*;

fn frame(text: &str) -> Result<DataFrame, String> {
    parse(text.as_bytes(), 3)
}

#[test]
fn records_are_the_payload_its_items_or_its_only_list() {
    assert_eq!(frame(r#"[{"a": 1}, {"a": 2}]"#).unwrap().height(), 2);
    let items = frame(r#"{"total": 3, "items": [{"a": 1}], "tags": ["x"]}"#).unwrap();
    assert_eq!(items.height(), 1);
    assert_eq!(
        frame(r#"{"ok": true, "rows": [{"a": 1}]}"#)
            .unwrap()
            .height(),
        1
    );
    assert!(frame(r#"{"x": [{"a": 1}], "y": [{"b": 2}]}"#).is_err());
    assert!(frame(r#"[1, 2]"#).is_err());
    assert!(frame(r#""text""#).is_err());
}

#[test]
fn columns_are_typed_by_every_value() {
    let df = frame(
        r#"[{"i": 1, "f": 1, "b": true, "d": "2024-01-31", "s": "x", "m": 1, "n": null},
                {"i": 2, "f": 2.5, "b": false, "d": null, "s": "y", "m": "two", "n": null}]"#,
    )
    .unwrap();
    let types: Vec<_> = df.dtypes();
    assert_eq!(
        types,
        [
            DataType::Int64,
            DataType::Float64,
            DataType::Boolean,
            DataType::Date,
            DataType::String,
            DataType::String,
            DataType::Null
        ]
    );
    let m = df.column("m").unwrap();
    assert_eq!(m.get(0).unwrap().to_string(), "\"1\"");
}

#[test]
fn missing_fields_are_null_and_nested_values_are_json() {
    let df = frame(r#"[{"a": 1}, {"b": {"c": [1, 2]}}, {"a": 3, "a": 4}]"#).unwrap();
    assert_eq!(df.height(), 3);
    let a = df.column("a").unwrap();
    assert_eq!(a.null_count(), 1);
    assert_eq!(
        a.get(2).unwrap(),
        AnyValue::Int64(4),
        "the last duplicate wins"
    );
    let b = df.column("b").unwrap();
    assert_eq!(b.get(1).unwrap().to_string(), "\"{\"c\":[1,2]}\"");
}

#[test]
fn a_frame_holds_exactly_its_limit() {
    assert!(frame(r#"[{"a":1},{"a":2},{"a":3}]"#).is_ok());
    let e = frame(r#"[{"a":1},{"a":2},{"a":3},{"a":4}]"#).unwrap_err();
    assert!(e.contains("more records than a frame holds"), "{e}");
}

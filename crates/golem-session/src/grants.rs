//! What a yes to a held call may remember.
//!
//! Pure. The actor calls [`offers`] when it holds a call, and journals the
//! result so replay never extracts again; and when an answer names one, to
//! check it against the policy now in force.

use golem_core::policies::Policy;
use golem_core::types::{ArgPointer, CapabilityDecl, GrantLevel, GrantScope, Remember, ScopeRule};
use serde_json::Value;

/// What a yes to this call may remember, narrowest first.
///
/// Empty under an effective `Ask`: only this call. Offers above the
/// policy's ceiling are dropped.
#[must_use]
pub fn offers(decl: &CapabilityDecl, args: &Value, policy: &Policy) -> Vec<Remember> {
    let ceiling = policy.ceiling(decl);
    let mut out: Vec<Remember> = decl
        .scope
        .as_ref()
        .map(|rule| scopes(rule, args))
        .unwrap_or_default()
        .into_iter()
        .filter(|scope| scope.level() <= ceiling)
        .map(Remember::Scope)
        .collect();
    if ceiling == GrantLevel::Tool {
        out.push(Remember::Tool);
    }
    out
}

/// The scopes `rule` finds in `args`, narrowest first. A missing or
/// non-scalar value drops the levels that need it.
fn scopes(rule: &ScopeRule, args: &Value) -> Vec<GrantScope> {
    match rule {
        ScopeRule::Entity { kind, record } => {
            let Some(kind) = values(kind, args) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            if let Some(record) = values(record, args) {
                out.push(GrantScope::Record {
                    kind: kind.clone(),
                    record,
                });
            }
            if !kind.is_empty() {
                out.push(GrantScope::Kind { kind });
            }
            out
        }
        ScopeRule::Domain { url } => url
            .resolve(args)
            .and_then(Value::as_str)
            .and_then(registrable_domain)
            .map(|domain| vec![GrantScope::Domain { domain }])
            .unwrap_or_default(),
    }
}

fn values(pointers: &[ArgPointer], args: &Value) -> Option<Vec<String>> {
    pointers
        .iter()
        .map(|p| p.resolve(args).and_then(canonical))
        .collect()
}

fn canonical(value: &Value) -> Option<String> {
    match value {
        Value::String(_) => serde_json::to_string(value).ok(),
        Value::Number(n) if n.is_i64() || n.is_u64() => Some(n.to_string()),
        _ => None,
    }
}

/// The host's registrable domain, by the public suffix list.
///
/// Only `http` and `https`: the URL parser applies IDNA and lowercasing to
/// those schemes alone, and a host it has not normalized is not a domain.
fn registrable_domain(raw: &str) -> Option<String> {
    let parsed = url::Url::parse(raw).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let url::Host::Domain(host) = parsed.host()? else {
        return None;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    psl::domain_str(&host).map(str::to_string)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use golem_core::policies::Policy;
    use golem_core::types::{
        Approval, ArgPointer, CapabilityDecl, CapabilityId, GrantLevel, GrantScope, Initiator,
        Remember, ScopeRule,
    };
    use serde_json::json;

    fn p(s: &str) -> ArgPointer {
        ArgPointer::parse(s).unwrap()
    }

    fn decl(approval: Approval, scope: Option<ScopeRule>) -> CapabilityDecl {
        CapabilityDecl {
            initiator: Initiator::Either,
            mutating: true,
            approval,
            scope,
            ..CapabilityDecl::new(CapabilityId::ApplyPatch)
        }
    }

    fn entity(kind: &[&str], record: &[&str]) -> Option<ScopeRule> {
        Some(ScopeRule::Entity {
            kind: kind.iter().map(|k| p(k)).collect(),
            record: record.iter().map(|r| p(r)).collect(),
        })
    }

    fn record(kind: &[&str], record: &[&str]) -> Remember {
        Remember::Scope(GrantScope::Record {
            kind: kind.iter().map(|s| (*s).to_string()).collect(),
            record: record.iter().map(|s| (*s).to_string()).collect(),
        })
    }

    fn domain(d: &str) -> Remember {
        Remember::Scope(GrantScope::Domain { domain: d.into() })
    }

    #[test]
    fn one_type_offers_the_record_then_the_tool() {
        let d = decl(Approval::AskOrAuto, entity(&[], &["/invoice/Id"]));
        let args = json!({ "invoice": { "Id": "1042", "BillEmail": "ap@acme.com" } });
        assert_eq!(
            offers(&d, &args, &Policy::default()),
            vec![record(&[], &["\"1042\""]), Remember::Tool]
        );
    }

    #[test]
    fn many_types_offer_record_kind_tool_and_values_stay_typed() {
        let d = decl(Approval::AskOrAuto, entity(&["entity_type"], &["id"]));
        let kind = Remember::Scope(GrantScope::Kind {
            kind: vec!["\"Vendor\"".into()],
        });
        assert_eq!(
            offers(
                &d,
                &json!({ "entity_type": "Vendor", "id": 7 }),
                &Policy::default()
            ),
            vec![
                record(&["\"Vendor\""], &["7"]),
                kind.clone(),
                Remember::Tool
            ]
        );
        assert_ne!(
            offers(
                &d,
                &json!({ "entity_type": "Vendor", "id": "7" }),
                &Policy::default()
            )[0],
            record(&["\"Vendor\""], &["7"]),
            "\"7\" and 7 are different records"
        );
    }

    #[test]
    fn a_create_has_no_record_and_a_missing_kind_drops_both() {
        let d = decl(Approval::AskOrAuto, entity(&["entity_type"], &["id"]));
        assert_eq!(
            offers(
                &d,
                &json!({ "entity_type": "Invoice", "fields": {} }),
                &Policy::default()
            ),
            vec![
                Remember::Scope(GrantScope::Kind {
                    kind: vec!["\"Invoice\"".into()]
                }),
                Remember::Tool
            ]
        );
        assert_eq!(
            offers(&d, &json!({ "id": "7" }), &Policy::default()),
            vec![Remember::Tool]
        );
        let one_type = decl(Approval::AskOrAuto, entity(&[], &["id"]));
        assert_eq!(
            offers(&one_type, &json!({ "fields": {} }), &Policy::default()),
            vec![Remember::Tool]
        );
    }

    #[test]
    fn only_strings_and_integers_name_a_record() {
        let d = decl(Approval::AskOrAuto, entity(&[], &["id"]));
        for bad in [
            json!(4.5),
            json!(true),
            json!(null),
            json!(["1"]),
            json!({ "a": 1 }),
        ] {
            assert_eq!(
                offers(&d, &json!({ "id": bad }), &Policy::default()),
                vec![Remember::Tool],
                "{bad}"
            );
        }
    }

    #[test]
    fn domains_are_registrable_ascii_and_lowercase() {
        let d = decl(
            Approval::AskOrAuto,
            Some(ScopeRule::Domain { url: p("url") }),
        );
        let of = |url: &str| offers(&d, &json!({ "url": url }), &Policy::default());
        assert_eq!(
            of("https://acme.com/contact"),
            vec![domain("acme.com"), Remember::Tool]
        );
        assert_eq!(of("https://www.acme.com/billing")[0], domain("acme.com"));
        assert_eq!(of("https://news.bbc.co.uk/x")[0], domain("bbc.co.uk"));
        assert_eq!(of("https://ACME.com./x")[0], domain("acme.com"));
        assert_eq!(of("https://bücher.de/")[0], domain("xn--bcher-kva.de"));
        assert_eq!(of("https://acme.com:8443/x")[0], domain("acme.com"));
        for none in [
            "http://192.168.0.1/",
            "http://[::1]/",
            "not a url",
            "https://co.uk/",
            "ftp://acme.com/",
        ] {
            assert_eq!(of(none), vec![Remember::Tool], "{none}");
        }
    }

    #[test]
    fn ask_offers_nothing_and_the_ceiling_drops_wider_offers() {
        let args = json!({ "entity_type": "Customer", "id": "88" });
        let scope = entity(&["entity_type"], &["id"]);
        assert!(offers(
            &decl(Approval::Ask, scope.clone()),
            &args,
            &Policy::default()
        )
        .is_empty());

        let d = decl(Approval::AskOrAuto, scope);
        let ceiling = |level| Policy {
            grant_ceiling: HashMap::from([(CapabilityId::ApplyPatch, level)]),
            ..Policy::default()
        };
        assert_eq!(
            offers(&d, &args, &ceiling(GrantLevel::Record)),
            vec![record(&["\"Customer\""], &["\"88\""])]
        );
        assert!(offers(&d, &args, &ceiling(GrantLevel::Call)).is_empty());
    }

    #[test]
    fn an_unscoped_tool_offers_only_the_tool() {
        let d = decl(Approval::AskOrAuto, None);
        assert_eq!(
            offers(&d, &json!({}), &Policy::default()),
            vec![Remember::Tool]
        );
    }
}

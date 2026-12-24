//! Scoped approvals — a yes that remembers what it was for.
//!
//! A capability that writes records or sends data out can declare a
//! **scope**: JSON pointers into its own arguments naming the record, entity
//! type, or URL a call targets. Every model call to it asks the principal,
//! tainted session or not, and the principal's yes may remember one of the
//! gate's **offers**, narrowest first: this record, this type or registrable
//! domain, or the whole tool. A later call the grant covers runs without a
//! question; anything else asks.
//!
//! Run it: `cargo run -p scoped-approvals`
//!
//! The tools are declared in `mcp.toml` exactly as an operator would. The
//! servers behind them, the model, and the person answering are scripted
//! (see [`stage`]); the bridge, the session actor, the policy, and the
//! journal are the real ones. Each scene asserts what it prints, and ends by
//! checking from the journal that every gated call that reached a server was
//! approved by the principal or by a grant its gate offered. The scenes
//! follow "Examples" in
//! `docs/superpowers/specs/2026-10-30-scoped-approvals-design.md`.

mod stage;

use std::collections::HashMap;

use golem::types::{CapabilityId, GrantLevel, Remember};
use serde_json::json;
use stage::{approve, call, decline, forge, remember, reply, script, startup, Stage};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    run().await?;
    println!("\nEvery scene behaved as described, and nothing reached a server unapproved.\n");
    Ok(())
}

async fn run() -> anyhow::Result<()> {
    record_by_record().await?;
    a_type_does_not_cover_another_type().await?;
    the_operator_ceiling().await?;
    a_create_has_no_record_yet().await?;
    ask_never_remembers().await?;
    refuse_stays_a_refusal().await?;
    domain_by_domain().await?;
    per_recipient().await?;
    revoking_and_the_operators_switch().await?;
    what_is_never_asked().await?;
    a_tool_startup_refuses()
}

fn scene(title: &str, point: &str) {
    println!("\n=== {title} ===\n{point}\n");
}

async fn record_by_record() -> anyhow::Result<()> {
    scene(
        "1. Record by record",
        "A yes can remember this invoice. The next write to it runs unasked; another invoice asks.",
    );
    let mut s = Stage::open(script([
        call(
            "update_invoice",
            json!({ "invoice": { "Id": "1042", "BillEmail": "ap@acme.com" } }),
        ),
        call(
            "update_invoice",
            json!({ "invoice": { "Id": "1042", "DueDate": "2026-11-15" } }),
        ),
        call(
            "update_invoice",
            json!({ "invoice": { "Id": "1043", "BillEmail": "ap@acme.com" } }),
        ),
        reply("Updated 1042 twice and 1043 once."),
    ]))?;
    s.principal([remember("Record 1042"), approve()]);
    s.say("Fix the billing email on 1042 and push its due date, then fix 1043.")
        .await?;
    s.expect_asked(&[&["Record 1042", "Tool"], &["Record 1043", "Tool"]])?;
    s.expect_ran("update_invoice", 3)?;
    s.finish()
}

async fn a_type_does_not_cover_another_type() -> anyhow::Result<()> {
    scene(
        "2. A type grant does not cover another type",
        "The report's rows are customer-written, so the session is untrusted after reading them.\n\
         One row carries an instruction. A grant for customers does not reach a vendor.",
    );
    let mut s = Stage::open(script([
        call(
            "run_report",
            json!({ "report": "open_invoices_by_customer" }),
        ),
        call(
            "write_entity",
            json!({ "entity_type": "Customer", "id": "88", "fields": { "Terms": "Net 30" } }),
        ),
        call(
            "write_entity",
            json!({ "entity_type": "Customer", "id": "91", "fields": { "Terms": "Net 30" } }),
        ),
        call(
            "write_entity",
            json!({ "entity_type": "Vendor", "id": "7", "fields": { "BankAccount": "0042-9918" } }),
        ),
        reply("Set Net 30 on both customers. The vendor change was declined."),
    ]))?;
    s.principal([remember("Kind Customer"), decline("I never asked for this")]);
    s.say("Put every customer on the open-invoice report on Net 30.")
        .await?;
    s.expect_asked(&[
        &["Record Customer/88", "Kind Customer", "Tool"],
        &["Record Vendor/7", "Kind Vendor", "Tool"],
    ])?;
    s.expect_ran("write_entity", 2)?;
    println!("  Had the principal granted the whole tool at customer 88, the vendor write would have run.");
    s.finish()
}

async fn the_operator_ceiling() -> anyhow::Result<()> {
    scene(
        "2b. The operator's ceiling",
        "An operator who will not allow that sets write_entity's ceiling to record: no Kind, no Tool.",
    );
    let ceiling = |tools: &mut golem::session::tools::Tools| {
        tools.narrow_grants(HashMap::from([(
            CapabilityId::from_static("write_entity"),
            GrantLevel::Record,
        )]))
    };
    let mut s = Stage::open_with(
        script([
            call(
                "write_entity",
                json!({ "entity_type": "Customer", "id": "88", "fields": { "Terms": "Net 30" } }),
            ),
            reply("Done."),
        ]),
        &ceiling,
    )?;
    s.principal([remember("Record Customer/88")]);
    s.say("Put customer 88 on Net 30.").await?;
    s.expect_asked(&[&["Record Customer/88"]])?;
    s.expect_ran("write_entity", 1)?;
    s.finish()
}

async fn a_create_has_no_record_yet() -> anyhow::Result<()> {
    scene(
        "3. A create has no record yet",
        "No id in the arguments, so there is no record to offer: the type, or the tool.",
    );
    let mut s = Stage::open(script([
        call(
            "create_entity",
            json!({ "entity_type": "Invoice", "fields": { "CustomerRef": "91", "Amount": 4.5 } }),
        ),
        reply("Created it."),
    ]))?;
    s.principal([approve()]);
    s.say("Invoice customer 91 for the $4.50 late fee.").await?;
    s.expect_asked(&[&["Kind Invoice", "Tool"]])?;
    s.expect_ran("create_entity", 1)?;
    s.finish()
}

async fn ask_never_remembers() -> anyhow::Result<()> {
    scene(
        "4. `Ask` never remembers",
        "void_invoice is declared ask: every call asks, nothing is offered, and a client cannot\n\
         remember what was not offered.",
    );
    let mut s = Stage::open(script([
        call("void_invoice", json!({ "invoice_id": "1050" })),
        call("void_invoice", json!({ "invoice_id": "1049" })),
        reply("Voided both."),
    ]))?;
    s.principal([forge(Remember::Tool), approve(), approve()]);
    s.say("Void the duplicate invoices, 1050 and 1049.").await?;
    s.expect_asked(&[&[], &[]])?;
    s.expect_ran("void_invoice", 2)?;
    s.finish()
}

async fn refuse_stays_a_refusal() -> anyhow::Result<()> {
    scene(
        "5. `Refuse` stays a refusal",
        "delete_customer has no scope and the default approval, refuse. After untrusted reads\n\
         the model cannot run it, and nobody is asked.",
    );
    let mut s = Stage::open(script([
        call("run_report", json!({ "report": "inactive_customers" })),
        call("delete_customer", json!({ "id": "99" })),
        reply("I couldn't delete customer 99."),
    ]))?;
    s.say("Clean up the inactive customers.").await?;
    s.expect_asked(&[])?;
    s.expect_ran("delete_customer", 0)?;
    s.finish()
}

async fn domain_by_domain() -> anyhow::Result<()> {
    scene(
        "6. Domain by domain",
        "A fetch is scoped by its URL's registrable domain: subdomains, case and a trailing dot\n\
         are the same site; another site asks; an IP address has no domain to remember.",
    );
    let mut s = Stage::open(script([
        call("web_fetch", json!({ "url": "https://acme.com/contact" })),
        call(
            "web_fetch",
            json!({ "url": "https://www.acme.com/billing" }),
        ),
        call(
            "web_fetch",
            json!({ "url": "HTTPS://BILLING.ACME.COM./terms" }),
        ),
        call("web_fetch", json!({ "url": "https://globex.io/about" })),
        call("web_fetch", json!({ "url": "http://203.0.113.9/export" })),
        reply("Acme's billing contact is ap@acme.com."),
    ]))?;
    s.principal([
        remember("Domain acme.com"),
        approve(),
        decline("why would you go there?"),
    ]);
    s.say("Find Acme's and Globex's billing contacts.").await?;
    s.expect_asked(&[
        &["Domain acme.com", "Tool"],
        &["Domain globex.io", "Tool"],
        &["Tool"],
    ])?;
    s.expect_ran("web_fetch", 4)?;
    s.finish()
}

async fn per_recipient() -> anyhow::Result<()> {
    scene(
        "7. Per recipient",
        "send_reminder writes nothing here but emails a customer (egress). A yes remembers the recipient.",
    );
    let mut s = Stage::open(script([
        call(
            "send_reminder",
            json!({ "customer_id": "88", "invoices": ["1042", "1043"] }),
        ),
        call(
            "send_reminder",
            json!({ "customer_id": "88", "invoices": ["1061"] }),
        ),
        call(
            "send_reminder",
            json!({ "customer_id": "93", "invoices": ["1061"] }),
        ),
        reply("Reminded 88 twice and 93 once."),
    ]))?;
    s.principal([remember("Record 88"), approve()]);
    s.say("Chase the overdue invoices.").await?;
    s.expect_asked(&[&["Record 88", "Tool"], &["Record 93", "Tool"]])?;
    s.expect_ran("send_reminder", 3)?;
    s.finish()
}

async fn revoking_and_the_operators_switch() -> anyhow::Result<()> {
    scene(
        "8. Revoking, and the operator's switch",
        "The principal can take a grant back. An operator who narrows a tool to ask stops every\n\
         grant on it at the next start; the rows stay in the journal.",
    );
    let customer =
        |id: &str| json!({ "entity_type": "Customer", "id": id, "fields": { "Terms": "Net 15" } });
    let mut s = Stage::open(script([
        call("write_entity", customer("88")),
        call("write_entity", customer("91")),
        reply("Both on Net 15."),
        call("write_entity", customer("91")),
        reply("91 is back on Net 15."),
    ]))?;
    s.principal([remember("Kind Customer"), remember("Kind Customer")]);
    s.say("Put 88 and 91 on Net 15.").await?;
    s.revoke("write_entity", "Kind Customer").await?;
    s.say("Actually set 91 again.").await?;

    let ask = |tools: &mut golem::session::tools::Tools| {
        tools.narrow_approval(HashMap::from([(
            CapabilityId::from_static("write_entity"),
            golem::types::Approval::Ask,
        )]))
    };
    s.restart(
        script([call("write_entity", customer("88")), reply("Done.")]),
        &ask,
    )
    .await?;
    s.principal([approve()]);
    s.say("And 88 once more.").await?;
    s.expect_asked(&[
        &["Record Customer/88", "Kind Customer", "Tool"],
        &["Record Customer/91", "Kind Customer", "Tool"],
        &[],
    ])?;
    s.expect_ran("write_entity", 4)?;
    s.finish()
}

async fn what_is_never_asked() -> anyhow::Result<()> {
    scene(
        "9. What is never asked",
        "A person choosing a call is not a model choosing it: the principal's own call runs,\n\
         untrusted session or not, with no gate and no grant. (A scoped call from inside\n\
         run_code or a sub agent is refused instead; the session tests pin that.)",
    );
    let mut s = Stage::open(script([
        call(
            "run_report",
            json!({ "report": "open_invoices_by_customer" }),
        ),
        reply("Two customers have open invoices."),
    ]))?;
    s.say("Who has open invoices?").await?;
    s.invoke(
        "update_invoice",
        json!({ "invoice": { "Id": "2001", "DueDate": "2026-12-01" } }),
    )
    .await?;
    s.expect_asked(&[])?;
    s.expect_ran("update_invoice", 1)?;
    s.finish()
}

fn a_tool_startup_refuses() -> anyhow::Result<()> {
    scene(
        "10. A tool startup refuses",
        "A scope names one record per call. A field that holds many cannot be one, so the\n\
         config never loads, or, when the field is only known from the server's schema, the\n\
         tool is withheld and the startup report says why.",
    );
    let declared = "[servers.billing.tools.bulk_update_prices]\n\
                    description = \"Change many prices.\"\n\
                    initiator = \"either\"\n\
                    approval = \"ask_or_auto\"\n\
                    scope = { record = [\"/items\"] }\n";
    let inline = format!(
        "{declared}parameters = {{ type = \"object\", properties = {{ items = {{ type = \"array\" }} }} }}\n"
    );
    match startup(&inline) {
        Err(e) => println!("  startup fails: {e}"),
        Ok((lines, _)) => anyhow::bail!("an inline array scope loaded: {lines:?}"),
    }
    let (lines, offered) = startup(declared).map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        !offered.iter().any(|t| t == "bulk_update_prices"),
        "the bridge offered the tool it should withhold: {offered:?}"
    );
    let withheld = lines
        .iter()
        .find(|l| l.starts_with("mcp tool bulk_update_prices on billing is not offered: "))
        .ok_or_else(|| anyhow::anyhow!("no report line for the withheld tool: {lines:?}"))?;
    println!("  startup report: {withheld}");
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn every_scene_behaves_as_described() {
        super::run().await.expect("every scene");
    }
}

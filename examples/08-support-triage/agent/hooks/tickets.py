"""The tickets server's arguments and results, for golem's MCP bridge.

arguments() writes ticket ids one way, and refuses a post_reply whose body is
blank or still holds a draft's placeholder, before anything reaches the
customer. result() drops quoted reply chains and signatures from get_ticket's
messages, so the model reads what the customer wrote this time and not the
whole thread again.

Portable Python: plain functions, no imports. HookFailure comes from the
runtime, as in hooks/bi.py.
"""

PLACEHOLDERS = ("[customer name]", "[name]", "{{", "TODO", "Missing:")
SIGNATURE_MARKERS = ("-- ", "Sent from my ", "Get Outlook for ")


def _ticket_id(value):
    if not isinstance(value, str) or not value.strip():
        raise HookFailure("ticket_id is required, like T-10442")
    tid = value.strip().upper()
    if not tid.startswith("T-"):
        tid = "T-" + tid
    return tid


def _fresh(text):
    """The part of one message the customer wrote this time."""
    kept = []
    for line in text.splitlines():
        if line.startswith(">"):
            continue
        if line.startswith("On ") and line.rstrip().endswith("wrote:"):
            break
        if any(line.startswith(m) for m in SIGNATURE_MARKERS):
            break
        kept.append(line)
    return "\n".join(kept).strip()


def arguments(tool, value):
    if not isinstance(value, dict):
        return value
    out = dict(value)
    if "ticket_id" in out:
        out["ticket_id"] = _ticket_id(out["ticket_id"])
    if tool == "post_reply":
        body = out.get("body")
        if not isinstance(body, str) or not body.strip():
            raise HookFailure("post_reply: the reply is empty")
        for mark in PLACEHOLDERS:
            if mark in body:
                raise HookFailure(
                    "post_reply: the reply still contains " + repr(mark)
                    + "; fill it in or remove it before posting"
                )
    return out


def result(tool, value):
    if tool != "get_ticket" or not isinstance(value, dict):
        return value
    messages = value.get("messages")
    if not isinstance(messages, list):
        return value
    out = dict(value)
    out["messages"] = [
        dict(m, body=_fresh(m["body"])) if isinstance(m, dict) and isinstance(m.get("body"), str) else m
        for m in messages
    ]
    return out

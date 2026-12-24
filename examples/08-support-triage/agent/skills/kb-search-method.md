---
name: Knowledge base search method
description: How to search the knowledge base so the first few searches find the article. Load before your first search_kb call.
requires: [search_kb]
---

Search for the symptom the customer sees, not their diagnosis of it:
"invoice shows wrong tax" rather than "tax engine bug".

Use the product's menu names. Articles are titled after them.

If two searches find nothing, widen one word at a time rather than rewriting
the whole query, and then try `search_tickets` for the same words. A past
ticket often links the article a search missed.

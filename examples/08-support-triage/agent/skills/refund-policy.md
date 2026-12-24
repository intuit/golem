---
name: Refund policy
description: The refund and credit rules and their limits. Load before answering any question about money back, credits, or a charge the customer disputes.
requires: [lookup_account]
---

Check the account's plan and billing date with `lookup_account` first. The
rules depend on both.

- **Within 30 days of a charge:** a full refund of that charge is allowed.
  Say it will appear in 5 to 10 business days.
- **After 30 days:** no refund. Offer a credit for the unused part of the
  current period instead.
- **Annual plans:** a refund after 30 days needs a supervisor. Do not offer
  one; load `escalation` and hand the ticket over.
- **Disputed charges:** never confirm or deny a chargeback. Hand it over.

You cannot issue refunds or credits yourself. Your reply tells the customer
what will happen, and the engineer issues it.

# Security policy

## Reporting a vulnerability

Please keep vulnerability details out of public issues, pull requests and discussions. Use **Report a security finding** under **Responsible disclosure** at the [Intuit Security Center](https://security.intuit.com/contact-us).

Include the affected commit or version, runtime configuration, expected behavior, impact and a minimal reproduction using synthetic data. Remove credentials, personal data and private service addresses from logs and examples.

## Supported versions

Report findings against the latest code on `main`. The project has no separate maintenance branches.

## Running Golem

Keep the demo on loopback. It accepts any nonempty bearer token. In a deployment, supply a verified identity provider, enforce tenant boundaries and limit tool access. Local processes inherit host permissions. Run untrusted code in a separate, isolated environment. Treat journals and diagnostic streams as sensitive. See [Embed Golem](README.md#embed-golem) for host responsibilities.

## Local CLI

`golem serve` accepts one configured bearer token on loopback. Everyone with
that token shares a principal and journal. Keep the listener local, protect
the database and use a separate journal per trust boundary. Review an agent's
MCP URLs, credential variable names, tool declarations and hooks before
running it. Forks can repeat external actions when you send new messages.

The optional Python guest limits what a program can access directly. A tool
exposed to that guest still runs with the permissions of its implementation.

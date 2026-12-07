# SiemensGPT as an MCP client of docs-bridge

SiemensGPT (SGPT) is to reach docs-bridge as an MCP tool in a private workspace. This
note holds what the SGPT side requires, what this repo already gives, the two gaps, and
the path from a shared API key to per-user OAuth. Status: plan
`multi-user-rollout-plan.md` §8 step 8.

## 1. What SGPT requires (from the SGPT team, 2026-12-07)

- **Registration.** Only private (premium) workspaces add MCPs, by Workspace
  Administrators, Developers and Managers: Library -> Tools -> Add MCP, which searches
  the SDC Agent Registry & Marketplace (ARM). An MCP must be published in ARM first;
  ARM's review/approval is owned by the ARM team, not SGPT.
- **Credentials.** Four options: None, API Key, OAuth (client secret), OAuth (public
  client, PKCE). An MCP imported from ARM uses per-user credentials; an admin can
  switch it to a shared key. An API key is shared and visible to everyone who manages
  connections in the workspace. With PKCE each user signs in with their own Entra ID
  account against the MCP's app registration and that user's token is sent to the MCP;
  no client secret is stored in SGPT.
- **Who uses it.** The workspace admin grants tool access per user and per Entra group
  added to the workspace. With per-user OAuth the MCP can also limit who gets a token
  (users/groups assigned to its app registration).
- **Network.** The MCP must be reachable from SGPT (AWS eu-west-1); "Test connection"
  in the dialog checks it before saving. Official network/security requirements for
  MCPs hosted outside SDC: open, SGPT team to confirm.
- **Classification.** An ACP level (C0-C2) is picked on import; SGPT is certified up to
  ACP-2. Pick the level of the most sensitive corpus the server will hold.

## 1a. The ARM registration form

ARM's MCP form (entry: ARM page -> "Bring your MCP" -> Register a MCP Server, or the
search popover -> Register MCP) has four steps and no separate publish step: the
**Status** field alone controls visibility. The values for docs-bridge, and why:

| Step | Field | Value |
|---|---|---|
| Basic Information | Name | `docs-bridge` |
| | Description | what it searches, the two tools (`list_subjects`, `search(subject, query, k)` -> cited passages: source document, section, date), retrieval only, self-hosted on AWS with a GPU reranker |
| | Platform | AWS |
| | Status | Draft until the endpoint is live and SGPT's test connection passes (ask SGPT whether a workspace can import a Draft MCP) |
| | Domain | from ARM's list |
| Configuration | Owner / Deputy / Tech. Owner | Deputy a second person, so the entry does not hang on one |
| Configuration (MCP) | Version | `2025-11-25`: MCP versions are dates, not `1.0`. The pinned `mcp==1.30.0` (server lock) supports 2024-11-05, 2025-03-26, 2025-06-18, 2025-11-25 (`mcp.shared.version.SUPPORTED_PROTOCOL_VERSIONS`); re-read it when the lock moves |
| | Transport | **HTTP** (streamable HTTP at `/mcp`); the form defaults to WebSocket, and SSE is the older transport we do not serve |
| | Streaming | Yes |
| Access and Connectivity | Auth | API Key (phase 1) |
| | Endpoint | `https://<hostname>/mcp` -- hostname OPEN (gap 2; needs a registered hostname, process to be found) |
| | Repository | the curated mirror of this repo, `code.siemens.com/bnl-services/standardization/bnl-docs-bridge` (`tools/publish/`), not the personal GitHub repo. The deploy repo (`anton.nanchev/bnl-docs-bridge`) goes, sanitized, to `bnl-services/cloud-administration/` -- a separate step |
| | Usage example | the call below |

ARM's own example curl (no `jsonrpc`/`id`, no `Accept`) is not a valid MCP call.
Ours, `tools/list` without `initialize` because the server is stateless (not yet run
against a public endpoint -- check it when gap 2 closes):

```
curl -X POST https://<hostname>/mcp \
  -H "Authorization: Bearer <api-key>" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

## 2. Phase 1: shared API key, every user sees every corpus

The server already works this way: `server.py` `BearerAuth` accepts a set of static
tokens (`DOCS_BRIDGE_TOKENS`, one per client, independently revocable), and any valid
token may search every subject. MCP is streamable HTTP at `/mcp`, stateless
(`stateless_http=True`), so any pool member serves any request. SGPT gets its own token
next to `librechat` and `operator`. Gate 3 (`notes/gate3/release-2026-12-07/`) sized the
server at 30 concurrent users (realistic p95 4.46 s).

What phase 1 gives up: the key is visible to the workspace's connection managers; the
server cannot tell users apart (no per-user audit or quota); access is all-or-nothing.
Accepted for the first user tests, with the corpora curated by hand.

### Gap 1 -- the API key header (OPEN, user checks with SGPT)

The gate accepts only `Authorization: Bearer <token>`. What SGPT's "API Key" option
sends is not known. If it is a custom header (e.g. `X-API-Key`) or a different prefix,
`BearerAuth` needs to read a configured header name (required key, no default) -- a
small change, but one more image build and deploy before the test connection passes.

### Gap 2 -- no public endpoint (OPEN, next work)

The server is reachable only inside the host (LibreChat on the host, operators through
an SSM port forward; plan §8 "ALB, real ingress ... come later"). SGPT needs a public
HTTPS URL, which is also what ARM registers. Deploy-layer work (bnl-docs-bridge):

- a load balancer with a TLS certificate in front of the server's port 8080;
- a security group allowing SGPT's egress addresses only (ask SGPT for the list);
- health check on `/healthz` (open route; Gate 3: worst 0.055 s at 30 users);
- an idle timeout above `server.search_timeout_s` (30 s), so a queued search is not
  cut by the balancer.

Only `/healthz`, `/mcp` and the REST mirror (`/v1/...`) are served; everything but
`/healthz` is behind the token.

## 3. Phase 2: OAuth public client (PKCE), access per group

Feasible without re-ingesting: access is decided per request, not stored in the data.
A subject is its own Qdrant collection, so "this group may search these subjects" is a
check on the request; vectors and payloads do not change.

Changes in this repo:

1. **Validate Entra tokens.** `BearerAuth` becomes a resource-server gate: JWT
   signature against Entra's JWKS, issuer = the tenant, audience = the app
   registration, expiry. Static tokens stay accepted beside it (LibreChat, operator)
   during the move. The server then needs egress to `login.microsoftonline.com` for
   the keys.
2. **Identity -> subjects.** App roles on the app registration, Entra groups assigned
   to them, the `roles` claim read from the token (not the `groups` claim, which is
   dropped for users in more than ~200 groups). Each subject gets a required
   `allowed_roles`; a static token maps to its subjects explicitly in config.
3. **Enforce everywhere a subject shows:** `list_subjects` filters; `search` refuses a
   subject the caller may not see and `"all"` expands to the allowed ones only; the
   REST mirror the same; the MCP server instructions stop carrying the full subject
   catalog (today built once at startup from every subject's description -- it would
   leak subject names to everyone).

Outside this repo: an Entra app registration in the Siemens tenant with app roles and
"assignment required", created by someone with tenant admin rights -- likely the
longest lead time of phase 2.

**What would force a re-ingest: subject boundaries.** Restricting a subject is free;
splitting one later because two audiences share it re-ingests the documents that move.
So curate now with **one subject per future access boundary**, even while everyone sees
everything. Finer access inside a subject is possible without re-ingest (a payload
filter on the document path at query time) but is the messier route.

This supersedes plan §9's "per-user auth inside docs-bridge: not doing" for SGPT.

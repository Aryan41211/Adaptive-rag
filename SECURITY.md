# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.0.0   | :white_check_mark: |

## Reporting a Vulnerability

Please do not open public issues for security vulnerabilities. Email the maintainer with details including affected component, version, steps to reproduce, and potential impact. Allow up to 7 days for an initial response.

## Security Practices

- **No committed secrets.** `.env`, `deploy/secrets/`, and credential files are gitignored. Use `.env.example` as a template.
- **JWT secret validation** — placeholder or short `JWT_SECRET_KEY` values are refused at startup (minimum 32 characters).
- **Passwords hashed with bcrypt** before storage; timing-neutral login verification.
- **Per-user data isolation** — each user has a private document index; conversations keyed by `(user_id, session_id)`.
- **Upload hardening** — size cap, extension allowlist, PDF magic-byte / UTF-8 content sniffing, filename basename reduction.
- **Token revocation** — `POST /auth/logout` denylists tokens until natural expiry, honored by every worker.
- **CORS and host allowlisting** — off by default, configurable via `CORS_ALLOW_ORIGINS` and `ALLOWED_HOSTS`.
- **Non-root container** — image runs as uid 10001 with a healthcheck.
- **API docs can be disabled** — `ENABLE_API_DOCS=false` removes `/docs`, `/redoc`, `/openapi.json`; the TLS edge returns 404 regardless.
- **Secrets from files** — any setting can be supplied as a file in `SECRETS_DIR` (Docker secrets / Kubernetes convention).

## Scope

Adaptive-rag is an agentic RAG service. It handles user-uploaded documents and conversation history. It does not process payment information or credentials beyond locally configured API keys and JWT secrets.
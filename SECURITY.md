# Security Policy

## Supported versions

This is a research artefact. Only the latest tagged release receives fixes.

| Version | Supported |
|---|---|
| 1.x | ✅ |
| < 1.0 | ❌ |

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Instead, use
GitHub's private vulnerability reporting on the repository
(**Security → Report a vulnerability**), or email the maintainer listed in
`CITATION.cff`.

Please include:

- a description of the issue and its impact,
- steps to reproduce (or a minimal proof of concept),
- the affected version/commit and Python version.

You can expect an acknowledgement within a reasonable timeframe and a
coordinated disclosure once a fix is available.

## Scope

The project runs local numeric experiments on research datasets and does not
intend to be exposed as a network service. The main areas of interest are
arbitrary-code execution through dataset loading (CSV/XLSX ingestion, model
checkpoints) and dependency supply-chain issues.

# Security

Model Behavior Lab is a local-first toolkit. Study data — prompts, responses, notes — stays in files on your computer, and the optional API runner uses your own key. There is no server component and no account.

## What it protects against

| Threat | How | Where |
|---|---|---|
| Someone on the same network reads your study through the dashboard | `mblab dashboard` listens on `localhost` unless you pass `--address` | `src/mblab/cli.py` `dashboard` |
| Personal data or secrets leave with a shared study | `mblab validate` scans recorded text for e-mail addresses, phone and card numbers, private keys and API keys or tokens, and masks what it finds in its messages | `tests/test_privacy.py`, `tests/test_api_evidence_privacy.py` |
| A study definition runs code when loaded | Definitions are parsed with a `yaml.SafeLoader` subclass, which builds plain data only | `src/mblab/definition_yaml.py` |
| A CI job leaks the repository token or runs a moved action tag | Actions are pinned to commit SHAs and checkouts keep no credentials (`persist-credentials: false`); the workflow has read-only `contents` permission | `.github/workflows/ci.yml` |

## Out of scope

- **What you record.** The privacy scan finds common patterns; it cannot find everything. Review a study before sharing it.
- **The services you study.** Findings about how an AI client behaves are research results, not vulnerabilities in this tool.
- **Exposing the dashboard on purpose.** It has no authentication; `--address 0.0.0.0` makes your study readable to your network.

## Reporting a vulnerability

Please do not post reproduction details in a public issue. Use this repository's **Security tab → Report a vulnerability** (GitHub private vulnerability reporting). If that option is not shown, open an issue titled "Security contact" with no details, and I will follow up.

Only the latest release and the `main` branch are supported.

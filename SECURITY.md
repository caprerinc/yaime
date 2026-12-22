# Security Policy

## Privacy & Local-First Design

YAIME is engineered to keep your typing private and local to your device:

- **No background keystroke logging or upload**: Composition buffers, raw keystrokes, committed text, and learned phrases stay on your local machine. The only exceptions are (1) a single phrase you explicitly review and submit via Settings feedback (`POST /v1/feedback`), and (2) opt-in anonymous aggregate telemetry on macOS (PostHog US region, **default OFF**, random UUID cleared on opt-out; never includes raw keystrokes or committed text).
- **No external network calls during typing**: Lattice conversion and optional neural Kana-to-Kanji conversion / context reranking run 100% locally offline.
- **Opt-in local ghost autosuggest**: Phrase suggestions are disabled by default, derived solely from local committed history, and never inject unconfirmed text into host application marked text.
- **Cryptographically verified updates**: Over-the-air dictionary updates and application update manifests are verified with Ed25519 signatures and SHA-256 checksums before use.

## Supported Versions

Security fixes are applied to the latest release series on `main`.

## Reporting a Vulnerability

If you discover a security vulnerability, privacy leak, signature-verification bypass, or privilege-escalation issue in YAIME, **please do not open a public GitHub issue**.

Instead, report it privately through one of the following channels:

1. **GitHub Private Security Advisories**: Open a private advisory at `https://github.com/caprerinc/yaime/security/advisories/new`.
2. **Security Email**: Send details to `security@caprer.co.jp` (matches `https://yaime.caprer.co.jp/.well-known/security.txt`).
3. **Contact Form**: Submit a report via [https://www.caprer.co.jp/contact](https://www.caprer.co.jp/contact) mentioning **YAIME Security**.

Please include a clear description of the issue, affected version/platform, reproduction steps, and potential impact. We aim to acknowledge receipt within **72 hours** and coordinate remediation and disclosure promptly.

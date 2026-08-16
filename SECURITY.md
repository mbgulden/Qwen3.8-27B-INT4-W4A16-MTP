# Security Policy

## Supported Versions

| Version | Supported          |
|---------|-------------------|
| 1.x.x   | :white_check_mark: |
| < 1.0   | :x:               |

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it
privately. **Do not open a public issue.**

### How to Report

Send an email to **[INSERT SECURITY CONTACT EMAIL]** with:

- A description of the vulnerability
- Steps to reproduce
- The affected version(s)
- Your assessment of the impact
- Any potential mitigations you've identified

### What to Expect

- **Initial response**: Within 48 hours of your report
- **Status updates**: Weekly until resolved
- **Fix timeline**: Critical issues within 7 days, others within 30 days

### Disclosure Policy

We follow [coordinated disclosure](https://en.wikipedia.org/wiki/Coordinated_vulnerability_disclosure):
1. We will work with you to understand and fix the issue
2. We will not take legal action against researchers who follow this policy
3. We will credit you in the release notes (unless you prefer anonymity)

## Important Notes

This project:

- **Does NOT collect** any user data, telemetry, or analytics
- **Does NOT include** any pre-trained model weights (downloads from HuggingFace at runtime)
- **Does NOT phone home** to any service
- **Reads environment variables** like `HF_TOKEN` only when explicitly configured to do so
- **Saves files** only to the directories you specify via `--output-dir` and `--model-dir`

## Credential Hygiene

This project follows these principles:

1. **Never hardcode secrets** — all credentials are passed via environment variables or CLI flags
2. **Never commit tokens** — use `.gitignore` to exclude `.env`, `secrets.yaml`, etc.
3. **Never log credentials** — even in error messages
4. **Read-only by default** — no remote code execution, no auto-update mechanisms

## Known Security Considerations

- **PyTorch `trust_remote_code=True`**: This is required to load Qwen3.8-27B's custom code. Only enable this for repositories you trust.
- **Pickle files (`*.bin`/`.pt`)**: We use `safetensors` (`*.safetensors`) which is a more secure alternative to pickle.
- **HF_TOKEN permissions**: When uploading, use a token with **write** permission only, not **admin**.

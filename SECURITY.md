# Security Policy

## Supported versions

Only the latest release receives security fixes.

## Reporting a vulnerability

Please **do not** open a public issue for security problems.
Use GitHub's private reporting: **Security → Report a vulnerability** on this repository.

Include steps to reproduce, the affected version, and the potential impact.
You can expect an initial response within a few days.

## Things to keep in mind when using QuantLab

- Hugging Face tokens typed into the UI are used only for the current request and are not written to disk
  by QuantLab. Do not share logs or screenshots that contain tokens.
- `trust_remote_code` executes code shipped with a model. Enable it only for repositories you trust.
- Do not expose the UI on a public network (`--host 0.0.0.0` / `--share`) without authentication;
  anyone who can reach it can download models and run quantization jobs on your machine.

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-25

### Added

- `retry_on_length` option (default `False`).
- Retry nudges are tagged with `additional_kwargs["retry_reminder"] = True`.

### Changed

- Provider-flagged refusals are no longer retried.
- Empty responses that stopped at the output token limit are no longer retried
  unless `retry_on_length=True`.
- README: `ModelCallLimitMiddleware` does not count retries made inside
  `wrap_model_call`; it is not a hard ceiling on model calls.

## [0.1.0] - 2026-10-25

### Added

- `EmptyResponseRetryMiddleware`: retries with a corrective nudge when the model
  returns no text and no tool calls.
- `is_empty_ai_message` and `EmptyModelResponseError`.

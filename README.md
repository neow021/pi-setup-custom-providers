# pi-setup-custom-providers

Interactive wizard to manage custom LLM providers and models for the [pi coding agent](https://github.com/earendil-works/pi), forked from `pi-setup-custom-providers@1.0.1` with live startup auto-discovery, Pi-native chat testing, and `/thinking-extra`.

## Features

- **Provider Management** — Add, edit, remove custom providers (Ollama, OpenRouter, Groq, Together, DeepSeek, Mistral, Anthropic, Google, llama.cpp, LM Studio, enowX Labs, CLI Proxy API, and more)
- **Live Auto-Discovery on Startup** — Per-provider `autoDiscover: true` fetches upstream models in memory on startup and via Pi's native `refreshModels` (works with `openai-responses`, `openai-completions`, etc.), keeping `models.json` clean while still supporting per-model overrides
- **Model Discovery** — Auto-discover models from provider APIs with rich metadata (context window, max tokens, reasoning support, image input including `modalities.input` & `architecture`, and per-million-token pricing including cache rates)
- **Health Checks** — Background connectivity checks with per-provider status
- **Chat Testing (Pi-native path)** — Tests models through Pi's own `modelRegistry.streamSimple` pipeline (same auth, headers, compat, and reasoning path as real sessions); press `Enter` on a passing model to switch immediately, or `C` on relay compat errors to apply the suggested compat fix and retest
- **Thinking Level Maps & `/thinking-extra`** — Auto-parses upstream `reasoning_levels` / `supported_reasoning_levels` into `thinkingLevelMap` (automatically unlocking `xhigh` / `max` and hiding unsupported levels), and provides `/thinking-extra` (via `before_provider_request`) to select extra upstream effort levels beyond Pi's 7 built-in tiers (such as `ultra` and `persistent`)
- **Import/Export** — Share provider configurations as JSON
- **Ollama Cloud Tier Detection** — Probes which models are free vs pro subscription
- **Batch Operations** — Multi-select models for bulk edits (limits, reasoning, image support)

## Install

```bash
pi install git:github.com/neow021/pi-setup-custom-providers
```

Or via HTTPS URL:

```bash
pi install https://github.com/neow021/pi-setup-custom-providers
```

## Usage

In pi, run:

```
/setup-custom-providers                 # Open interactive TUI wizard
/setup-custom-providers status          # Show auto-discovery status & live model counts
/setup-custom-providers refresh [name]  # Re-fetch live models for auto-discover providers
/thinking-extra [level|auto|status]     # Select extra upstream effort levels (e.g. ultra, persistent)
```

Set `PI_SETUP_CUSTOM_PROVIDERS_TIMEOUT_MS` (default `8000`) to customize discovery timeout, or `PI_OFFLINE=1` to skip startup network discovery.

This opens an interactive TUI wizard where you can:

1. Add providers from presets or custom URLs
2. Discover models from the provider's API
3. Configure model capabilities (reasoning, image input, context window, etc.)
4. Test connectivity and chat completions
5. Manage compatibility settings

## Supported Providers

| Provider | Type | Auto-Discovery |
|----------|------|----------------|
| Ollama (local) | Local | ✅ via `/api/tags` + `/api/show` |
| Ollama Cloud | Cloud | ✅ with tier probing |
| llama.cpp | Local | ✅ via `/v1/models` + `/props` |
| LM Studio | Local | ✅ via `/v1/models` |
| OpenRouter | Cloud | ✅ with pricing |
| Together AI | Cloud | ✅ |
| Groq | Cloud | ✅ |
| DeepSeek | Cloud | ✅ |
| Mistral | Cloud | ✅ |
| Anthropic | Cloud | ✅ |
| Google Gemini | Cloud | ✅ |
| enowX Labs | Gateway | ✅ with tiers |
| CLI Proxy API | Proxy | ✅ |

## License

MIT

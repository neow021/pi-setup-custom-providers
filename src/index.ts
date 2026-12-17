/**
 * Setup Custom Providers Extension — Polished Overlay Edition
 *
 * Semua overlay popup (floating modal) di tengah layar.
 *
 * Command: /setup-custom-providers
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Theme } from "@earendil-works/pi-coding-agent";
import { matchesKey, truncateToWidth, visibleWidth, type TUI, type KeybindingsManager } from "@earendil-works/pi-tui";
import { execSync } from "node:child_process";
import { copyFileSync, readFileSync, writeFileSync, renameSync, existsSync, chmodSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

// ═══════════════════════════════════════════════════════════════
//  Config & Types
// ═══════════════════════════════════════════════════════════════

const AGENT_DIR = process.env.PI_CODING_AGENT_DIR ?? join(homedir(), ".pi", "agent");
const MODELS_JSON = join(AGENT_DIR, "models.json");
const MODELS_JSON_BAK = `${MODELS_JSON}.bak`;
const SETTINGS_JSON = join(AGENT_DIR, "settings.json");
const SETTINGS_JSON_BAK = `${SETTINGS_JSON}.bak`;
const AUTH_JSON = join(AGENT_DIR, "auth.json");
const AUTO_DISCOVERY_TIMEOUT_MS = Number(process.env.PI_SETUP_CUSTOM_PROVIDERS_TIMEOUT_MS) || 8000;

let activePi: ExtensionAPI | undefined;
const dynamicallyRegisteredProviders = new Set<string>();

const API_OPTS = [
  "openai-completions",
  "openai-responses",
  "anthropic-messages",
  "google-generative-ai",
  "mistral-conversations",
  "bedrock-converse-stream",
];

const PROVIDER_PRESETS: Array<{ name: string; baseUrl: string; cloudUrl?: string; api: string; needsKey: boolean; description: string }> = [
  { name: "enowxai", baseUrl: "http://localhost:1430/v1", api: "openai-completions", needsKey: true, description: "enowX Labs (multi-model AI gateway)" },
  { name: "cliproxyapi", baseUrl: "http://127.0.0.1:8317/v1", api: "openai-completions", needsKey: true, description: "CLI Proxy API (OpenAI proxy)" },
  { name: "ollama", baseUrl: "http://localhost:11434/v1", cloudUrl: "https://ollama.com/v1", api: "openai-completions", needsKey: false, description: "Ollama (local or remote)" },
  { name: "llamacpp", baseUrl: "http://localhost:8080/v1", api: "openai-completions", needsKey: false, description: "llama.cpp server (local)" },
  { name: "lmstudio", baseUrl: "http://localhost:1234/v1", api: "openai-completions", needsKey: false, description: "Local LM Studio" },
  { name: "openrouter", baseUrl: "https://openrouter.ai/api/v1", api: "openai-completions", needsKey: true, description: "OpenRouter (multi-provider)" },
  { name: "together", baseUrl: "https://api.together.xyz/v1", api: "openai-completions", needsKey: true, description: "Together AI" },
  { name: "groq", baseUrl: "https://api.groq.com/openai/v1", api: "openai-completions", needsKey: true, description: "Groq (fast inference)" },
  { name: "deepseek", baseUrl: "https://api.deepseek.com/v1", api: "openai-completions", needsKey: true, description: "DeepSeek" },
  { name: "mistral", baseUrl: "https://api.mistral.ai/v1", api: "mistral-conversations", needsKey: true, description: "Mistral AI" },
  { name: "anthropic", baseUrl: "https://api.anthropic.com", api: "anthropic-messages", needsKey: true, description: "Anthropic (Claude)" },
  { name: "google", baseUrl: "https://generativelanguage.googleapis.com/v1beta", api: "google-generative-ai", needsKey: true, description: "Google Gemini" },
];

interface PModel {
  id: string;
  name?: string;
  reasoning?: boolean;
  defaultReasoningLevel?: string;
  thinkingLevelMap?: ThinkingLevelMap;
  input?: string[];
  cost?: { input: number; output: number; cacheRead: number; cacheWrite: number };
  contextWindow?: number;
  maxTokens?: number;
  limitSource?: "detected" | "inferred" | "default" | "manual";
}

/**
 * Maps pi's internal thinking levels to provider-specific reasoning_effort values.
 * - If a level maps to a string, that string is sent as reasoning_effort.
 * - If a level maps to null, that level is disabled (hidden from the UI).
 * - If a level is undefined, it uses the level name as-is (default behavior).
 * - xhigh is ONLY available if explicitly mapped (pi core requirement).
 */
interface ThinkingLevelMap {
  off?: string | null;
  minimal?: string | null;
  low?: string | null;
  medium?: string | null;
  high?: string | null;
  xhigh?: string | null;
  max?: string | null;
}

interface PCompat {
  supportsStore?: boolean;
  supportsDeveloperRole?: boolean;
  supportsReasoningEffort?: boolean;
  supportsUsageInStreaming?: boolean;
  maxTokensField?: string;
  supportsStrictMode?: boolean;
  supportsLongCacheRetention?: boolean;
  sendSessionIdHeader?: boolean;
}

interface PConfig {
  baseUrl?: string;
  apiKey?: string;
  api?: string;
  headers?: Record<string, string>;
  autoDiscover?: boolean;
  models?: PModel[];
  compat?: PCompat;
}

interface PData {
  providers?: Record<string, PConfig>;
}

interface AgentSettings {
  defaultThinkingLevel?: string;
  enabledModels?: string[];
  [key: string]: any;
}

interface DiscoveredModel {
  id: string;
  name?: string;
  reasoning: boolean;
  thinkingLevelMap?: ThinkingLevelMap;
  reasoningLevels?: string[];
  input: string[];
  contextWindow: number;
  maxTokens: number;
  limitSource: "detected" | "inferred" | "default";
  tier?: string;
  category?: string;
  ownedBy?: string;
  pricing?: { input: number; output: number; cacheRead?: number; cacheWrite?: number }; // per million tokens
}

interface AutoDiscoveryState {
  models: DiscoveredModel[];
  endpoint?: string;
  lastRefresh: "startup" | "refreshModels" | "command" | "ui" | "-";
  error?: string;
  checkedAt?: number;
}

interface DiscoveryResult {
  endpoint: string;
  models: DiscoveredModel[];
}

interface ProviderHealth {
  discovery?: { ok: boolean; endpoint?: string; message: string; checkedAt: number };
  chat?: { ok: boolean; endpoint?: string; model?: string; message: string; checkedAt: number };
}

const autoDiscoveryStates = new Map<string, AutoDiscoveryState>();
/** Marks synthesized in-memory auto-discovered rows (without mutating models.json). */
const autoOnlyModels = new WeakSet<PModel>();

const THINKING_EXTRA_STATUS_KEY = "thinking-extra";
const THINKING_EXTRA_ENTRY_TYPE = "setup-custom-providers:thinking-extra";
const BUILTIN_THINKING_SET = new Set(["off", "none", "disabled", "minimal", "low", "medium", "high", "xhigh", "max"]);

interface ThinkingExtraState {
  provider: string;
  modelId: string;
  effort: string;
}

let activeThinkingExtra: ThinkingExtraState | undefined;

// Types imported from official pi packages:
// - TUI, KeybindingsManager from @mariozechner/pi-tui
// - Theme, ExtensionAPI, ExtensionContext from @mariozechner/pi-coding-agent

type MainLoopResult = "continue" | "save" | "discard";

type ModelManagerResult =
  | { action: "back" }
  | { action: "add" }
  | { action: "discover" }
  | { action: "help" }
  | { action: "test"; index: number }
  | { action: "edit"; index: number }
  | { action: "remove"; indexes: number[] }
  | { action: "toggleReasoning"; indexes: number[] }
  | { action: "toggleImage"; indexes: number[] }
  | { action: "autoFillLimits"; indexes: number[] }
  | { action: "updateLimitsFromApi"; indexes: number[] }
  | { action: "setReasoningLevel"; indexes: number[] }
  | { action: "batchContextWindow"; indexes: number[] }
  | { action: "duplicate"; index: number };

type ModelDetailResult =
  | { action: "back" }
  | { action: "remove" }
  | { action: "test" }
  | { action: "toggleReasoning" }
  | { action: "toggleImage" }
  | { action: "autoFillLimits" }
  | { action: "setReasoningLevel" }
  | { action: "editCost" }
  | { action: "editThinkingMap" }
  | { action: "editField"; field: "id" | "name" | "input" | "contextWindow" | "maxTokens" };

const providerHealth = new Map<string, ProviderHealth>();

function healthFor(providerName: string): ProviderHealth {
  const health = providerHealth.get(providerName) ?? {};
  providerHealth.set(providerName, health);
  return health;
}

// ═══════════════════════════════════════════════════════════════
//  Data Helpers
// ═══════════════════════════════════════════════════════════════

let _loadParseError: string | undefined;

function load(): PData {
  _loadParseError = undefined;
  try {
    if (!existsSync(MODELS_JSON)) return { providers: {} };
    return JSON.parse(readFileSync(MODELS_JSON, "utf-8")) as PData;
  } catch (err) {
    _loadParseError = err instanceof Error ? err.message : String(err);
    return { providers: {} };
  }
}

function save(data: PData): void {
  // Deep-clone before mutating so the in-memory `data` object stays clean.
  const serializable = JSON.parse(JSON.stringify(data)) as PData;

  // Ensure all providers with models (or autoDiscover) have an apiKey before saving.
  // Pi validates models.json at startup and requires apiKey for custom providers.
  // Local servers don't need auth, so we inject a placeholder key.
  for (const cfg of Object.values(serializable.providers ?? {})) {
    if (!cfg.apiKey && ((cfg.models?.length ?? 0) > 0 || cfg.autoDiscover)) {
      cfg.apiKey = "no-key";
    }
  }

  try {
    if (existsSync(MODELS_JSON)) copyFileSync(MODELS_JSON, MODELS_JSON_BAK);
  } catch {
    // Best-effort backup only; do not block saving if backup fails.
  }
  const tmpPath = MODELS_JSON + ".tmp";
  writeFileSync(tmpPath, JSON.stringify(serializable, null, 2));
  renameSync(tmpPath, MODELS_JSON);
  try { chmodSync(MODELS_JSON, 0o600); } catch {}
}

function loadSettings(): AgentSettings {
  try {
    if (!existsSync(SETTINGS_JSON)) return {};
    return JSON.parse(readFileSync(SETTINGS_JSON, "utf-8")) as AgentSettings;
  } catch {
    return {};
  }
}

function saveSettings(settings: AgentSettings): void {
  try {
    if (existsSync(SETTINGS_JSON)) copyFileSync(SETTINGS_JSON, SETTINGS_JSON_BAK);
  } catch {
    // Best-effort backup only.
  }
  writeFileSync(SETTINGS_JSON, JSON.stringify(settings, null, 2));
  try { chmodSync(SETTINGS_JSON, 0o600); } catch {}
}

function loadModelsJson(path: string): PData {
  try {
    if (!existsSync(path)) return { providers: {} };
    return JSON.parse(readFileSync(path, "utf-8")) as PData;
  } catch {
    return { providers: {} };
  }
}

const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
const THINKING_LEVEL_ALIASES: Record<string, string> = { "minimum": "minimal" };
const THINKING_SUFFIXES = new Set([...THINKING_LEVELS, ...Object.keys(THINKING_LEVEL_ALIASES)]);

function isValidThinkingLevel(level: string | undefined): boolean {
  return level !== undefined && (THINKING_LEVELS as readonly string[]).includes(level);
}

function normalizeThinkingLevel(level: string | undefined): string | undefined {
  if (!level) return undefined;
  const lower = level.toLowerCase();
  const resolved = THINKING_LEVEL_ALIASES[lower] ?? lower;
  return (THINKING_LEVELS as readonly string[]).includes(resolved) ? resolved : undefined;
}

/**
 * Parse an enabledModels entry like "provider/modelId:thinkingLevel".
 *
 * Only strips the suffix after the LAST colon if it exactly matches a known
 * thinking level.  Ollama-style model IDs with colons (e.g. "qwen3:4b") are
 * safe because tag suffixes like "4b", "latest", "q4_0" are not thinking
 * levels.  However, if a model tag happens to be an exact thinking level name
 * (e.g. "qwen3:low"), it will be incorrectly stripped — avoid such model IDs
 * or rename them.
 *
 * baseKey is lowercased for case-insensitive matching.
 */
function parseEnabledModelEntry(entry: string): { provider: string; modelId: string; baseKey: string } | undefined {
  const slash = entry.indexOf("/");
  if (slash <= 0) return undefined;

  const provider = entry.slice(0, slash);
  let modelId = entry.slice(slash + 1);
  const colon = modelId.lastIndexOf(":");
  if (colon > 0) {
    const suffix = modelId.slice(colon + 1).toLowerCase();
    if (THINKING_SUFFIXES.has(suffix)) modelId = modelId.slice(0, colon);
  }

  if (!modelId) return undefined;

  const baseKey = `${provider}/${modelId}`.toLowerCase();
  return { provider, modelId, baseKey };
}

function syncEnabledModels(data: PData): { added: number; removed: number; defaultChanged: boolean } {
  const settings = loadSettings();
  const currentProviders = data.providers ?? {};
  // Only manage providers we currently know about. Entries for removed providers
  // stay in enabledModels (harmless — pi ignores unknown provider/model combos).
  const managedProviders = new Set(Object.keys(currentProviders));
  const validBaseKeys = new Set<string>();
  const thinking = settings.defaultThinkingLevel ?? "high";
  const enabled = new Set(settings.enabledModels ?? []);
  let added = 0;
  let removed = 0;
  let defaultChanged = false;
  let firstCurrentModel: { provider: string; id: string } | undefined;

  // Build reverse index: baseKey → Set<entry> for O(1) stale-entry removal
  const baseKeyToEntries = new Map<string, Set<string>>();
  for (const existing of enabled) {
    const parsed = parseEnabledModelEntry(existing);
    if (!parsed) continue;
    let set = baseKeyToEntries.get(parsed.baseKey);
    if (!set) { set = new Set(); baseKeyToEntries.set(parsed.baseKey, set); }
    set.add(existing);
  }

  for (const [provider, cfg] of Object.entries(currentProviders)) {
    if (cfg.autoDiscover) {
      const wildcardBaseKey = `${provider}/**`.toLowerCase();
      validBaseKeys.add(wildcardBaseKey);

      const staleWildcard = baseKeyToEntries.get(wildcardBaseKey);
      if (staleWildcard) {
        for (const stale of staleWildcard) enabled.delete(stale);
        baseKeyToEntries.delete(wildcardBaseKey);
      }

      const wildcardEntry = `${provider}/**:${thinking}`;
      if (!enabled.has(wildcardEntry)) {
        enabled.add(wildcardEntry);
        added++;
      }

      for (const model of getEffectiveModels(provider, cfg)) {
        const id = model.id?.trim();
        if (!id) continue;
        firstCurrentModel ??= { provider, id };
        const baseKey = `${provider}/${id}`.toLowerCase();
        validBaseKeys.add(baseKey);
      }

      // Also keep per-model entries only if an override sets an explicit defaultReasoningLevel
      for (const model of cfg.models ?? []) {
        const id = model.id?.trim();
        if (!id) continue;
        const validLevel = normalizeThinkingLevel(model.defaultReasoningLevel);
        if (model.reasoning && validLevel && validLevel !== thinking) {
          const baseKey = `${provider}/${id}`.toLowerCase();
          const staleEntries = baseKeyToEntries.get(baseKey);
          if (staleEntries) {
            for (const stale of staleEntries) enabled.delete(stale);
            baseKeyToEntries.delete(baseKey);
          }
          const entry = `${provider}/${id}:${validLevel}`;
          if (!enabled.has(entry)) {
            enabled.add(entry);
            added++;
          }
        }
      }
      continue;
    }

    for (const model of cfg.models ?? []) {
      const id = model.id?.trim();
      if (!id) continue;
      firstCurrentModel ??= { provider, id };
      const baseKey = `${provider}/${id}`.toLowerCase();
      validBaseKeys.add(baseKey);

      // Remove any stale entry for this model (old level suffix) before adding current
      const staleEntries = baseKeyToEntries.get(baseKey);
      if (staleEntries) {
        for (const stale of staleEntries) enabled.delete(stale);
        baseKeyToEntries.delete(baseKey);
      }

      const validLevel = normalizeThinkingLevel(model.defaultReasoningLevel);
      const level = model.reasoning ? (validLevel ?? thinking) : undefined;
      const entry = `${provider}/${id}${level ? `:${level}` : ""}`;
      const isNew = !enabled.has(entry);
      enabled.add(entry);
      if (isNew) added++;
    }
  }

  // Prune entries whose provider we manage but whose model no longer exists
  for (const entry of [...enabled]) {
    const parsed = parseEnabledModelEntry(entry);
    if (!parsed) continue;
    if (!managedProviders.has(parsed.provider)) continue;
    const provCfg = currentProviders[parsed.provider];
    if (provCfg?.autoDiscover) {
      if (parsed.modelId === "**") continue;
      const override = (provCfg.models ?? []).find((m) => m.id?.trim().toLowerCase() === parsed.modelId.toLowerCase());
      const overrideLevel = override?.reasoning ? normalizeThinkingLevel(override.defaultReasoningLevel) : undefined;
      if (overrideLevel && overrideLevel !== thinking && entry === `${parsed.provider}/${override!.id.trim()}:${overrideLevel}`) {
        continue;
      }
      enabled.delete(entry);
      removed++;
      continue;
    }
    if (!validBaseKeys.has(parsed.baseKey)) {
      enabled.delete(entry);
      removed++;
    }
  }

  const defaultProvider = typeof settings.defaultProvider === "string" ? settings.defaultProvider : undefined;
  const defaultModel = typeof settings.defaultModel === "string" ? settings.defaultModel : undefined;
  const defaultProvCfg = defaultProvider ? currentProviders[defaultProvider] : undefined;
  const defaultProvUnfetchedAuto = Boolean(defaultProvCfg?.autoDiscover && getEffectiveModels(defaultProvider!, defaultProvCfg).length === 0);
  if (
    defaultProvider &&
    managedProviders.has(defaultProvider) &&
    !defaultProvUnfetchedAuto &&
    !validBaseKeys.has(`${defaultProvider}/${defaultModel ?? ""}`.toLowerCase())
  ) {
    if (firstCurrentModel) {
      settings.defaultProvider = firstCurrentModel.provider;
      settings.defaultModel = firstCurrentModel.id;
    } else {
      delete settings.defaultProvider;
      delete settings.defaultModel;
    }
    defaultChanged = true;
  }

  if (added > 0 || removed > 0 || defaultChanged) {
    settings.enabledModels = [...enabled];
    saveSettings(settings);
  }

  return { added, removed, defaultChanged };
}

function loadAuthKey(providerName?: string): string | undefined {
  if (!providerName) return undefined;
  try {
    if (!existsSync(AUTH_JSON)) return undefined;
    const auth = JSON.parse(readFileSync(AUTH_JSON, "utf-8")) as Record<string, { type?: string; key?: string }>;
    const entry = auth[providerName];
    if (entry?.type === "api_key" && typeof entry.key === "string" && entry.key.trim()) {
      return entry.key.trim();
    }
  } catch {
    // Ignore malformed auth.json
  }
  return undefined;
}

function resolveProviderApiKey(providerName: string | undefined, cfg: PConfig, overrideKey?: string): string | undefined {
  if (overrideKey?.trim()) return overrideKey.trim();
  const fromAuth = loadAuthKey(providerName);
  if (fromAuth) return fromAuth;
  return resolveApiKey(cfg.apiKey);
}

function discoveredToPModel(model: DiscoveredModel, fallbackThinkingLevelMap?: ThinkingLevelMap): PModel {
  const cost = model.pricing
    ? {
        input: model.pricing.input,
        output: model.pricing.output,
        cacheRead: model.pricing.cacheRead ?? 0,
        cacheWrite: model.pricing.cacheWrite ?? 0,
      }
    : { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  const resolvedThinkingMap = model.thinkingLevelMap ?? fallbackThinkingLevelMap;
  return {
    id: model.id.trim(),
    name: model.name || model.id.trim(),
    reasoning: model.reasoning,
    ...(model.reasoning && resolvedThinkingMap ? { thinkingLevelMap: resolvedThinkingMap } : {}),
    input: [...model.input],
    contextWindow: model.contextWindow,
    maxTokens: model.maxTokens,
    limitSource: model.limitSource,
    cost,
  };
}

function getAutoThinkingLevelMap(cfg: PConfig, modelId: string): ThinkingLevelMap | undefined {
  if (isEnowxProvider(cfg)) {
    return enowxModelSupportsMax(modelId) ? getEnowxMaxThinkingLevelMap() : getEnowxThinkingLevelMap();
  }
  if (isCliProxyProvider(cfg)) {
    return getCliProxyThinkingLevelMap();
  }
  return undefined;
}

function mergeAutoDiscoveredModels(providerName: string, cfg: PConfig, discoveredOverride?: DiscoveredModel[]): PModel[] {
  const staticModels = cfg.models ?? [];
  if (!cfg.autoDiscover) return staticModels;

  const discovered = discoveredOverride ?? autoDiscoveryStates.get(providerName)?.models ?? [];
  const staticById = new Map<string, PModel>();
  for (const m of staticModels) {
    if (m.id?.trim()) staticById.set(m.id.trim().toLowerCase(), m);
  }

  const seen = new Set<string>();
  const merged: PModel[] = [];

  for (const d of discovered) {
    const key = d.id.trim().toLowerCase();
    if (!key || seen.has(key)) continue;
    seen.add(key);

    const base = discoveredToPModel(d, getAutoThinkingLevelMap(cfg, d.id));
    const override = staticById.get(key);
    if (!override) {
      autoOnlyModels.add(base);
      merged.push(base);
    } else {
      merged.push({
        ...base,
        ...override,
        id: override.id || base.id,
        name: override.name ?? base.name,
        reasoning: override.reasoning ?? base.reasoning,
        thinkingLevelMap: override.thinkingLevelMap ?? base.thinkingLevelMap,
        input: override.input ?? base.input,
        contextWindow: override.contextWindow ?? base.contextWindow,
        maxTokens: override.maxTokens ?? base.maxTokens,
        cost: override.cost ? { ...base.cost!, ...override.cost } : base.cost,
      });
    }
  }

  // Keep manually configured static models that aren't returned by upstream
  for (const m of staticModels) {
    const key = m.id?.trim().toLowerCase();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    merged.push(m);
  }

  return merged;
}

function getEffectiveModels(providerName: string, cfg: PConfig): PModel[] {
  return mergeAutoDiscoveredModels(providerName, cfg);
}

function buildRegisteredModels(providerName: string, cfg: PConfig): PModel[] {
  const models = getEffectiveModels(providerName, cfg);
  const isEnowx = isEnowxProvider(cfg);
  const isCliProxy = isCliProxyProvider(cfg);
  return models.map((m) => {
    const copy: PModel = {
      ...m,
      cost: m.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      input: m.input ?? ["text"],
      reasoning: m.reasoning ?? false,
      contextWindow: m.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
      maxTokens: m.maxTokens ?? DEFAULT_MAX_TOKENS,
    };
    if ((isEnowx || isCliProxy) && copy.reasoning && !copy.thinkingLevelMap) {
      copy.thinkingLevelMap = getAutoThinkingLevelMap(cfg, copy.id);
    }
    return copy;
  });
}

async function refreshAutoDiscoveredProvider(
  name: string,
  cfg: PConfig,
  source: AutoDiscoveryState["lastRefresh"],
  opts?: { signal?: AbortSignal; apiKey?: string; timeoutMs?: number },
): Promise<AutoDiscoveryState> {
  const prev = autoDiscoveryStates.get(name);
  if (!cfg.baseUrl) {
    const next: AutoDiscoveryState = {
      models: prev?.models ?? [],
      endpoint: prev?.endpoint,
      lastRefresh: source,
      error: "no baseUrl configured",
      checkedAt: Date.now(),
    };
    autoDiscoveryStates.set(name, next);
    return next;
  }

  try {
    const result = await discoverProviderModels(cfg, {
      signal: opts?.signal,
      apiKey: opts?.apiKey,
      timeoutMs: opts?.timeoutMs ?? AUTO_DISCOVERY_TIMEOUT_MS,
      providerName: name,
    });
    const next: AutoDiscoveryState = {
      models: result.models,
      endpoint: result.endpoint,
      lastRefresh: source,
      checkedAt: Date.now(),
    };
    autoDiscoveryStates.set(name, next);
    healthFor(name).discovery = {
      ok: true,
      endpoint: result.endpoint,
      message: `${result.models.length} model(s) auto-discovered`,
      checkedAt: Date.now(),
    };
    return next;
  } catch (err) {
    const message = (err instanceof Error ? err.message : String(err)).slice(0, 180);
    const next: AutoDiscoveryState = {
      models: prev?.models ?? [],
      endpoint: prev?.endpoint,
      lastRefresh: source,
      error: message,
      checkedAt: Date.now(),
    };
    autoDiscoveryStates.set(name, next);
    healthFor(name).discovery = {
      ok: false,
      message,
      checkedAt: Date.now(),
    };
    return next;
  }
}

async function refreshAllAutoDiscoveredProviders(
  data: PData,
  source: AutoDiscoveryState["lastRefresh"],
  opts?: { signal?: AbortSignal; providerFilter?: string },
): Promise<Array<{ name: string; state: AutoDiscoveryState; liveCount: number }>> {
  const entries = Object.entries(data.providers ?? {}).filter(([name, cfg]) => {
    if (opts?.providerFilter && name !== opts.providerFilter) return false;
    return Boolean(cfg.baseUrl && (cfg.autoDiscover || opts?.providerFilter === name));
  });

  return Promise.all(
    entries.map(async ([name, cfg]) => {
      const state = await refreshAutoDiscoveredProvider(name, cfg, source, { signal: opts?.signal });
      return { name, state, liveCount: getEffectiveModels(name, cfg).length };
    }),
  );
}

function formatAutoDiscoveryStatus(data: PData): string {
  const entries = Object.entries(data.providers ?? {});
  if (entries.length === 0) return "No custom providers configured.";
  return entries
    .map(([name, cfg]) => {
      const staticCount = cfg.models?.length ?? 0;
      if (!cfg.autoDiscover) {
        return `${name}: static (${staticCount} model${staticCount !== 1 ? "s" : ""})`;
      }
      const state = autoDiscoveryStates.get(name);
      const liveCount = getEffectiveModels(name, cfg).length;
      if (state?.error) {
        return `${name}: auto-discover (${liveCount} live, ${staticCount} override${staticCount !== 1 ? "s" : ""}, last error: ${state.error})`;
      }
      return `${name}: auto-discover (${liveCount} live, ${state?.models.length ?? 0} from API, ${staticCount} override${staticCount !== 1 ? "s" : ""})`;
    })
    .join("\n");
}

function registerConfiguredProviders(data: PData): void {
  if (!activePi) return;
  const providers = data.providers ?? {};
  const names = new Set(Object.keys(providers));

  // Collect names to remove first — don't mutate Set while iterating
  const toRemove: string[] = [];
  for (const name of dynamicallyRegisteredProviders) {
    if (!names.has(name)) toRemove.push(name);
  }
  for (const name of toRemove) {
    try { activePi!.unregisterProvider(name); } catch {}
    dynamicallyRegisteredProviders.delete(name);
    autoDiscoveryStates.delete(name);
  }

  for (const [name, cfg] of Object.entries(providers)) {
    const { autoDiscover, ...cleanCfg } = cfg;
    const regCfg: Record<string, any> = {
      ...cleanCfg,
      models: buildRegisteredModels(name, cfg),
    };

    // Pi requires "apiKey" or "oauth" when registering providers with models.
    // Local servers (llama.cpp, Ollama, LM Studio, etc.) don't need auth,
    // so inject a dummy key to satisfy the validation.
    if (!regCfg.apiKey && (regCfg.models.length > 0 || autoDiscover)) {
      regCfg.apiKey = "no-key-required";
    }

    if (autoDiscover && cfg.baseUrl) {
      regCfg.refreshModels = async (context?: { signal?: AbortSignal; allowNetwork?: boolean; credential?: { type?: string; key?: string } }) => {
        if (context?.allowNetwork === false) {
          return buildRegisteredModels(name, cfg);
        }
        await refreshAutoDiscoveredProvider(name, cfg, "refreshModels", {
          signal: context?.signal,
          apiKey: context?.credential?.key,
        });
        return buildRegisteredModels(name, cfg);
      };
    }

    activePi.registerProvider(name, regCfg as any);
    dynamicallyRegisteredProviders.add(name);
  }
}

function apiFmt(api: string): string {
  const m: Record<string, string> = {
    "openai-completions": "OpenAI Chat Completions",
    "openai-responses": "OpenAI Responses",
    "anthropic-messages": "Anthropic Messages",
    "google-generative-ai": "Google Generative AI",
    "mistral-conversations": "Mistral Conversations",
    "bedrock-converse-stream": "AWS Bedrock Stream",
  };
  return m[api] ?? api;
}

function inferApiFromBaseUrl(baseUrl?: string): string {
  const url = (baseUrl ?? "").toLowerCase();
  if (url.includes("anthropic") || url.includes("claude")) return "anthropic-messages";
  if (url.includes("google") || url.includes("generativelanguage") || url.includes("gemini")) return "google-generative-ai";
  if (url.includes("mistral")) return "mistral-conversations";
  if (url.includes("bedrock") || url.includes("amazonaws")) return "bedrock-converse-stream";
  if (url.includes("/responses")) return "openai-responses";
  return "openai-completions";
}

function cleanSecretInput(raw: string): string {
  let value = raw.trim();
  value = value.replace(/^export\s+/i, "").trim();

  const assignment = value.match(/^[A-Za-z_][A-Za-z0-9_]*\s*=\s*([\s\S]+)$/);
  if (assignment) value = assignment[1]!.trim();

  let quoted = value.match(/^(["'`])([\s\S]*)\1;?$/);
  if (quoted) value = quoted[2]!.trim();

  value = value.replace(/^Authorization\s*:\s*/i, "").trim();
  value = value.replace(/^Bearer\s+/i, "").trim();

  quoted = value.match(/^(["'`])([\s\S]*)\1;?$/);
  if (quoted) value = quoted[2]!.trim();

  return value.replace(/;$/, "").trim();
}

function mFmt(m: PModel): string {
  const icon = m.input?.includes("image") ? "[IMG] " : "";
  const brain = m.reasoning ? "[R] " : "";
  return `${icon}${brain}${m.name ?? m.id}  (ctx ${m.contextWindow ?? "-"})`;
}

const DUMMY_API_KEYS = new Set(["no-key", "no-key-required", "sk-no-key-required", "dummy", "none", "local"]);

function resolveApiKey(apiKey?: string): string | undefined {
  if (!apiKey) return undefined;
  const key = apiKey.trim();
  if (!key) return undefined;

  // Dummy keys used for local providers that don't need auth — don't send as Bearer token
  if (DUMMY_API_KEYS.has(key.toLowerCase())) return undefined;

  // pi provider configs may use "!command" API keys, e.g. reading
  // ~/.codex/auth.json. Resolve the same shape for our discovery/chat tests;
  // otherwise the test sends the literal command as Bearer token and gets 401.
  if (key.startsWith("!")) {
    const cmd = key.slice(1);
    // Only allow simple command patterns — allowlist approach.
    // This prevents command injection if models.json is tampered with.
    if (!/^[a-zA-Z0-9\/\.\-_ ]+$/.test(cmd)) return undefined;
    try {
      return execSync(cmd, {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "ignore"],
        timeout: 5000,
      }).trim() || undefined;
    } catch {
      return undefined;
    }
  }

  if (key.startsWith("$")) {
    const braced = key.match(/^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$/);
    const envName = braced ? braced[1]! : key.slice(1);
    const envVal = process.env[envName];
    return envVal || undefined;
  }

  // If key looks like an env var name (ALL_CAPS_UNDERSCORES), treat as env ref
  // and return undefined when unset — never send literal env var names as tokens.
  if (/^[A-Z][A-Z0-9_]{2,}$/.test(key)) {
    return process.env[key] || undefined;
  }

  return process.env[key] || key;
}

function sanitizeOverlayInputChunk(chunk: string, pendingRef: { value: string }): string {
  const source = pendingRef.value + chunk;
  pendingRef.value = "";

  let out = "";

  for (let i = 0; i < source.length; i++) {
    const ch = source[i]!;
    const code = ch.charCodeAt(0);

    // Strip ANSI/terminal escape sequences, including bracketed paste
    // wrappers: ESC[200~ ... ESC[201~. If a sequence is split across
    // handleInput() calls, buffer it until the next chunk arrives.
    if (ch === "\x1b") {
      if (i + 1 >= source.length) {
        pendingRef.value = source.slice(i);
        break;
      }

      const next = source[i + 1]!;

      // CSI: ESC [ ... final-byte
      if (next === "[") {
        let j = i + 2;
        while (j < source.length) {
          const final = source.charCodeAt(j);
          if (final >= 0x40 && final <= 0x7e) break;
          j++;
        }
        if (j >= source.length) {
          pendingRef.value = source.slice(i);
          break;
        }
        i = j;
        continue;
      }

      // OSC: ESC ] ... BEL/ST
      if (next === "]") {
        let j = i + 2;
        let closed = false;
        while (j < source.length) {
          if (source[j] === "\x07") { closed = true; break; }
          if (source[j] === "\x1b" && source[j + 1] === "\\") { j++; closed = true; break; }
          j++;
        }
        if (!closed) {
          pendingRef.value = source.slice(i);
          break;
        }
        i = j;
        continue;
      }

      // DCS/PM/APC: ESC P/^/_ ... ST
      if (next === "P" || next === "^" || next === "_") {
        let j = i + 2;
        let closed = false;
        while (j < source.length) {
          if (source[j] === "\x1b" && source[j + 1] === "\\") { j++; closed = true; break; }
          j++;
        }
        if (!closed) {
          pendingRef.value = source.slice(i);
          break;
        }
        i = j;
        continue;
      }

      // Other 2-byte ESC sequence.
      i++;
      continue;
    }

    // Single-line inputs should not keep control chars from pasted text.
    if (code <= 0x1f || code === 0x7f || (code >= 0x80 && code <= 0x9f)) continue;

    out += ch;
  }

  // Extra guard for terminals that leak bracketed-paste markers as text.
  return out
    .replace(/^\[?200~/, "")
    .replace(/\[?201~$/, "");
}

function buildModelEndpointCandidates(baseUrl?: string, api?: string): string[] {
  if (!baseUrl) return [];
  const trimmed = baseUrl.replace(/\/+$/, "");

  // Anthropic has no model listing endpoint
  if (api === "anthropic-messages") return [];

  // Google uses /v1beta/models
  if (api === "google-generative-ai") {
    if (trimmed.includes("/v1beta")) {
      return [`${trimmed}/models`];
    }
    return [`${trimmed}/v1beta/models`];
  }

  const candidates = new Set<string>();
  if (trimmed.match(/\/v\d+$/)) {
    candidates.add(`${trimmed}/models`);
    candidates.add(trimmed.replace(/\/v\d+$/, "/models"));
  } else {
    candidates.add(`${trimmed}/v1/models`);
    candidates.add(`${trimmed}/models`);
  }
  return [...candidates];
}

function pickNumber(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = parseInt(value, 10);
      if (!Number.isNaN(parsed)) return parsed;
    }
  }
  return undefined;
}

function pickBoolean(...values: unknown[]): boolean {
  for (const value of values) {
    if (typeof value === "boolean") return value;
    if (typeof value === "string") {
      const v = value.trim().toLowerCase();
      if (["true", "yes", "1", "enabled", "supported"].includes(v)) return true;
      if (["false", "no", "0", "disabled", "unsupported"].includes(v)) return false;
    }
  }
  return false;
}

const DEFAULT_CONTEXT_WINDOW = 128000;
const DEFAULT_MAX_TOKENS = 16384;

const MODEL_LIMIT_HINTS: Array<{ match: RegExp; contextWindow: number; maxTokens: number }> = [
  // Claude — newer models first
  { match: /claude-(?:opus-?4\.[5-9]|opus-?5|sonnet-?4\.[5-9]|sonnet-?5)/i, contextWindow: 200000, maxTokens: 64000 },
  { match: /claude-(?:3[.-]5|3[.-]7|sonnet-?4|opus-?4)/i, contextWindow: 200000, maxTokens: 32000 },
  { match: /claude/i, contextWindow: 200000, maxTokens: 8192 },
  // GPT-5.x series
  { match: /gpt-5\.[3-9]|gpt-5\.1\d/i, contextWindow: 1050000, maxTokens: 128000 },
  { match: /gpt-5/i, contextWindow: 1050000, maxTokens: 64000 },
  { match: /gpt-4\.1|gpt-4o|\bo3\b|\bo4-mini\b/i, contextWindow: 128000, maxTokens: 16384 },
  // Gemini — 3.x first, then 2.5, then older
  { match: /gemini-3/i, contextWindow: 1000000, maxTokens: 65536 },
  { match: /gemini-2\.5/i, contextWindow: 1000000, maxTokens: 65536 },
  { match: /gemini-2|gemini-1\.5|gemini.*pro/i, contextWindow: 1000000, maxTokens: 8192 },
  { match: /gemini/i, contextWindow: 1000000, maxTokens: 65536 },
  // Others
  { match: /qwen3|qwen-3|qwen.*coder/i, contextWindow: 128000, maxTokens: 32768 },
  { match: /deepseek-r1|deepseek-reasoner|deepseek-v3/i, contextWindow: 128000, maxTokens: 32768 },
  { match: /deepseek/i, contextWindow: 128000, maxTokens: 8192 },
  { match: /llama-?3\.[123]|llama-?4/i, contextWindow: 128000, maxTokens: 8192 },
  { match: /mistral-large|codestral/i, contextWindow: 128000, maxTokens: 8192 },
];

function inferModelLimits(modelId: string, modelName?: string): { contextWindow: number; maxTokens: number } | undefined {
  const text = `${modelId} ${modelName ?? ""}`;
  return MODEL_LIMIT_HINTS.find((hint) => hint.match.test(text));
}

function getModelLimitSource(model: PModel): "detected" | "inferred" | "default" | "manual" {
  return model.limitSource ?? "manual";
}

function autoFillModelLimits(model: PModel): boolean {
  // Keep API-provided limits authoritative. Auto-fill is for missing/manual/default values.
  if (model.limitSource === "detected") return false;
  const inferred = inferModelLimits(model.id, model.name);
  const next = inferred ?? { contextWindow: DEFAULT_CONTEXT_WINDOW, maxTokens: DEFAULT_MAX_TOKENS };
  const source = inferred ? "inferred" : "default";
  const changed = model.contextWindow !== next.contextWindow || model.maxTokens !== next.maxTokens || model.limitSource !== source;
  model.contextWindow = next.contextWindow;
  model.maxTokens = next.maxTokens;
  model.limitSource = source;
  return changed;
}

function pickPositiveNumber(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value) && value > 0) return value;
    if (typeof value === "string" && value.trim()) {
      const parsed = Number(value);
      if (Number.isFinite(parsed) && parsed > 0) return parsed;
    }
  }
  return undefined;
}

function parsePricingPerMillion(value: unknown): number | undefined {
  const perToken = pickPositiveNumber(value);
  return perToken === undefined ? undefined : Number((perToken * 1_000_000).toFixed(6));
}

function extractRawReasoningLevels(raw: Record<string, any>): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  const pushEffort = (item: unknown) => {
    let effort: string | undefined;
    if (typeof item === "string" && item.trim()) {
      effort = item.trim();
    } else if (item && typeof item === "object" && typeof (item as Record<string, unknown>).effort === "string") {
      const val = ((item as Record<string, unknown>).effort as string).trim();
      if (val) effort = val;
    }
    if (!effort) return;
    const lower = effort.toLowerCase();
    if (!seen.has(lower)) {
      seen.add(lower);
      out.push(effort);
    }
  };

  if (Array.isArray(raw.reasoning_levels)) {
    for (const item of raw.reasoning_levels) pushEffort(item);
  }
  if (Array.isArray(raw.supported_reasoning_levels)) {
    for (const item of raw.supported_reasoning_levels) pushEffort(item);
  }
  if (Array.isArray(raw.reasoning?.supported_efforts)) {
    for (const item of raw.reasoning.supported_efforts) pushEffort(item);
  }

  return out;
}

function parseThinkingLevelMap(raw: Record<string, any>, rawLevels?: string[]): ThinkingLevelMap | undefined {
  const candidates = rawLevels ?? extractRawReasoningLevels(raw);
  if (candidates.length === 0) return undefined;

  const byLower = new Map<string, string>();
  for (const effort of candidates) {
    const lower = effort.toLowerCase();
    if (!byLower.has(lower)) byLower.set(lower, effort);
  }

  const map: ThinkingLevelMap = {};

  // Off level: map to upstream "none"/"off"/"disabled", or null to hide when unsupported
  const offValue = byLower.get("none") ?? byLower.get("off") ?? byLower.get("disabled");
  map.off = offValue ?? null;

  // Standard Pi levels (minimal/low/medium/high): leave omitted when exact match, map if case differs, null when unsupported
  for (const level of ["minimal", "low", "medium", "high"] as const) {
    const matched = byLower.get(level);
    if (!matched) {
      map[level] = null;
    } else if (matched !== level) {
      map[level] = matched;
    }
  }

  // Opt-in Pi levels (xhigh/max): only include when upstream explicitly advertises them
  const xhigh = byLower.get("xhigh");
  if (xhigh) map.xhigh = xhigh;
  const max = byLower.get("max");
  if (max) map.max = max;

  return Object.keys(map).length > 0 ? map : undefined;
}

function parseReasoningCapability(raw: Record<string, any>, thinkingLevelMap?: ThinkingLevelMap): boolean {
  if (
    pickBoolean(
      raw.reasoning,
      raw.supports_reasoning,
      raw.supports_reasoning_effort,
      raw.supportsReasoning,
      raw.supportsReasoningEffort,
      raw.capabilities?.reasoning,
      raw.features?.reasoning,
    )
  ) {
    return true;
  }
  const reasoningObj = raw.reasoning;
  if (reasoningObj && typeof reasoningObj === "object" && !Array.isArray(reasoningObj)) {
    const recognised = ["mandatory", "default_enabled", "supported", "default", "enabled", "supported_efforts", "default_effort"];
    if (recognised.some((k) => reasoningObj[k] !== undefined)) return true;
  }
  if (thinkingLevelMap) {
    const nonOffSupported = (["minimal", "low", "medium", "high"] as const).some((l) => thinkingLevelMap[l] !== null) ||
      thinkingLevelMap.xhigh !== undefined ||
      thinkingLevelMap.max !== undefined;
    if (nonOffSupported) return true;
  }
  return false;
}

function parseDiscoveredModel(raw: Record<string, any>): DiscoveredModel | undefined {
  const id = String(raw.id ?? raw.name ?? "").trim();
  if (!id) return undefined;

  const archModality = typeof raw.architecture?.modality === "string"
    ? raw.architecture.modality.split("->")[0]!.split(/[+,]/)
    : [];

  const modalities = [
    ...(Array.isArray(raw.input_modalities) ? raw.input_modalities : []),
    ...(Array.isArray(raw.architecture?.input_modalities) ? raw.architecture.input_modalities : []),
    ...archModality,
    ...(Array.isArray(raw.modalities) ? raw.modalities : []),
    ...(Array.isArray(raw.modalities?.input) ? raw.modalities.input : []),
    ...(Array.isArray(raw.input) ? raw.input : []),
    ...(Array.isArray(raw.inputTypes) ? raw.inputTypes : []),
    ...(Array.isArray(raw.input_types) ? raw.input_types : []),
    ...(Array.isArray(raw.capabilities?.input) ? raw.capabilities.input : []),
  ]
    .map((v) => String(v).toLowerCase());

  const supportsImage =
    modalities.some((v) => v.includes("image") || v.includes("vision")) ||
    pickBoolean(
      raw.supports_image,
      raw.supportsImage,
      raw.supports_vision,
      raw.supportsVision,
      raw.vision,
      raw.capabilities?.vision,
      raw.capabilities?.image,
    );

  const reasoningLevels = extractRawReasoningLevels(raw);
  const thinkingLevelMap = parseThinkingLevelMap(raw, reasoningLevels);
  const reasoning = parseReasoningCapability(raw, thinkingLevelMap);

  const name = String(raw.name ?? raw.display_name ?? id).trim() || id;
  const detectedContextWindow = pickPositiveNumber(
    raw.context_window,
    raw.contextWindow,
    raw.context_length,
    raw.max_context_window,
    raw.maxContextWindow,
    raw.max_context_length,
    raw.maxContextLength,
    raw.max_input_tokens,
    raw.maxInputTokens,
    raw.capabilities?.context_window,
    raw.capabilities?.contextWindow,
    raw.meta?.n_ctx_train, // llama.cpp: training context window from /v1/models
  );

  const detectedMaxTokens = pickPositiveNumber(
    raw.max_output_tokens,
    raw.maxOutputTokens,
    raw.max_completion_tokens,
    raw.maxCompletionTokens,
    raw.top_provider?.max_completion_tokens,
    raw.max_tokens,
    raw.maxTokens,
    raw.capabilities?.max_output_tokens,
    raw.capabilities?.maxOutputTokens,
  );

  // OpenRouter / OpenAI-compatible pricing: per-token string/number → per-million-token number
  let pricing: DiscoveredModel["pricing"];
  if (raw.pricing && typeof raw.pricing === "object") {
    const input = parsePricingPerMillion(raw.pricing.prompt);
    const output = parsePricingPerMillion(raw.pricing.completion);
    const cacheRead = parsePricingPerMillion(raw.pricing.input_cache_read);
    const cacheWrite = parsePricingPerMillion(raw.pricing.input_cache_write);
    if (input !== undefined || output !== undefined || cacheRead !== undefined || cacheWrite !== undefined) {
      pricing = {
        input: input ?? 0,
        output: output ?? 0,
        ...(cacheRead !== undefined ? { cacheRead } : {}),
        ...(cacheWrite !== undefined ? { cacheWrite } : {}),
      };
    }
  }

  const inferred = inferModelLimits(id, name);
  const limitSource = detectedContextWindow || detectedMaxTokens ? "detected" : inferred ? "inferred" : "default";
  const contextWindow = detectedContextWindow ?? inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
  const maxTokens = detectedMaxTokens ?? inferred?.maxTokens ?? DEFAULT_MAX_TOKENS;

  return {
    id,
    name,
    reasoning,
    ...(thinkingLevelMap ? { thinkingLevelMap } : {}),
    ...(reasoningLevels.length > 0 ? { reasoningLevels } : {}),
    input: supportsImage ? ["text", "image"] : ["text"],
    contextWindow,
    maxTokens,
    limitSource,
    tier: raw.tier ? String(raw.tier) : undefined,
    category: raw.category ? String(raw.category).toLowerCase() : undefined,
    ownedBy: raw.owned_by ? String(raw.owned_by) : undefined,
    pricing,
  };
}

function isOpenRouterProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return url.includes("openrouter.ai");
}

function isOllamaProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return url.includes("localhost:11434") || url.includes("127.0.0.1:11434") || url.includes("ollama");
}

/**
 * Detect if an Ollama provider is pointing to Ollama Cloud (ollama.com)
 * vs a local Ollama instance (localhost:11434).
 */
function isOllamaCloudProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return (url.includes("ollama.com") || url.includes("api.ollama.com")) && !url.includes("localhost") && !url.includes("127.0.0.1");
}

type OllamaCloudTier = "free" | "pro" | "unknown" | "error";

/**
 * Probe Ollama Cloud models to determine which ones are available on the
 * current account tier (free vs pro/subscription).
 *
 * Sends a minimal chat completion request (max_tokens=1) to each model.
 * If the response contains "subscription", the model requires a paid plan.
 */
async function probeOllamaCloudTiers(
  cfg: PConfig,
  modelIds: string[],
  opts?: { concurrency?: number; timeoutMs?: number },
): Promise<Map<string, OllamaCloudTier>> {
  const tiers = new Map<string, OllamaCloudTier>();
  const apiKey = resolveApiKey(cfg.apiKey);
  if (!apiKey) {
    // No API key → can't probe, mark all unknown
    for (const id of modelIds) tiers.set(id, "unknown");
    return tiers;
  }

  const baseUrl = (cfg.baseUrl ?? "https://ollama.com/v1").replace(/\/+$/, "");
  const endpoint = baseUrl.endsWith("/v1")
    ? `${baseUrl}/chat/completions`
    : `${baseUrl}/v1/chat/completions`;

  const concurrency = opts?.concurrency ?? 8;
  const timeoutMs = opts?.timeoutMs ?? 10000;

  const probeModel = async (modelId: string): Promise<void> => {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
          model: modelId,
          messages: [{ role: "user", content: "hi" }],
          max_tokens: 1,
        }),
        signal: controller.signal,
      });

      if (res.ok) {
        tiers.set(modelId, "free");
        // Consume body to free connection
        await res.text();
        return;
      }

      const body = await res.text();
      if (body.includes("subscription") || body.includes("upgrade")) {
        tiers.set(modelId, "pro");
      } else if (res.status === 401) {
        tiers.set(modelId, "unknown");
      } else {
        tiers.set(modelId, "error");
      }
    } catch {
      tiers.set(modelId, "unknown");
    } finally {
      clearTimeout(timeout);
    }
  };

  // Process in batches
  for (let i = 0; i < modelIds.length; i += concurrency) {
    const batch = modelIds.slice(i, i + concurrency);
    await Promise.allSettled(batch.map(probeModel));
  }

  return tiers;
}

function isLlamaCppProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return url.includes("localhost:8080") || url.includes("127.0.0.1:8080") || url.includes("llamacpp") || url.includes("llama.cpp");
}

function getLlamaCppBaseUrl(cfg: PConfig): string {
  let base = (cfg.baseUrl ?? "http://localhost:8080").replace(/\/+$/, "");
  // Strip known endpoint paths users might accidentally include in baseUrl
  base = base.replace(/\/(v1\/)?(models|completions|chat\/completions|props|slots|health)$/, "");
  // Strip /v1 suffix
  base = base.replace(/\/v1$/, "");
  return base;
}

/**
 * Discover models from a llama.cpp server using /v1/models + /props for rich metadata.
 * llama.cpp exposes:
 *   - /v1/models → data[].meta.n_ctx_train (training context), owned_by: "llamacpp"
 *   - /props → modalities (vision/audio), chat_template_caps, reasoning_format, n_ctx (runtime)
 *   - /slots → per-slot params including reasoning_format and max_tokens
 */
async function discoverLlamaCppModels(cfg: PConfig): Promise<DiscoveryResult | undefined> {
  const base = getLlamaCppBaseUrl(cfg);
  const modelsEndpoint = `${base}/v1/models`;
  const propsEndpoint = `${base}/props`;

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    const apiKey = resolveApiKey(cfg.apiKey);
    if (apiKey && apiKey !== "no-key-required") headers["Authorization"] = `Bearer ${apiKey}`;

    // Fetch /v1/models for model list
    const modelsRes = await fetch(modelsEndpoint, { headers });
    if (!modelsRes.ok) return undefined;
    const modelsJson = (await modelsRes.json()) as {
      data?: Array<Record<string, any>>;
      models?: Array<Record<string, any>>;
    };
    const rawModels = modelsJson.data ?? modelsJson.models ?? [];
    if (rawModels.length === 0) return undefined;

    // Fetch /props for server-level metadata (capabilities, modalities, reasoning)
    let props: Record<string, any> = {};
    try {
      const propsRes = await fetch(propsEndpoint, { headers });
      if (propsRes.ok) props = (await propsRes.json()) as Record<string, any>;
    } catch {
      // /props is optional — older llama.cpp versions may not have it
    }

    // Fetch /slots for active slot params (may have better max_tokens and reasoning_format)
    let slotsParams: Record<string, any> | undefined;
    try {
      if (props.endpoint_slots !== false) {
        const slotsRes = await fetch(`${base}/slots`, { headers });
        if (slotsRes.ok) {
          const slots = (await slotsRes.json()) as Array<Record<string, any>>;
          // Use the first slot with params as reference
          const activeSlot = slots.find((s) => s.params);
          if (activeSlot?.params) slotsParams = activeSlot.params;
        }
      }
    } catch {
      // /slots is optional
    }

    // Extract capabilities from /props
    const modalities = props.modalities as { vision?: boolean; audio?: boolean } | undefined;
    const supportsVision = modalities?.vision === true;
    const chatTemplateCaps = props.chat_template_caps as Record<string, boolean> | undefined;
    const supportsToolCalls = chatTemplateCaps?.supports_tool_calls === true;

    // Detect reasoning support from /props and /slots
    const defaultGenSettings = props.default_generation_settings as Record<string, any> | undefined;
    const propsParams = defaultGenSettings?.params as Record<string, any> | undefined;
    const reasoningFormat = slotsParams?.reasoning_format ?? propsParams?.reasoning_format ?? propsParams?.chat_format;
    const supportsReasoning = reasoningFormat === "deepseek" ||
      reasoningFormat === "thinking" ||
      chatTemplateCaps?.supports_preserve_reasoning === true;

    // Runtime context from /props (may differ from training n_ctx_train)
    const runtimeCtx = pickNumber(defaultGenSettings?.n_ctx);

    const models: DiscoveredModel[] = [];

    for (const raw of rawModels) {
      const id = String(raw.id ?? raw.name ?? raw.model ?? "").trim();
      if (!id) continue;

      // Context window: prefer meta.n_ctx_train (training), fallback to runtime n_ctx
      const trainCtx = pickNumber(raw.meta?.n_ctx_train);
      const detectedCtx = trainCtx ?? runtimeCtx;

      // Max tokens: from /props default settings (not slots — slots reflect last request's params)
      const detectedMaxTokens = pickNumber(propsParams?.max_tokens, propsParams?.n_predict);

      const inferred = inferModelLimits(id);
      const contextWindow = detectedCtx ?? inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
      const maxTokens = (detectedMaxTokens && detectedMaxTokens > 0) ? detectedMaxTokens : (inferred?.maxTokens ?? DEFAULT_MAX_TOKENS);
      const limitSource = detectedCtx ? "detected" : inferred ? "inferred" : "default";

      // Build input modalities
      const input: string[] = ["text"];
      if (supportsVision) input.push("image");

      // Model name: include param count if available from meta
      const nParams = raw.meta?.n_params;
      const paramStr = nParams ? ` (${(nParams / 1e9).toFixed(1)}B)` : "";
      const name = `${id}${paramStr}`;

      models.push({
        id,
        name,
        reasoning: supportsReasoning,
        input,
        contextWindow,
        maxTokens,
        limitSource,
        ownedBy: raw.owned_by ?? "llamacpp",
      });
    }

    if (models.length === 0) return undefined;
    return { endpoint: modelsEndpoint, models };
  } catch {
    return undefined;
  }
}

function getLlamaCppCompatBlock(): PCompat {
  return {
    supportsStore: false,
    supportsDeveloperRole: true,
    supportsReasoningEffort: false,
    supportsUsageInStreaming: true,
    maxTokensField: "max_tokens",
    supportsStrictMode: false,
    supportsLongCacheRetention: false,
  };
}

function getOllamaBaseUrl(cfg: PConfig): string {
  let base = (cfg.baseUrl ?? "http://localhost:11434").replace(/\/+$/, "");
  // Strip /api/v1, /v1, or trailing /api to get raw Ollama host
  base = base.replace(/\/api\/v1$/, "");
  base = base.replace(/\/v1$/, "");
  base = base.replace(/\/api$/, "");
  return base;
}

function parseOllamaModel(raw: Record<string, any>): DiscoveredModel | undefined {
  const id = String(raw.name ?? raw.model ?? "").trim();
  if (!id) return undefined;
  const family = raw.details?.family ? String(raw.details.family) : undefined;
  const paramSize = raw.details?.parameter_size ? String(raw.details.parameter_size) : undefined;
  const quantLevel = raw.details?.quantization_level ? String(raw.details.quantization_level) : undefined;
  const inferred = inferModelLimits(id, family);
  const name = paramSize ? `${id} (${paramSize}${quantLevel ? ` ${quantLevel}` : ""})` : id;
  return {
    id,
    name,
    reasoning: false,
    input: ["text"],
    contextWindow: inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
    maxTokens: inferred?.maxTokens ?? DEFAULT_MAX_TOKENS,
    limitSource: inferred ? "inferred" : "default",
    ownedBy: family ?? "ollama",
  };
}

async function discoverOllamaModels(cfg: PConfig): Promise<DiscoveryResult | undefined> {
  const base = getOllamaBaseUrl(cfg);
  const endpoint = `${base}/api/tags`;
  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (cfg.apiKey) headers["Authorization"] = `Bearer ${cfg.apiKey}`;

    const res = await fetch(endpoint, { headers });
    if (!res.ok) return undefined;
    const json = (await res.json()) as { models?: Array<Record<string, any>> };
    const raw = json.models ?? [];
    const models = raw
      .map((m) => parseOllamaModel(m))
      .filter((m): m is DiscoveredModel => Boolean(m));
    if (models.length === 0) return undefined;
    const unique = new Map<string, DiscoveredModel>();
    for (const model of models) unique.set(model.id, model);

    // Enrich models with metadata from /api/show (limited concurrency)
    const showUrl = `${base}/api/show`;
    const CONCURRENCY = 5;
    const modelQueue = [...unique.values()];
    const enrichModel = async (model: DiscoveredModel) => {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 3000);
        try {
          const showRes = await fetch(showUrl, {
            method: "POST",
            headers,
            body: JSON.stringify({ name: model.id }),
            signal: controller.signal,
          });
          if (!showRes.ok) return;
          const showJson = (await showRes.json()) as Record<string, any>;

          // Extract context_length from model_info
          const modelInfo = showJson.model_info as Record<string, any> | undefined;
          if (modelInfo) {
            // Key is "{family}.context_length" or "{architecture}.context_length"
            for (const key of Object.keys(modelInfo)) {
              if (key.endsWith(".context_length")) {
                const ctxLen = Number(modelInfo[key]);
                if (Number.isFinite(ctxLen) && ctxLen > 0) {
                  model.contextWindow = ctxLen;
                  model.limitSource = "detected";
                  break;
                }
              }
            }
          }

          // Extract capabilities
          const capabilities: string[] = Array.isArray(showJson.capabilities) ? showJson.capabilities : [];
          if (capabilities.includes("thinking")) {
            model.reasoning = true;
          }
          if (capabilities.includes("vision")) {
            if (!model.input.includes("image")) {
              model.input = [...model.input, "image"];
            }
          }
        } finally {
          clearTimeout(timeout);
        }
    };
    // Process in batches of CONCURRENCY
    for (let i = 0; i < modelQueue.length; i += CONCURRENCY) {
      const batch = modelQueue.slice(i, i + CONCURRENCY);
      await Promise.allSettled(batch.map(enrichModel));
    }

    return { endpoint, models: [...unique.values()] };
  } catch {
    return undefined;
  }
}

async function ollamaPullModel(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  const modelName = await overlayInput(ctx, "Pull Ollama model", "e.g. llama3.1:8b, qwen3:4b");
  if (!modelName?.trim()) return;
  const name = modelName.trim();
  const base = getOllamaBaseUrl(cfg);
  const endpoint = `${base}/api/pull`;

  ctx.ui.notify(`Pulling "${name}"... this may take a while`, "info");

  try {
    const controller = new AbortController();
    const pullTimeout = setTimeout(() => controller.abort(), 600000); // 10 min timeout for large models
    let res: Response;
    try {
      res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, stream: false }),
        signal: controller.signal,
      });
    } catch (err) {
      clearTimeout(pullTimeout);
      if (err instanceof Error && err.name === "AbortError") {
        ctx.ui.notify(`Pull timed out after 10 minutes`, "warning");
        return;
      }
      throw err;
    }
    clearTimeout(pullTimeout);

    if (!res.ok) {
      const text = await res.text();
      ctx.ui.notify(`Pull failed: ${res.status} ${text.slice(0, 200)}`, "warning");
      return;
    }

    const json = await res.json() as { status?: string };
    ctx.ui.notify(`Pull complete: ${json.status ?? "success"}`, "info");

    // Offer to add model to provider
    const addNow = await overlayConfirm(ctx, "Add pulled model?", `Add "${name}" to ${providerName}?`);
    if (addNow) {
      cfg.models ??= [];
      if (cfg.models.some((m) => m.id.trim().toLowerCase() === name.toLowerCase())) {
        ctx.ui.notify(`"${name}" already exists in ${providerName}`, "warning");
        return;
      }
      const inferred = inferModelLimits(name);
      cfg.models.push({
        id: name,
        name,
        reasoning: false,
        input: ["text"],
        contextWindow: inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
        maxTokens: inferred?.maxTokens ?? DEFAULT_MAX_TOKENS,
        limitSource: inferred ? "inferred" : "default",
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      });
      ctx.ui.notify(`"${name}" added to ${providerName}`, "info");
    }
  } catch (error) {
    const msg = error instanceof Error ? error.message : String(error);
    ctx.ui.notify(`Pull failed: ${msg}`, "warning");
  }
}

function isEnowxProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return url.includes("enowx") || url.includes("localhost:1430");
}

function getEnowxCompatBlock(): PCompat {
  return {
    supportsStore: false,
    supportsDeveloperRole: false,
    supportsReasoningEffort: true,
    supportsUsageInStreaming: false,
    maxTokensField: "max_tokens",
    supportsStrictMode: false,
    supportsLongCacheRetention: false,
  };
}

/**
 * Default thinkingLevelMap for enowxai models.
 * enowxai accepts: none, minimal, low, medium, high, xhigh, max
 * We map all pi levels directly and enable xhigh.
 */
function getEnowxThinkingLevelMap(): ThinkingLevelMap {
  // enowxai accepts: none, minimal, low, medium, high, xhigh, max
  // However "max" only works for Claude/Gemini models — GPT models reject it.
  // Use "xhigh" as the safe universal highest level.
  return {
    off: "none",
    minimal: "minimal",
    low: "low",
    medium: "medium",
    high: "high",
    xhigh: "xhigh",
  };
}

/**
 * ThinkingLevelMap for enowxai Claude/Gemini models specifically.
 * These models accept "max" as the highest reasoning effort.
 */
function getEnowxMaxThinkingLevelMap(): ThinkingLevelMap {
  return {
    off: "none",
    minimal: "minimal",
    low: "low",
    medium: "medium",
    high: "high",
    xhigh: "max",
  };
}

/**
 * Determine if an enowxai model supports "max" reasoning_effort.
 * Claude and Gemini models accept "max"; GPT models only accept up to "xhigh".
 */
function enowxModelSupportsMax(modelId: string): boolean {
  const id = modelId.toLowerCase();
  return /claude|gemini|opus|sonnet|haiku/.test(id) && !id.includes("gpt");
}

/**
 * Default thinkingLevelMap for CLI Proxy API models.
 * cliproxyapi accepts: none, low, medium, high, xhigh
 * "minimal" is NOT supported — map it to "low".
 */
function getCliProxyThinkingLevelMap(): ThinkingLevelMap {
  return {
    off: "none",
    minimal: "low",
    low: "low",
    medium: "medium",
    high: "high",
    xhigh: "xhigh",
  };
}

/** enowxai tier definitions and their display labels */
const ENOWX_TIER_LABELS: Record<string, string> = {
  "Standard": "\u26a1 Standard",
  "MAX": "\ud83d\ude80 MAX",
  "Wavespeed": "\ud83c\udf0a Wavespeed",
  "Codex": "\ud83d\udcbb Codex",
  "YepAPI": "\ud83d\udd17 YepAPI",
  "Canva": "\ud83c\udfa8 Canva",
};

function getEnowxTierLabel(tier?: string): string {
  if (!tier) return "";
  return ENOWX_TIER_LABELS[tier] ?? tier;
}

/**
 * Discover models from enowxai gateway (localhost:1430/v1).
 * The API returns rich metadata including:
 *   - tier: Standard, MAX, Wavespeed, Codex, YepAPI, Canva
 *   - category: chat, image, video, audio
 *   - max_input_tokens / max_output_tokens
 *   - supports_reasoning_effort: boolean
 *   - owned_by: "enowxlabs"
 */
async function discoverEnowxModels(cfg: PConfig): Promise<DiscoveryResult | undefined> {
  const baseUrl = (cfg.baseUrl ?? "http://localhost:1430/v1").replace(/\/+$/, "");
  const modelsEndpoint = baseUrl.endsWith("/v1")
    ? `${baseUrl}/models`
    : `${baseUrl}/v1/models`;

  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    const res = await fetch(modelsEndpoint, { headers, signal: controller.signal });
    clearTimeout(timeout);

    if (!res.ok) return undefined;

    const json = (await res.json()) as { data?: Array<Record<string, any>> };
    const rawModels = json.data ?? [];
    if (rawModels.length === 0) return undefined;

    const models: DiscoveredModel[] = [];

    for (const raw of rawModels) {
      const id = String(raw.id ?? "").trim();
      if (!id) continue;

      const category = String(raw.category ?? "chat").toLowerCase();
      const tier = raw.tier ? String(raw.tier) : undefined;

      // Only include chat models for the coding agent
      if (category !== "chat") continue;

      // Context/output limits from API metadata
      const maxInputTokens = pickNumber(raw.max_input_tokens);
      const maxOutputTokens = pickNumber(raw.max_output_tokens);

      // Reasoning support
      const reasoning = pickBoolean(raw.supports_reasoning_effort);

      // Infer limits from model name as fallback
      const inferred = inferModelLimits(id);
      const contextWindow = maxInputTokens ?? inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
      const maxTokens = maxOutputTokens ?? inferred?.maxTokens ?? DEFAULT_MAX_TOKENS;
      const limitSource: "detected" | "inferred" | "default" = maxInputTokens ? "detected" : inferred ? "inferred" : "default";

      // Detect image input support from model name patterns
      const supportsImage = /vision|image|gpt-4o|gemini|claude/i.test(id) && !id.includes("image-");
      const input: string[] = supportsImage ? ["text", "image"] : ["text"];

      models.push({
        id,
        name: id,
        reasoning,
        input,
        contextWindow,
        maxTokens,
        limitSource,
        tier: getEnowxTierLabel(tier),
        category,
        ownedBy: "enowxlabs",
      });
    }

    if (models.length === 0) return undefined;
    return { endpoint: modelsEndpoint, models };
  } catch {
    return undefined;
  }
}

/**
 * Check enowxai health endpoint for account/service status.
 */
async function checkEnowxHealth(cfg: PConfig): Promise<{ ok: boolean; activeAccounts?: number; totalAccounts?: number; message: string }> {
  const baseUrl = (cfg.baseUrl ?? "http://localhost:1430/v1").replace(/\/+$/, "").replace(/\/v1$/, "");
  const healthEndpoint = `${baseUrl}/health`;

  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = {};
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const res = await fetch(healthEndpoint, { headers, signal: controller.signal });
    clearTimeout(timeout);

    if (!res.ok) return { ok: false, message: `Health check failed: ${res.status} ${res.statusText}` };

    const json = (await res.json()) as { status?: string; active_accounts?: number; total_accounts?: number };
    return {
      ok: json.status === "ok",
      activeAccounts: json.active_accounts,
      totalAccounts: json.total_accounts,
      message: json.status === "ok"
        ? `Service OK (${json.active_accounts ?? "?"}/${json.total_accounts ?? "?"} active accounts)`
        : `Service status: ${json.status ?? "unknown"}`,
    };
  } catch (err) {
    return { ok: false, message: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Show enowxai service health and tier summary in an overlay.
 */
async function showEnowxServiceInfo(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  const health = await checkEnowxHealth(cfg);
  const models = cfg.models ?? [];

  // Group models by tier (inferred from model name patterns)
  const tierGroups = new Map<string, string[]>();
  for (const model of models) {
    const tierHint = model.name?.match(/^(ws-|yep-|codex-)/i)?.[1] ?? "standard";
    const tierLabel = tierHint.startsWith("ws-") ? "Wavespeed"
      : tierHint.startsWith("yep-") ? "YepAPI"
      : tierHint.startsWith("codex-") ? "Codex"
      : "Standard/MAX";
    const group = tierGroups.get(tierLabel) ?? [];
    group.push(model.name ?? model.id);
    tierGroups.set(tierLabel, group);
  }

  const lines: string[] = [
    `enowX Labs Service Status`,
    ``,
    `Health: ${health.ok ? "\u2705 OK" : "\u274c Unhealthy"}`,
    `Message: ${health.message}`,
    health.activeAccounts != null ? `Active accounts: ${health.activeAccounts}/${health.totalAccounts ?? "?"}` : "",
    ``,
    `Provider: ${providerName}`,
    `Base URL: ${cfg.baseUrl ?? "-"}`,
    `API Key: ${cfg.apiKey ? "set (enx-***)" : "not set"}`,
    `Models configured: ${models.length}`,
    ``,
    `\u2500\u2500 Tier Breakdown \u2500\u2500`,
  ];

  for (const [tier, modelNames] of tierGroups) {
    lines.push(`${tier} (${modelNames.length}):`);
    for (const name of modelNames.slice(0, 10)) {
      lines.push(`  \u2022 ${name}`);
    }
    if (modelNames.length > 10) lines.push(`  ... ${modelNames.length - 10} more`);
    lines.push("");
  }

  lines.push("", "\u2500\u2500 Supported Features \u2500\u2500");
  lines.push("  \u2022 OpenAI Chat Completions API (streaming + non-streaming)");
  lines.push("  \u2022 Reasoning effort (low/medium/high) on supported models");
  lines.push("  \u2022 Developer & system roles");
  lines.push("  \u2022 Usage stats in streaming responses");
  lines.push("  \u2022 Multi-tier: Standard, MAX, Wavespeed, Codex, YepAPI");
  lines.push("  \u2022 Categories: chat, image, video, audio (chat used for coding)");

  await overlayInfo(ctx, `enowX Labs: ${providerName}`, lines.filter(Boolean));
}

// ═══════════════════════════════════════════════════════════════
//  CLI Proxy API (cliproxyapi) Support
// ═══════════════════════════════════════════════════════════════

function isCliProxyProvider(cfg: PConfig): boolean {
  const url = (cfg.baseUrl ?? "").toLowerCase();
  return url.includes("localhost:8317") || url.includes("127.0.0.1:8317") || url.includes("cliproxy");
}

function getCliProxyCompatBlock(): PCompat {
  return {
    supportsStore: true,
    supportsDeveloperRole: true,
    supportsReasoningEffort: true,
    supportsUsageInStreaming: true,
    maxTokensField: "max_tokens",
    supportsStrictMode: true,
    supportsLongCacheRetention: false,
  };
}

/** Known CLI Proxy API model metadata (the /v1/models endpoint is minimal) */
const CLIPROXY_MODEL_META: Record<string, { contextWindow: number; maxTokens: number; reasoning: boolean; category: "chat" | "image" | "codex" }> = {
  "gpt-5.4":            { contextWindow: 1050000, maxTokens: 64000,  reasoning: true,  category: "chat" },
  "gpt-5.4-mini":       { contextWindow: 1050000, maxTokens: 64000,  reasoning: true,  category: "chat" },
  "gpt-5.5":            { contextWindow: 1050000, maxTokens: 64000,  reasoning: true,  category: "chat" },
  "codex-auto-review":  { contextWindow: 272000,  maxTokens: 64000,  reasoning: true,  category: "codex" },
  "gpt-image-2":        { contextWindow: 0,       maxTokens: 0,      reasoning: false, category: "image" },
};

/**
 * Discover models from CLI Proxy API (localhost:8317/v1).
 * The /v1/models endpoint returns minimal metadata (id, owned_by, created),
 * so we enrich with known model metadata and inferred limits.
 * The proxy supports both Chat Completions and Responses APIs.
 */
async function discoverCliProxyModels(cfg: PConfig): Promise<DiscoveryResult | undefined> {
  const baseUrl = (cfg.baseUrl ?? "http://127.0.0.1:8317/v1").replace(/\/+$/, "");
  const modelsEndpoint = baseUrl.endsWith("/v1")
    ? `${baseUrl}/models`
    : `${baseUrl}/v1/models`;

  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    const res = await fetch(modelsEndpoint, { headers, signal: controller.signal });
    clearTimeout(timeout);

    if (!res.ok) return undefined;

    const json = (await res.json()) as { data?: Array<Record<string, any>> };
    const rawModels = json.data ?? [];
    if (rawModels.length === 0) return undefined;

    const models: DiscoveredModel[] = [];

    for (const raw of rawModels) {
      const id = String(raw.id ?? "").trim();
      if (!id) continue;

      const meta = CLIPROXY_MODEL_META[id];

      // Skip image-only models (not usable for chat/coding)
      if (meta?.category === "image") continue;

      const inferred = inferModelLimits(id);
      const contextWindow = meta?.contextWindow ?? inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
      const maxTokens = meta?.maxTokens ?? inferred?.maxTokens ?? DEFAULT_MAX_TOKENS;
      const reasoning = meta?.reasoning ?? inferred !== undefined;
      const limitSource: "detected" | "inferred" | "default" = meta ? "detected" : inferred ? "inferred" : "default";

      const category = meta?.category ?? "chat";
      const tierLabel = category === "codex" ? "\ud83d\udcbb Codex" : "\u26a1 Chat";

      models.push({
        id,
        name: id,
        reasoning,
        input: ["text"],
        contextWindow,
        maxTokens,
        limitSource,
        tier: tierLabel,
        category,
        ownedBy: raw.owned_by ?? "cliproxy",
      });
    }

    if (models.length === 0) return undefined;
    return { endpoint: modelsEndpoint, models };
  } catch {
    return undefined;
  }
}

/**
 * Check CLI Proxy API status via the root endpoint.
 * Returns the server identification and available endpoints.
 */
async function checkCliProxyHealth(cfg: PConfig): Promise<{ ok: boolean; message: string; endpoints?: string[] }> {
  const baseUrl = (cfg.baseUrl ?? "http://127.0.0.1:8317/v1").replace(/\/+$/, "").replace(/\/v1$/, "");

  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = {};
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  // Try /health first, fall back to / — some servers 404 on root
  const probeUrls = [`${baseUrl}/health`, `${baseUrl}/`];

  for (const url of probeUrls) {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 5000);
      const res = await fetch(url, { headers, signal: controller.signal });
      clearTimeout(timeout);

      if (!res.ok) continue;

      let json: any = {};
      try { json = await res.json(); } catch { /* non-JSON OK */ }
      return {
        ok: true,
        message: json.message ?? "CLI Proxy API Server",
        endpoints: json.endpoints,
      };
    } catch {
      // Try next endpoint
    }
  }

  return { ok: false, message: `Unreachable (tried ${probeUrls.join(", ")})` };
}

/**
 * Show CLI Proxy API service info in an overlay.
 */
async function showCliProxyServiceInfo(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  const health = await checkCliProxyHealth(cfg);
  const models = cfg.models ?? [];

  const lines: string[] = [
    `CLI Proxy API Service Status`,
    ``,
    `Status: ${health.ok ? "\u2705 Online" : "\u274c Offline"}`,
    `Server: ${health.message}`,
    health.endpoints ? `Endpoints: ${health.endpoints.join(", ")}` : "",
    ``,
    `Provider: ${providerName}`,
    `Base URL: ${cfg.baseUrl ?? "-"}`,
    `API Key: ${cfg.apiKey ? "set" : "not set"}`,
    `Models configured: ${models.length}`,
    ``,
  ];

  if (models.length > 0) {
    lines.push(`\u2500\u2500 Configured Models \u2500\u2500`);
    for (const model of models) {
      const meta = CLIPROXY_MODEL_META[model.id];
      const catLabel = meta?.category === "codex" ? "[Codex]" : meta?.category === "image" ? "[Image]" : "[Chat]";
      const rLabel = model.reasoning ? "[R]" : "";
      lines.push(`  \u2022 ${catLabel} ${rLabel} ${model.name ?? model.id} (ctx ${model.contextWindow ?? "?"}, out ${model.maxTokens ?? "?"})`);
    }
    lines.push("");
  }

  lines.push("\u2500\u2500 Supported Features \u2500\u2500");
  lines.push("  \u2022 OpenAI Chat Completions API (streaming + non-streaming)");
  lines.push("  \u2022 OpenAI Responses API (/v1/responses)");
  lines.push("  \u2022 OpenAI Completions API (/v1/completions)");
  lines.push("  \u2022 Image generation (/v1/images/generations)");
  lines.push("  \u2022 Reasoning effort (low/medium/high)");
  lines.push("  \u2022 Developer & system roles");
  lines.push("  \u2022 Strict mode (JSON schema with strict: true)");
  lines.push("  \u2022 Tool/function calling");
  lines.push("  \u2022 Store parameter");
  lines.push("  \u2022 Usage stats in streaming responses");
  lines.push("  \u2022 Both max_tokens and max_completion_tokens accepted");

  await overlayInfo(ctx, `CLI Proxy API: ${providerName}`, lines.filter(Boolean));
}

/**
 * Discover models from Ollama Cloud (ollama.com/v1/models).
 * Unlike local Ollama which uses /api/tags, the cloud API uses the OpenAI-compatible
 * /v1/models endpoint. After listing models, we probe each one to determine
 * whether it's available on the user's current plan (free vs pro/subscription).
 */
async function discoverOllamaCloudModels(cfg: PConfig): Promise<DiscoveryResult | undefined> {
  const baseUrl = (cfg.baseUrl ?? "https://ollama.com/v1").replace(/\/+$/, "");
  const modelsEndpoint = baseUrl.endsWith("/v1")
    ? `${baseUrl}/models`
    : `${baseUrl}/v1/models`;

  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  try {
    const res = await fetch(modelsEndpoint, { headers });
    if (!res.ok) return undefined;

    const json = (await res.json()) as { data?: Array<Record<string, any>> };
    const rawModels = json.data ?? [];
    if (rawModels.length === 0) return undefined;

    // Parse basic model info
    const models: DiscoveredModel[] = [];
    for (const raw of rawModels) {
      const id = String(raw.id ?? "").trim();
      if (!id) continue;
      const inferred = inferModelLimits(id);
      models.push({
        id,
        name: id,
        reasoning: false, // Will be enriched by tier probing
        input: ["text"],
        contextWindow: inferred?.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
        maxTokens: inferred?.maxTokens ?? DEFAULT_MAX_TOKENS,
        limitSource: inferred ? "inferred" : "default",
        ownedBy: "ollama-cloud",
        tier: undefined, // Will be set by probing
      });
    }

    // Probe tiers to determine free vs pro
    const modelIds = models.map((m) => m.id);
    const tiers = await probeOllamaCloudTiers(cfg, modelIds);

    // Apply tier info to models
    for (const model of models) {
      const tier = tiers.get(model.id);
      if (tier === "free") {
        model.tier = "✅ free";
      } else if (tier === "pro") {
        model.tier = "🔒 pro";
      } else if (tier === "error") {
        model.tier = "⚠️ error";
      } else {
        model.tier = "? unknown";
      }
    }

    // Sort: free models first, then pro, then unknown/error
    const tierOrder: Record<string, number> = { "✅ free": 0, "🔒 pro": 1, "? unknown": 2, "⚠️ error": 3 };
    models.sort((a, b) => (tierOrder[a.tier ?? ""] ?? 99) - (tierOrder[b.tier ?? ""] ?? 99));

    return { endpoint: modelsEndpoint, models };
  } catch {
    return undefined;
  }
}

function combineAbortSignal(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

async function discoverProviderModels(
  cfg: PConfig,
  opts?: { signal?: AbortSignal; apiKey?: string; timeoutMs?: number; providerName?: string },
): Promise<DiscoveryResult> {
  // Try enowxai-native discovery first (rich metadata with tiers)
  if (isEnowxProvider(cfg)) {
    const enowxResult = await discoverEnowxModels(cfg);
    if (enowxResult) return enowxResult;
  }

  // Try CLI Proxy API discovery (enriches minimal /v1/models with known metadata)
  if (isCliProxyProvider(cfg)) {
    const cliproxyResult = await discoverCliProxyModels(cfg);
    if (cliproxyResult) return cliproxyResult;
  }

  // Try llama.cpp-native discovery (uses /v1/models + /props)
  if (isLlamaCppProvider(cfg)) {
    const llamaCppResult = await discoverLlamaCppModels(cfg);
    if (llamaCppResult) return llamaCppResult;
  }

  // Try Ollama Cloud discovery (ollama.com) — uses /v1/models + tier probing
  if (isOllamaCloudProvider(cfg)) {
    const cloudResult = await discoverOllamaCloudModels(cfg);
    if (cloudResult) return cloudResult;
  }

  // Try Ollama-native discovery (local instance via /api/tags)
  if (isOllamaProvider(cfg) && !isOllamaCloudProvider(cfg)) {
    const ollamaResult = await discoverOllamaModels(cfg);
    if (ollamaResult) return ollamaResult;
  }

  const endpoints = buildModelEndpointCandidates(cfg.baseUrl, cfg.api);
  const apiKey = resolveProviderApiKey(opts?.providerName, cfg, opts?.apiKey);
  const headers: Record<string, string> = {};
  if (cfg.headers) {
    for (const [k, v] of Object.entries(cfg.headers)) {
      headers[k] = resolveApiKey(v) ?? v;
    }
  }
  if (apiKey && !Object.keys(headers).some((k) => k.toLowerCase() === "authorization")) {
    headers.Authorization = `Bearer ${apiKey}`;
  }

  const timeoutMs = opts?.timeoutMs ?? AUTO_DISCOVERY_TIMEOUT_MS;
  let lastError = endpoints.length === 0 ? "Provider API has no discovery endpoint" : "No endpoints tried";

  for (const url of endpoints) {
    try {
      const res = await fetch(url, { headers, signal: combineAbortSignal(opts?.signal, timeoutMs) });
      if (!res.ok) {
        lastError = `${res.status} ${res.statusText} @ ${url}`;
        continue;
      }
      const json = (await res.json()) as
        | Array<Record<string, any>>
        | {
            data?: Array<Record<string, any>>;
            models?: Array<Record<string, any>>;
          };
      const raw = Array.isArray(json) ? json : (json.data ?? json.models ?? []);
      let models = raw
        .map((m) => parseDiscoveredModel(m))
        .filter((m): m is DiscoveredModel => Boolean(m));

      // Filter by category for enowxai: only show "chat" models
      const hasEnowxModels = models.some((m) => m.ownedBy === "enowxlabs");
      if (hasEnowxModels || isEnowxProvider(cfg)) {
        models = models.filter((m) => !m.category || m.category === "chat");
      }

      if (models.length > 0) {
        const unique = new Map<string, DiscoveredModel>();
        for (const model of models) unique.set(model.id, model);
        return { endpoint: url, models: [...unique.values()] };
      }
      lastError = `No models in response @ ${url}`;
    } catch (error) {
      lastError = `${error instanceof Error ? error.message : String(error)} @ ${url}`;
    }
  }

  throw new Error(lastError);
}

function addDiscoveredModel(cfg: PConfig, model: DiscoveredModel, thinkingLevelMap?: ThinkingLevelMap): boolean {
  cfg.models ??= [];
  const modelId = model.id.trim();
  if (cfg.models.some((m) => m.id.trim().toLowerCase() === modelId.toLowerCase())) return false;
  cfg.models.push(discoveredToPModel(model, thinkingLevelMap));
  return true;
}

async function overlayMultiSelectModels(
  ctx: ExtensionContext,
  title: string,
  models: DiscoveredModel[],
  existingIds: Set<string>,
): Promise<Set<string> | undefined> {
  return ctx.ui.custom<Set<string> | undefined>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let sel = 0;
    let scroll = 0;
    let query = "";
    let searching = false;
    const selectable = models.filter((m) => !existingIds.has(m.id.trim().toLowerCase()));
    const selected = new Set<string>();
    const maxVisibleRows = 10;

    function filteredModels() {
      const q = query.trim().toLowerCase();
      if (!q) return models;
      return models.filter((m) => `${m.name ?? ""} ${m.id} ${m.tier ?? ""}`.toLowerCase().includes(q));
    }

    function clampScroll() {
      const filtered = filteredModels();
      // +1 for the virtual "Done" row at the end
      const totalRows = filtered.length + 1;
      sel = Math.max(0, Math.min(sel, Math.max(0, totalRows - 1)));
      const maxScroll = Math.max(0, totalRows - maxVisibleRows);
      scroll = Math.max(0, Math.min(scroll, maxScroll));
      if (sel < scroll) scroll = sel;
      if (sel >= scroll + maxVisibleRows) scroll = sel - maxVisibleRows + 1;
      return filtered;
    }

    function isOnDoneRow() {
      const filtered = filteredModels();
      return sel === filtered.length;
    }

    function toggleCurrent() {
      if (isOnDoneRow()) { done(new Set(selected)); return; }
      const model = filteredModels()[sel];
      if (!model || existingIds.has(model.id.trim().toLowerCase())) return;
      if (selected.has(model.id)) selected.delete(model.id);
      else selected.add(model.id);
      tui.requestRender();
    }

    function toggleAll() {
      if (selected.size === selectable.length) selected.clear();
      else {
        selected.clear();
        for (const model of selectable) selected.add(model.id);
      }
      tui.requestRender();
    }

    function handleSearchInput(data: string): boolean {
      if (!searching) return false;
      if (matchesKey(data, "escape")) { searching = false; query = ""; sel = 0; scroll = 0; tui.requestRender(); return true; }
      if (matchesKey(data, "backspace")) { query = query.slice(0, -1); sel = 0; scroll = 0; tui.requestRender(); return true; }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) { searching = false; tui.requestRender(); return true; }
      if (data.length === 1 && data >= " ") { query += data; sel = 0; scroll = 0; tui.requestRender(); return true; }
      return false;
    }

    function handleInput(data: string) {
      if (handleSearchInput(data)) return;
      const filtered = clampScroll();
      if (matchesKey(data, "escape")) { done(undefined); return; }
      if (data === "/") { searching = true; query = ""; sel = 0; scroll = 0; tui.requestRender(); return; }
      if (matchesKey(data, "up")) { sel = Math.max(0, sel - 1); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "down")) { sel = Math.min(filtered.length, sel + 1); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "pageup")) { sel = Math.max(0, sel - maxVisibleRows); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "pagedown")) { sel = Math.min(filtered.length, sel + maxVisibleRows); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter") || data === " ") { toggleCurrent(); return; }
      if (data.toLowerCase() === "a") { toggleAll(); return; }
      if (data.toLowerCase() === "s") { done(new Set(selected)); return; }
    }

    function render(width: number): string[] {
      const filtered = clampScroll();
      const addedCount = models.filter((m) => existingIds.has(m.id.trim().toLowerCase())).length;
      // +1 for the virtual "Done" row
      const totalRows = filtered.length + 1;
      const visible = filtered.slice(scroll, scroll + maxVisibleRows);
      const doneRowIndex = filtered.length;
      const doneRowVisible = doneRowIndex >= scroll && doneRowIndex < scroll + maxVisibleRows;
      const hiddenAbove = scroll;
      const hiddenBelow = Math.max(0, totalRows - (scroll + maxVisibleRows));
      const showStart = filtered.length ? scroll + 1 : 0;
      const showEnd = Math.min(scroll + visible.length, filtered.length);

      const body = [
        theme.fg("dim", `Found ${models.length} models | ${addedCount} already added | ${selected.size} selected`),
        theme.fg("dim", query ? `Filter /${query}${searching ? "_" : ""} | Showing ${showStart}-${showEnd} of ${filtered.length}` : `Showing ${showStart}-${showEnd} of ${models.length}`),
        "",
      ];

      if (hiddenAbove > 0) {
        body.push(theme.fg("dim", `... ${hiddenAbove} more above ...`));
      }

      if (visible.length === 0 && !doneRowVisible) {
        body.push(theme.fg("warning", "No matches"));
      }

      body.push(
        ...visible.map((model, offset) => {
          const index = scroll + offset;
          const isCurrent = index === sel;
          const exists = existingIds.has(model.id.trim().toLowerCase());
          const isSelected = selected.has(model.id);
          const marker = exists ? "[+]" : isSelected ? "[x]" : "[ ]";
          const arrow = isCurrent ? theme.fg("accent", "▶  ") : "    ";
          const flags = [
            model.tier ? `${model.tier}` : null,
            model.input.includes("image") ? "IMG" : null,
            model.reasoning ? "R" : null,
            `ctx ${model.contextWindow}`,
            `out ${model.maxTokens}`,
            model.limitSource,
            exists ? "added" : null,
          ].filter(Boolean).join(" | ");
          const text = `${marker} ${model.name ?? model.id}${model.name && model.name !== model.id ? ` (${model.id})` : ""}`;
          const line = `${truncatePlain(text, 48)}  ${theme.fg("dim", flags)}`;
          return arrow + (isCurrent ? theme.fg("accent", line) : theme.fg("text", line));
        }),
      );

      // Virtual "Done" row
      if (doneRowVisible) {
        const isCurrent = sel === doneRowIndex;
        const doneLabel = `── Done (add ${selected.size} selected) ──`;
        const arrow = isCurrent ? theme.fg("accent", "▶  ") : "    ";
        body.push(arrow + (isCurrent ? theme.fg("accent", doneLabel) : theme.fg("dim", doneLabel)));
      }

      if (hiddenBelow > 0) {
        body.push(theme.fg("dim", `... ${hiddenBelow} more below ...`));
      }

      return boxLines(
        theme,
        Math.min(92, width - 4),
        title,
        body,
        searching ? "type filter  |  Enter keep  |  Esc clear" : "↑↓ move | / filter | Enter toggle | A all | S add | Esc cancel",
      );
    }

    return { render, handleInput };
  }, { overlay: true }) as Promise<Set<string> | undefined>;
}

async function testDiscovery(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  try {
    const result = await discoverProviderModels(cfg, { providerName });
    if (cfg.autoDiscover) {
      autoDiscoveryStates.set(providerName, {
        models: result.models,
        endpoint: result.endpoint,
        lastRefresh: "ui",
        checkedAt: Date.now(),
      });
    }
    healthFor(providerName).discovery = {
      ok: true,
      endpoint: result.endpoint,
      message: `${result.models.length} model(s) found`,
      checkedAt: Date.now(),
    };
    ctx.ui.notify(`Discovery OK: ${result.models.length} model(s) via ${result.endpoint}`, "info");
    await overlayInfo(ctx, `Discovery OK: ${providerName}`, [
      `Endpoint: ${result.endpoint}`,
      `Models: ${result.models.length}`,
      "",
      ...result.models.slice(0, 80).map((m) => `- ${m.name ?? m.id} (${m.id})`),
      result.models.length > 80 ? `... ${result.models.length - 80} more` : "",
    ].filter(Boolean));
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    healthFor(providerName).discovery = { ok: false, message, checkedAt: Date.now() };
    ctx.ui.notify(`Discovery test failed for ${providerName}: ${message}`, "warning");
    await overlayInfo(ctx, `Discovery failed: ${providerName}`, [`Error: ${message}`]);
  }
}

function joinEndpoint(baseUrl: string | undefined, endpoint: string): string {
  const base = (baseUrl ?? "").replace(/\/+$/, "");
  if (!base) return endpoint;
  if (base.endsWith(endpoint)) return base;

  // OpenAI-compatible paths require /v1 prefix. If base doesn't end with
  // a version segment (e.g. /v1, /v2), inject /v1 for known paths.
  const needsVersion = ["/chat/completions", "/completions", "/responses", "/models", "/embeddings"];
  if (needsVersion.some(p => endpoint === p || endpoint.startsWith(p + "?")) && !base.match(/\/v\d+$/)) {
    return `${base}/v1${endpoint}`;
  }

  return `${base}${endpoint}`;
}

function extractResponsePreview(json: any): string {
  const text =
    json?.choices?.[0]?.message?.content ??
    json?.output_text ??
    json?.content?.[0]?.text ??
    json?.message?.content ??
    JSON.stringify(json).slice(0, 180);
  return String(text).replace(/\s+/g, " ").trim().slice(0, 180);
}

function prettyPayload(value: any): string {
  if (typeof value === "string") return value;
  try { return JSON.stringify(value, null, 2); }
  catch { return String(value); }
}

class ChatTestError extends Error {
  constructor(
    message: string,
    public endpoint: string,
    public status?: number,
    public body?: string,
  ) {
    super(message);
  }
}

async function sendChatTest(cfg: PConfig, modelId: string): Promise<{ endpoint: string; preview: string; full: string; headers: Record<string, string> }> {
  const api = cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl);
  const apiKey = resolveApiKey(cfg.apiKey);
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  let endpoint = "";
  let body: any;

  if (api === "anthropic-messages") {
    endpoint = joinEndpoint(cfg.baseUrl?.replace(/\/v1$/, ""), "/v1/messages");
    if (apiKey) {
      headers["x-api-key"] = apiKey;
      headers["anthropic-version"] = "2023-06-01";
    }
    body = {
      model: modelId,
      max_tokens: 8,
      messages: [{ role: "user", content: "Reply with OK only." }],
    };
  } else if (api === "openai-responses") {
    endpoint = joinEndpoint(cfg.baseUrl, "/responses");
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
    body = { model: modelId, input: "Reply with OK only.", max_output_tokens: 8, stream: false };
  } else if (api === "openai-completions" || api === "mistral-conversations") {
    endpoint = joinEndpoint(cfg.baseUrl, "/chat/completions");
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
    body = {
      model: modelId,
      messages: [{ role: "user", content: "Reply with OK only." }],
      max_tokens: 8,
      stream: false,
    };
  } else if (api === "google-generative-ai") {
    const base = (cfg.baseUrl ?? "https://generativelanguage.googleapis.com").replace(/\/+$/, "");
    endpoint = `${base}/models/${modelId}:generateContent?key=${apiKey ?? ""}`;
    // Google uses query param for auth, not Bearer header
    delete headers.Authorization;
    body = {
      contents: [{ parts: [{ text: "Reply with OK only." }] }],
      generationConfig: { maxOutputTokens: 8 },
    };
  } else {
    throw new ChatTestError(`Chat test not implemented for ${apiFmt(api)}`, endpoint || "-");
  }

  const controller = new AbortController();
  const fetchTimeout = setTimeout(() => controller.abort(), 30000);
  let res: Response;
  try {
    res = await fetch(endpoint, { method: "POST", headers, body: JSON.stringify(body), signal: controller.signal });
  } catch (err) {
    clearTimeout(fetchTimeout);
    if (err instanceof Error && err.name === "AbortError") {
      throw new ChatTestError("Request timed out (30s)", endpoint);
    }
    throw err;
  }
  clearTimeout(fetchTimeout);
  const raw = await res.text();
  let json: any = raw;
  try { json = JSON.parse(raw); } catch {}

  if (!res.ok) {
    const detail = prettyPayload(json);
    // Detect Ollama Cloud subscription errors and provide actionable message
    const detailStr = typeof detail === "string" ? detail : JSON.stringify(detail);
    if (isOllamaCloudProvider(cfg) && (detailStr.includes("subscription") || detailStr.includes("upgrade"))) {
      throw new ChatTestError(
        `\u{1F512} Model "${modelId}" requires an Ollama Pro subscription.\n` +
        `Your account is on the free tier. Upgrade at: https://ollama.com/upgrade\n` +
        `Free models (e.g. gemma4:31b, deepseek-v3.2, qwen3-coder-next) work without a subscription.`,
        endpoint,
        res.status,
        detail,
      );
    }
    if (isOllamaCloudProvider(cfg) && res.status === 401) {
      throw new ChatTestError(
        `\u{1F6AB} Unauthorized (401). Your Ollama Cloud API key may be invalid or expired.\n` +
        `Check your key at: https://ollama.com/settings/keys\n` +
        `Current baseUrl: ${cfg.baseUrl}`,
        endpoint,
        res.status,
        detail,
      );
    }
    throw new ChatTestError(`${res.status} ${res.statusText}: ${detail.slice(0, 300)}`, endpoint, res.status, detail);
  }

  // Collect response headers for compat auto-detection
  const responseHeaders: Record<string, string> = {};
  res.headers.forEach((value, key) => { responseHeaders[key.toLowerCase()] = value; });

  return { endpoint, preview: extractResponsePreview(json), full: prettyPayload(json), headers: responseHeaders };
}

function detectCompatSuggestions(cfg: PConfig, responseJson: any, responseHeaders: Record<string, string>): string[] {
  const suggestions: string[] = [];
  const compat = cfg.compat ?? {};

  // Check if response includes usage data → supportsUsageInStreaming likely true
  if (responseJson?.usage && typeof responseJson.usage === "object") {
    if (compat.supportsUsageInStreaming !== true) {
      suggestions.push("supportsUsageInStreaming → true (response includes usage data)");
    }
  }

  // Check if max_tokens was accepted successfully → maxTokensField = "max_tokens"
  if (responseJson?.choices?.[0]?.message?.content != null) {
    if (!compat.maxTokensField || compat.maxTokensField !== "max_tokens") {
      suggestions.push('maxTokensField → "max_tokens" (chat completion succeeded with max_tokens)');
    }
  }

  // OpenRouter-specific compat suggestions
  const isOpenRouter = isOpenRouterProvider(cfg) ||
    (responseHeaders["x-openrouter"] != null) ||
    (responseHeaders["server"] ?? "").toLowerCase().includes("openrouter");

  if (isOpenRouter) {
    if (compat.supportsStore !== false) {
      suggestions.push("supportsStore → false (OpenRouter does not support store)");
    }
    if (compat.supportsDeveloperRole !== false) {
      suggestions.push("supportsDeveloperRole → false (OpenRouter proxied API)");
    }
    if (compat.supportsStrictMode !== false) {
      suggestions.push("supportsStrictMode → false (OpenRouter proxied API)");
    }
  }

  return suggestions;
}

interface CompatFix {
  key: keyof PCompat;
  value: boolean | string;
  reason: string;
}

function diagnoseCompatFixFromError(cfg: PConfig, errorMessage: string): CompatFix[] {
  const api = cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl);
  const isCompletions = api === "openai-completions";
  const isResponses = api === "openai-responses" || api === "azure-openai-responses";
  if (!isCompletions && !isResponses) return [];

  const msg = errorMessage.toLowerCase();
  const compat = cfg.compat ?? {};
  const fixes: CompatFix[] = [];

  const pushFix = (key: keyof PCompat, value: boolean | string, reason: string) => {
    if (compat[key] === value) return;
    if (fixes.some((f) => f.key === key)) return;
    fixes.push({ key, value, reason });
  };

  if (isCompletions) {
    if (
      msg.includes("developer") &&
      /(role|not supported|unsupported|invalid|not allowed|must be one of|allowed values)/.test(msg)
    ) {
      pushFix("supportsDeveloperRole", false, 'Relay rejects "developer" role');
    }

    if (
      msg.includes("reasoning_effort") &&
      /(unknown|unrecognized|unsupported|invalid|extra|unexpected|not permitted|not allowed)/.test(msg)
    ) {
      pushFix("supportsReasoningEffort", false, 'Relay rejects "reasoning_effort" parameter');
    }

    if (
      msg.includes("max_completion_tokens") &&
      /(unknown|unrecognized|unsupported|invalid|extra|unexpected|not permitted|not allowed)/.test(msg)
    ) {
      pushFix("maxTokensField", "max_tokens", 'Relay requires "max_tokens" instead of "max_completion_tokens"');
    } else if (
      msg.includes("max_tokens") &&
      /(max_completion_tokens|unsupported parameter.*max_tokens|use ['"]?max_completion_tokens)/.test(msg)
    ) {
      pushFix("maxTokensField", "max_completion_tokens", 'Relay requires "max_completion_tokens"');
    }

    if (
      (msg.includes("stream_options") || msg.includes("include_usage")) &&
      /(unknown|unrecognized|unsupported|invalid|extra|unexpected|not permitted|not allowed)/.test(msg)
    ) {
      pushFix("supportsUsageInStreaming", false, 'Relay rejects "stream_options.include_usage"');
    }

    if (
      msg.includes("strict") &&
      /(tool|schema|function)/.test(msg) &&
      /(unsupported|invalid|unknown|not allowed|unrecognized)/.test(msg)
    ) {
      pushFix("supportsStrictMode", false, 'Relay rejects "strict" tool schema');
    }
  }

  if (
    (/\bstore\b/.test(msg) || msg.includes('"store"') || msg.includes("'store'")) &&
    /(unknown|unrecognized|unsupported|extra|unexpected|not permitted|not allowed)/.test(msg)
  ) {
    pushFix("supportsStore", false, 'Relay rejects "store" parameter');
  }

  if (
    msg.includes("prompt_cache_retention") &&
    /(unknown|unrecognized|unsupported|invalid|extra|unexpected|not allowed)/.test(msg)
  ) {
    pushFix("supportsLongCacheRetention", false, 'Relay rejects "prompt_cache_retention"');
  }

  return fixes;
}

function pickTestReasoningLevel(model: PModel): "minimal" | "low" | "medium" | "high" | undefined {
  if (!model.reasoning) return undefined;
  const map = model.thinkingLevelMap;
  // Pick the lightest supported reasoning level so chat tests exercise Pi's reasoning path quickly
  for (const level of ["low", "medium", "high", "minimal"] as const) {
    if (map?.[level] !== null) return level;
  }
  return undefined;
}

interface PiChatTestResult {
  endpoint: string;
  preview: string;
  full: string;
  headers: Record<string, string>;
  elapsedMs: number;
  usageSummary?: string;
  via: "modelRegistry.streamSimple" | "modelRegistry.streamSimple (unsaved draft)";
}

function registerSingleProviderInMemory(name: string, cfg: PConfig): void {
  if (!activePi) return;
  const { autoDiscover, ...cleanCfg } = cfg;
  const regCfg: Record<string, any> = {
    ...cleanCfg,
    models: buildRegisteredModels(name, cfg),
  };
  if (!regCfg.apiKey && (regCfg.models.length > 0 || autoDiscover)) {
    regCfg.apiKey = "no-key-required";
  }
  if (autoDiscover && cfg.baseUrl) {
    regCfg.refreshModels = async (context?: { signal?: AbortSignal; allowNetwork?: boolean; credential?: { type?: string; key?: string } }) => {
      if (context?.allowNetwork === false) {
        return buildRegisteredModels(name, cfg);
      }
      await refreshAutoDiscoveredProvider(name, cfg, "refreshModels", {
        signal: context?.signal,
        apiKey: context?.credential?.key,
      });
      return buildRegisteredModels(name, cfg);
    };
  }
  activePi.registerProvider(name, regCfg as any);
  dynamicallyRegisteredProviders.add(name);
}

async function runPiChatTest(
  ctx: ExtensionContext,
  cfg: PConfig,
  providerName: string,
  model: PModel,
): Promise<PiChatTestResult> {
  const api = cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl);
  const testModel: Record<string, any> = {
    id: model.id,
    name: model.name ?? model.id,
    api,
    provider: providerName,
    baseUrl: cfg.baseUrl ?? "",
    reasoning: Boolean(model.reasoning),
    ...(model.thinkingLevelMap ? { thinkingLevelMap: model.thinkingLevelMap } : {}),
    input: model.input?.length ? model.input : ["text"],
    cost: model.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: model.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
    maxTokens: model.maxTokens ?? DEFAULT_MAX_TOKENS,
    ...(cfg.headers ? { headers: cfg.headers } : {}),
    ...(cfg.compat ? { compat: cfg.compat } : {}),
  };

  const context = {
    systemPrompt: "You are a connectivity test assistant. Reply briefly.",
    messages: [{ role: "user" as const, content: "Reply with OK only.", timestamp: Date.now() }],
  };

  const responseHeaders: Record<string, string> = {};
  let capturedEndpoint = cfg.baseUrl ?? "-";
  let capturedStatus: number | undefined;

  const hasRegisteredProvider = Boolean(ctx.modelRegistry?.getProvider?.(providerName));
  const explicitKey = resolveApiKey(cfg.apiKey);
  const testReasoning = pickTestReasoningLevel(model);

  const options: Record<string, any> = {
    signal: AbortSignal.timeout(30000),
    maxTokens: Math.min(testModel.maxTokens, testModel.reasoning ? 256 : 32),
    ...(testReasoning ? { reasoning: testReasoning } : {}),
    onResponse: (res: Response) => {
      if (res?.url) capturedEndpoint = res.url;
      if (typeof res?.status === "number") capturedStatus = res.status;
      res?.headers?.forEach?.((value, key) => {
        responseHeaders[key.toLowerCase()] = value;
      });
    },
  };

  if (explicitKey) {
    options.apiKey = explicitKey;
  } else if (!hasRegisteredProvider) {
    options.apiKey = resolveProviderApiKey(providerName, cfg) ?? "no-key-required";
  }

  const startedAt = Date.now();
  const via: PiChatTestResult["via"] = hasRegisteredProvider
    ? "modelRegistry.streamSimple"
    : "modelRegistry.streamSimple (unsaved draft)";

  let assistantMessage: any;
  let tempProviderId: string | undefined;
  try {
    if (!ctx.modelRegistry?.streamSimple) {
      throw new Error("ctx.modelRegistry.streamSimple is unavailable");
    }
    let modelToRun = testModel;
    if (!hasRegisteredProvider) {
      // Register a short-lived probe provider so unsaved drafts still test through Pi's exact wire path
      tempProviderId = `__pi_setup_probe_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      modelToRun = { ...testModel, provider: tempProviderId };
      ctx.modelRegistry.registerProvider(tempProviderId, {
        name: providerName,
        baseUrl: cfg.baseUrl ?? "",
        api,
        apiKey: options.apiKey ?? "no-key-required",
        ...(cfg.headers ? { headers: cfg.headers } : {}),
        ...(cfg.compat ? { compat: cfg.compat } : {}),
        models: [
          {
            id: model.id,
            name: model.name ?? model.id,
            reasoning: Boolean(model.reasoning),
            ...(model.thinkingLevelMap ? { thinkingLevelMap: model.thinkingLevelMap } : {}),
            input: model.input?.length ? model.input : ["text"],
            cost: model.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
            contextWindow: model.contextWindow ?? DEFAULT_CONTEXT_WINDOW,
            maxTokens: model.maxTokens ?? DEFAULT_MAX_TOKENS,
          },
        ],
      } as any);
    }
    const stream = (ctx.modelRegistry as any).streamSimple(modelToRun, context, options);
    assistantMessage = await stream.result();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new ChatTestError(msg, capturedEndpoint, capturedStatus, msg);
  } finally {
    if (tempProviderId) {
      try { ctx.modelRegistry?.unregisterProvider?.(tempProviderId); } catch {}
    }
  }

  const elapsedMs = Date.now() - startedAt;

  if (assistantMessage?.stopReason === "error" || assistantMessage?.stopReason === "aborted") {
    const errMsg = assistantMessage.errorMessage || `Stream ended with stopReason=${assistantMessage.stopReason}`;
    if (isOllamaCloudProvider(cfg) && (errMsg.toLowerCase().includes("subscription") || errMsg.toLowerCase().includes("upgrade"))) {
      throw new ChatTestError(
        `\u{1F512} Model "${model.id}" requires an Ollama Pro subscription.\n` +
        `Your account is on the free tier. Upgrade at: https://ollama.com/upgrade`,
        capturedEndpoint,
        capturedStatus,
        prettyPayload(assistantMessage),
      );
    }
    throw new ChatTestError(errMsg, capturedEndpoint, capturedStatus, prettyPayload(assistantMessage));
  }

  const blocks: any[] = Array.isArray(assistantMessage?.content) ? assistantMessage.content : [];
  const textOut = blocks
    .filter((b) => b?.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("")
    .trim();
  const thinkingOut = blocks
    .filter((b) => b?.type === "thinking" && typeof b.thinking === "string")
    .map((b) => b.thinking)
    .join("")
    .trim();
  const preview = (textOut || (thinkingOut ? `[thinking] ${thinkingOut}` : "")).replace(/\s+/g, " ").slice(0, 160);

  const usage = assistantMessage?.usage;
  const usageSummary =
    usage && (usage.input > 0 || usage.output > 0)
      ? `in ${usage.input}, out ${usage.output}${usage.cacheRead ? `, cacheRead ${usage.cacheRead}` : ""}`
      : undefined;

  return {
    endpoint: capturedEndpoint,
    preview,
    full: prettyPayload(assistantMessage),
    headers: responseHeaders,
    elapsedMs,
    usageSummary,
    via,
  };
}

async function testChatCompletionWithModel(ctx: ExtensionContext, cfg: PConfig, providerName: string, model: PModel): Promise<void> {
  while (true) {
    const api = cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl);
    ctx.ui.notify(`Testing ${model.id} via Pi (${apiFmt(api)})...`, "info");

    try {
      const result = await runPiChatTest(ctx, cfg, providerName, model);
      healthFor(providerName).chat = {
        ok: true,
        endpoint: result.endpoint,
        model: model.id,
        message: `${result.preview || "OK"} (${result.elapsedMs}ms)`,
        checkedAt: Date.now(),
      };
      ctx.ui.notify(`Chat OK (${result.elapsedMs}ms): ${result.preview || "(empty response)"}`, "info");

      let responseJson: any;
      try { responseJson = JSON.parse(result.full); } catch { responseJson = undefined; }
      const compatSuggestions = detectCompatSuggestions(cfg, responseJson, result.headers);

      const infoLines = [
        `Status:   \u2713 OK (${result.elapsedMs}ms)`,
        `Path:     Pi ${result.via} (${apiFmt(api)})`,
        `Endpoint: ${result.endpoint}`,
        `Model:    ${model.id}`,
        `Preview:  ${result.preview || "(empty response)"}`,
        ...(result.usageSummary ? [`Usage:    ${result.usageSummary}`] : []),
      ];

      if (compatSuggestions.length > 0) {
        infoLines.push("", "── Compat suggestions (not auto-applied) ──");
        for (const suggestion of compatSuggestions) {
          infoLines.push(`  • ${suggestion}`);
        }
      }

      infoLines.push("", "Full response:", result.full);

      const action = await overlayActionInfo(ctx, `Chat OK: ${providerName}`, infoLines, [
        { key: "enter", label: "Enter use model" },
        { key: "r", label: "R run again" },
        { key: "esc", label: "Esc/Q close" },
      ]);

      if (action === "r") continue;
      if (action === "enter") {
        if (!activePi?.setModel) {
          ctx.ui.notify("Switching model is unavailable in this Pi version", "warning");
          return;
        }
        // Ensure the provider with current edits is registered before switching
        registerSingleProviderInMemory(providerName, cfg);
        const liveModel = ctx.modelRegistry?.find?.(providerName, model.id);
        if (!liveModel) {
          ctx.ui.notify(`Could not locate "${providerName}/${model.id}" in Pi model registry`, "warning");
          return;
        }
        const switched = await activePi.setModel(liveModel);
        if (switched) {
          ctx.ui.notify(`Switched current session to ${providerName}/${model.id}`, "info");
        } else {
          ctx.ui.notify(`Failed to switch model — verify API key / auth for "${providerName}"`, "warning");
        }
      }
      return;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      const endpoint = error instanceof ChatTestError ? error.endpoint : (cfg.baseUrl ?? "-");
      const body = error instanceof ChatTestError ? error.body : undefined;
      const compatFixes = diagnoseCompatFixFromError(cfg, message);

      healthFor(providerName).chat = {
        ok: false,
        endpoint,
        model: model.id,
        message,
        checkedAt: Date.now(),
      };
      ctx.ui.notify(
        compatFixes.length > 0
          ? `Chat test failed — ${compatFixes.length} compat fix(es) available (press C to apply & retest)`
          : `Chat test failed: ${message}`,
        "warning",
      );

      const infoLines = [
        `Status:   \u2717 Failed`,
        `Endpoint: ${endpoint}`,
        `Model:    ${model.id}`,
        `Error:    ${message}`,
      ];

      if (compatFixes.length > 0) {
        infoLines.push("", "── Suggested compat fix (press C to apply & retest) ──");
        for (const fix of compatFixes) {
          infoLines.push(`  • ${fix.key} = ${JSON.stringify(fix.value)}  (${fix.reason})`);
        }
      }

      if (body && body !== message) {
        infoLines.push("", "Full details:", body);
      }

      const actions: Array<{ key: string; label: string }> = [
        ...(compatFixes.length > 0 ? [{ key: "c", label: "C apply compat fix & retest" }] : []),
        { key: "r", label: "R run again" },
        { key: "esc", label: "Esc/Q close" },
      ];

      const action = await overlayActionInfo(ctx, `Chat failed: ${providerName}`, infoLines, actions);
      if (action === "c" && compatFixes.length > 0) {
        cfg.compat = cfg.compat ?? {};
        for (const fix of compatFixes) {
          (cfg.compat as Record<string, unknown>)[fix.key] = fix.value;
        }
        if (ctx.modelRegistry?.getProvider?.(providerName)) {
          registerSingleProviderInMemory(providerName, cfg);
        }
        ctx.ui.notify(
          `Applied compat fix: ${compatFixes.map((f) => `${f.key}=${JSON.stringify(f.value)}`).join(", ")} — retesting...`,
          "info",
        );
        continue;
      }
      if (action === "r") continue;
      return;
    }
  }
}

async function testChatCompletion(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  const models = getEffectiveModels(providerName, cfg);
  if (!models.length) {
    ctx.ui.notify(
      cfg.autoDiscover
        ? "No live models discovered yet — refresh auto-discovery or add a model first"
        : "Add a model before testing chat",
      "warning",
    );
    return;
  }

  const labels = models.map((m, i) => `${m.name ?? m.id} (${m.id})${models.some((other, j) => j !== i && mFmt(other) === mFmt(m)) ? ` #${i + 1}` : ""}`);
  const picked = models.length === 1 ? labels[0] : await overlaySelect(ctx, `Test chat: ${providerName}`, labels);
  if (!picked) return;

  const idx = labels.indexOf(picked);
  const model = models[idx >= 0 ? idx : 0];
  if (!model) return;

  await testChatCompletionWithModel(ctx, cfg, providerName, model);
}

async function discoverAndAddModels(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  try {
    // Show probing notification for Ollama Cloud (it takes a moment to check tiers)
    if (isOllamaCloudProvider(cfg)) {
      ctx.ui.notify("Discovering Ollama Cloud models & checking account tier...", "info");
    }

    // Show probing notification for enowxai
    if (isEnowxProvider(cfg)) {
      ctx.ui.notify("Discovering enowX Labs models (filtering chat-capable models)...", "info");
    }

    // Show probing notification for CLI Proxy API
    if (isCliProxyProvider(cfg)) {
      ctx.ui.notify("Discovering CLI Proxy API models...", "info");
    }

    const result = await discoverProviderModels(cfg);
    healthFor(providerName).discovery = {
      ok: true,
      endpoint: result.endpoint,
      message: `${result.models.length} model(s) found`,
      checkedAt: Date.now(),
    };
    if (result.models.length === 0) {
      ctx.ui.notify("No models discovered", "warning");
      return;
    }

    // Show Ollama Cloud tier summary before model selection
    if (isOllamaCloudProvider(cfg)) {
      const freeModels = result.models.filter((m) => m.tier === "\u2705 free");
      const proModels = result.models.filter((m) => m.tier === "\ud83d\udd12 pro");
      const errorModels = result.models.filter((m) => m.tier === "\u26a0\ufe0f error");

      if (proModels.length > 0) {
        ctx.ui.notify(
          `Ollama Cloud: ${freeModels.length} free, ${proModels.length} pro (subscription required)` +
          (errorModels.length > 0 ? `, ${errorModels.length} errored` : "") +
          ` | Upgrade: https://ollama.com/upgrade`,
          "warning",
        );
      } else {
        ctx.ui.notify(
          `Ollama Cloud: ${freeModels.length} free models available on your account`,
          "info",
        );
      }
    }

    // Show enowxai tier summary before model selection
    if (isEnowxProvider(cfg)) {
      const tierCounts = new Map<string, number>();
      for (const m of result.models) {
        const t = m.tier || "Unknown";
        tierCounts.set(t, (tierCounts.get(t) ?? 0) + 1);
      }
      const tierSummary = [...tierCounts.entries()].map(([t, c]) => `${t}: ${c}`).join(", ");
      ctx.ui.notify(`enowX Labs: ${result.models.length} chat models | ${tierSummary}`, "info");
    }

    // Show CLI Proxy API summary before model selection
    if (isCliProxyProvider(cfg)) {
      const reasoningCount = result.models.filter((m) => m.reasoning).length;
      ctx.ui.notify(`CLI Proxy API: ${result.models.length} models (${reasoningCount} with reasoning)`, "info");
    }

    // Auto-apply compat blocks based on discovered model ownership
    const hasEnowxModels = result.models.some((m) => m.ownedBy === "enowxlabs");
    const hasCliProxyModels = result.models.some((m) => m.ownedBy === "cliproxy" || m.ownedBy === "openai");
    const hasLlamaCppModels = result.models.some((m) => m.ownedBy === "llamacpp");
    if ((hasEnowxModels || isEnowxProvider(cfg)) && !cfg.compat) {
      cfg.compat = getEnowxCompatBlock();
      ctx.ui.notify(`Auto-applied enowxai compat settings for "${providerName}"`, "info");
    } else if ((hasCliProxyModels && isCliProxyProvider(cfg)) && !cfg.compat) {
      cfg.compat = getCliProxyCompatBlock();
      ctx.ui.notify(`Auto-applied CLI Proxy API compat settings for "${providerName}"`, "info");
    } else if ((hasLlamaCppModels || isLlamaCppProvider(cfg)) && !cfg.compat) {
      cfg.compat = getLlamaCppCompatBlock();
      ctx.ui.notify(`Auto-applied llama.cpp compat settings for "${providerName}"`, "info");
    }

    const existingIds = new Set((cfg.models ?? []).map((m) => m.id.trim().toLowerCase()));
    const selected = await overlayMultiSelectModels(
      ctx,
      isOllamaCloudProvider(cfg)
        ? `Ollama Cloud models (\u2705=free \ud83d\udd12=pro): ${providerName}`
        : `Discovered models: ${providerName}`,
      result.models,
      existingIds,
    );
    if (!selected || selected.size === 0) {
      ctx.ui.notify(`Discovery checked ${result.models.length} model(s) via ${result.endpoint}`, "info");
      return;
    }

    // Warn if user selected pro models they can't use
    if (isOllamaCloudProvider(cfg)) {
      const selectedProModels = result.models.filter(
        (m) => selected.has(m.id) && m.tier === "\ud83d\udd12 pro",
      );
      if (selectedProModels.length > 0) {
        const proNames = selectedProModels.map((m) => m.id).join(", ");
        const proceed = await overlayConfirm(
          ctx,
          "\ud83d\udd12 Pro models selected",
          `${selectedProModels.length} model(s) require an Ollama Pro subscription:\n${proNames}\n\nThey will be added but won't work until you upgrade.\nUpgrade at: https://ollama.com/upgrade\n\nAdd anyway?`,
        );
        if (!proceed) {
          // Remove pro models from selection, keep free ones
          for (const m of selectedProModels) selected.delete(m.id);
          if (selected.size === 0) {
            ctx.ui.notify("No models selected after removing pro models", "info");
            return;
          }
          ctx.ui.notify(`Removed ${selectedProModels.length} pro model(s), adding ${selected.size} free model(s)`, "info");
        }
      }
    }

    let added = 0;
    let skipped = 0;
    for (const model of result.models) {
      if (!selected.has(model.id)) continue;
      // Pick the right thinkingLevelMap per model
      const thinkingMap = isEnowxProvider(cfg)
        ? (enowxModelSupportsMax(model.id) ? getEnowxMaxThinkingLevelMap() : getEnowxThinkingLevelMap())
        : isCliProxyProvider(cfg) ? getCliProxyThinkingLevelMap()
        : undefined;
      if (addDiscoveredModel(cfg, model, thinkingMap)) added++;
      else skipped++;
    }
    ctx.ui.notify(
      `Added ${added} model(s), skipped ${skipped} existing | source ${result.endpoint}`,
      "info",
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    healthFor(providerName).discovery = { ok: false, message, checkedAt: Date.now() };
    ctx.ui.notify(`Discover failed: ${message}`, "warning");
  }
}

const OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models";

interface OpenRouterModelMeta {
  contextWindow: number;
  maxTokens: number;
  reasoning?: boolean;
  input?: string[];
  pricing?: { input: number; output: number; cacheRead?: number; cacheWrite?: number };
}

let _openRouterCache: { data: Map<string, OpenRouterModelMeta>; fetchedAt: number } | undefined;
const OPENROUTER_CACHE_TTL = 5 * 60 * 1000; // 5 minutes

async function fetchOpenRouterLimitsDb(): Promise<Map<string, OpenRouterModelMeta>> {
  if (_openRouterCache && Date.now() - _openRouterCache.fetchedAt < OPENROUTER_CACHE_TTL) {
    return _openRouterCache.data;
  }
  const db = new Map<string, OpenRouterModelMeta>();
  try {
    const res = await fetch(OPENROUTER_MODELS_URL);
    if (!res.ok) return db;
    const json = (await res.json()) as { data?: Array<Record<string, any>> };
    for (const raw of json.data ?? []) {
      const id = String(raw.id ?? "").trim().toLowerCase();
      if (!id) continue;
      const ctx = pickNumber(raw.context_length);
      const maxOut = pickNumber(raw.top_provider?.max_completion_tokens);
      if (ctx) {
        // Extract reasoning
        const reasoning = pickBoolean(
          raw.reasoning,
          raw.supports_reasoning,
          raw.supports_reasoning_effort,
          raw.capabilities?.reasoning,
          raw.features?.reasoning,
        );

        // Extract input modalities
        const modalities = [
          ...(Array.isArray(raw.input_modalities) ? raw.input_modalities : []),
          ...(Array.isArray(raw.modalities) ? raw.modalities : []),
        ].map((v) => String(v).toLowerCase());
        const supportsImage =
          modalities.some((v) => v.includes("image") || v.includes("vision")) ||
          pickBoolean(raw.supports_image, raw.supports_vision, raw.capabilities?.vision, raw.capabilities?.image);
        const input = supportsImage ? ["text", "image"] : ["text"];

        // Extract pricing (per-token string → per-million-token number)
        let pricing: { input: number; output: number; cacheRead?: number; cacheWrite?: number } | undefined;
        if (raw.pricing?.prompt != null || raw.pricing?.completion != null) {
          const promptPerToken = parseFloat(String(raw.pricing?.prompt ?? "0"));
          const completionPerToken = parseFloat(String(raw.pricing?.completion ?? "0"));
          if (Number.isFinite(promptPerToken) && Number.isFinite(completionPerToken)) {
            pricing = {
              input: promptPerToken * 1_000_000,
              output: completionPerToken * 1_000_000,
            };
            const cacheReadPerToken = parseFloat(String(raw.pricing?.input_cache_read ?? ""));
            if (Number.isFinite(cacheReadPerToken)) {
              pricing.cacheRead = cacheReadPerToken * 1_000_000;
            }
            const cacheWritePerToken = parseFloat(String(raw.pricing?.input_cache_write ?? ""));
            if (Number.isFinite(cacheWritePerToken)) {
              pricing.cacheWrite = cacheWritePerToken * 1_000_000;
            }
          }
        }

        const entry: OpenRouterModelMeta = {
          contextWindow: ctx,
          maxTokens: maxOut ?? DEFAULT_MAX_TOKENS,
          reasoning: reasoning || undefined,
          input,
          pricing,
        };

        // Store under full ID (e.g. "deepseek/deepseek-v4-flash")
        db.set(id, entry);
        // Also store under short ID (e.g. "deepseek-v4-flash") for local providers
        const slash = id.indexOf("/");
        if (slash > 0) {
          db.set(id.slice(slash + 1), entry);
        }
      }
    }
  } catch {}
  if (db.size > 0) {
    _openRouterCache = { data: db, fetchedAt: Date.now() };
  }
  return db;
}

async function updateModelLimitsFromApi(ctx: ExtensionContext, cfg: PConfig, pname: string, indexes: number[]): Promise<void> {
  const models = cfg.models ?? [];
  if (models.length === 0) return;

  ctx.ui.notify("Fetching model limits...", "info");

  // Build lookup from provider's own discovery
  const discovered = new Map<string, DiscoveredModel>();
  try {
    const result = await discoverProviderModels(cfg);
    for (const m of result.models) {
      discovered.set(m.id.trim().toLowerCase(), m);
    }
  } catch {}

  // Fetch OpenRouter as universal fallback metadata source (free, no auth)
  const openRouterDb = await fetchOpenRouterLimitsDb();

  let updated = 0;
  const notFoundDefault: string[] = [];
  const notFoundWithLimits: string[] = [];

  for (const idx of indexes) {
    const model = models[idx];
    if (!model) continue;
    const modelKey = model.id.trim().toLowerCase();

    // Try provider's own discovery first
    const providerMatch = discovered.get(modelKey);
    if (providerMatch && providerMatch.limitSource === "detected") {
      let changed = false;
      if (model.contextWindow !== providerMatch.contextWindow) {
        model.contextWindow = providerMatch.contextWindow;
        changed = true;
      }
      if (model.maxTokens !== providerMatch.maxTokens) {
        model.maxTokens = providerMatch.maxTokens;
        changed = true;
      }
      // Sync reasoning (only set to true if discovered says true; never force false)
      if (providerMatch.reasoning && !model.reasoning) {
        model.reasoning = true;
        changed = true;
      }
      // Sync input modalities (only add "image" if discovered says image; never remove)
      if (providerMatch.input.includes("image") && !(model.input ?? []).includes("image")) {
        model.input = Array.from(new Set([...(model.input ?? ["text"]), "image"]));
        changed = true;
      }
      // Sync pricing/cost
      if (providerMatch.pricing) {
        const newCost = { input: providerMatch.pricing.input, output: providerMatch.pricing.output, cacheRead: 0, cacheWrite: 0 };
        if (!model.cost || model.cost.input !== newCost.input || model.cost.output !== newCost.output) {
          model.cost = { ...( model.cost ?? { cacheRead: 0, cacheWrite: 0 }), input: newCost.input, output: newCost.output };
          changed = true;
        }
      } else {
        // Provider didn't have pricing — check OpenRouter for pricing only
        const orPricing = openRouterDb.get(modelKey);
        if (orPricing?.pricing) {
          const newCost = {
            input: orPricing.pricing.input,
            output: orPricing.pricing.output,
            cacheRead: orPricing.pricing.cacheRead ?? 0,
            cacheWrite: orPricing.pricing.cacheWrite ?? 0,
          };
          if (!model.cost || model.cost.input !== newCost.input || model.cost.output !== newCost.output || model.cost.cacheRead !== newCost.cacheRead || model.cost.cacheWrite !== newCost.cacheWrite) {
            model.cost = newCost;
            changed = true;
          }
        }
      }
      if (changed) {
        model.limitSource = "detected";
        updated++;
      }
      continue;
    }

    // Fallback: OpenRouter metadata
    const orMatch = openRouterDb.get(modelKey);
    if (orMatch) {
      let changed = false;
      if (model.contextWindow !== orMatch.contextWindow) {
        model.contextWindow = orMatch.contextWindow;
        changed = true;
      }
      if (model.maxTokens !== orMatch.maxTokens) {
        model.maxTokens = orMatch.maxTokens;
        changed = true;
      }
      // Sync reasoning (only set to true; never force false)
      if (orMatch.reasoning && !model.reasoning) {
        model.reasoning = true;
        changed = true;
      }
      // Sync input modalities (only add "image"; never remove)
      if (orMatch.input?.includes("image") && !(model.input ?? []).includes("image")) {
        model.input = Array.from(new Set([...(model.input ?? ["text"]), "image"]));
        changed = true;
      }
      // Sync pricing/cost
      if (orMatch.pricing) {
        const newCost = {
          input: orMatch.pricing.input,
          output: orMatch.pricing.output,
          cacheRead: orMatch.pricing.cacheRead ?? 0,
          cacheWrite: orMatch.pricing.cacheWrite ?? 0,
        };
        if (!model.cost || model.cost.input !== newCost.input || model.cost.output !== newCost.output || model.cost.cacheRead !== newCost.cacheRead || model.cost.cacheWrite !== newCost.cacheWrite) {
          model.cost = newCost;
          changed = true;
        }
      }
      if (changed) {
        model.limitSource = "detected";
        updated++;
      }
      continue;
    }

    // Only count as "not found" (actionable warning) if the model has no useful limits
    const currentSource = getModelLimitSource(model);
    if (currentSource === "default") {
      notFoundDefault.push(model.id);
    } else {
      notFoundWithLimits.push(model.id);
    }
  }

  const totalNotFound = notFoundDefault.length + notFoundWithLimits.length;

  if (updated > 0) {
    const suffix = totalNotFound > 0 ? ` (${totalNotFound} not found externally)` : "";
    ctx.ui.notify(`Updated metadata for ${updated} model${updated !== 1 ? "s" : ""} from API${suffix}`, "info");
  } else if (notFoundDefault.length > 0) {
    // Models with default limits that couldn't be found — this is a real problem
    const ids = notFoundDefault.join(", ");
    ctx.ui.notify(`No metadata updated \u2014 ${notFoundDefault.length} model${notFoundDefault.length !== 1 ? "s" : ""} not found in provider or OpenRouter: ${ids}`, "warning");
  } else if (notFoundWithLimits.length > 0) {
    // Models not found externally but already have inferred/manual limits — just informational
    const ids = notFoundWithLimits.join(", ");
    ctx.ui.notify(`${notFoundWithLimits.length} model${notFoundWithLimits.length !== 1 ? "s" : ""} not found externally (already have limits): ${ids}`, "info");
  } else {
    ctx.ui.notify("All metadata already up to date", "info");
  }
}

// ═══════════════════════════════════════════════════════════════
//  Overlay Dialog Engine
// ═══════════════════════════════════════════════════════════════

function wrapPlainText(text: string, width: number): string[] {
  const lines: string[] = [];
  for (const rawLine of String(text).split("\n")) {
    if (rawLine.length === 0) { lines.push(""); continue; }
    let rest = rawLine;
    while (visibleWidth(rest) > width) {
      // Binary search for the cut point
      let lo = 1, hi = rest.length, cut = 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        if (visibleWidth(rest.slice(0, mid)) <= width) { cut = mid; lo = mid + 1; }
        else { hi = mid - 1; }
      }
      lines.push(rest.slice(0, cut));
      rest = rest.slice(cut);
    }
    lines.push(rest);
  }
  return lines;
}

function wrapFooterText(footer: string, width: number): string[] {
  const parts = footer.split(/\s+\|\s+/);
  if (parts.length <= 1) return wrapPlainText(footer, width);

  const lines: string[] = [];
  let current = "";

  for (const part of parts) {
    const candidate = current ? `${current} | ${part}` : part;
    if (visibleWidth(candidate) <= width) {
      current = candidate;
      continue;
    }

    if (current) lines.push(current);

    if (visibleWidth(part) > width) {
      lines.push(...wrapPlainText(part, width));
      current = "";
    } else {
      current = part;
    }
  }

  if (current) lines.push(current);
  return lines;
}

function boxLines(theme: Theme, width: number, title: string, body: string[], footer?: string): string[] {
  const pad = (s: string, len: number) => {
    const clipped = visibleWidth(s) > len ? truncateToWidth(s, len) : s;
    const vw = visibleWidth(clipped);
    return clipped + " ".repeat(Math.max(0, len - vw));
  };

  const lines: string[] = [];

  lines.push(theme.fg("border", `╭${"─".repeat(width - 2)}╮`));

  const titlePad = Math.max(1, Math.floor((width - 2 - visibleWidth(title)) / 2));
  lines.push(
    theme.fg("border", "│") +
      pad(" ".repeat(titlePad) + theme.bold(theme.fg("accent", title)), width - 2) +
      theme.fg("border", "│"),
  );

  lines.push(theme.fg("border", `├${"─".repeat(width - 2)}┤`));

  // Blank spacer
  lines.push(theme.fg("border", "│") + pad("", width - 2) + theme.fg("border", "│"));

  // Body
  for (const row of body) {
    const content = row ? theme.fg("text", "  " + row) : "    ";
    lines.push(theme.fg("border", "│") + pad(content, width - 2) + theme.fg("border", "│"));
  }

  // Blank spacer
  lines.push(theme.fg("border", "│") + pad("", width - 2) + theme.fg("border", "│"));

  // Footer. Wrap on command separators instead of truncating so dense
  // shortcut hints stay readable on narrower terminals.
  if (footer) {
    const footerWidth = Math.max(12, width - 6);
    const footerLines = wrapFooterText(footer, footerWidth);
    for (const footerLine of footerLines) {
      const fPad = Math.max(1, Math.floor((width - 2 - visibleWidth(footerLine)) / 2));
      lines.push(
        theme.fg("border", "│") +
          pad(" ".repeat(fPad) + theme.fg("dim", footerLine), width - 2) +
          theme.fg("border", "│"),
      );
    }
  }

  lines.push(theme.fg("border", `╰${"─".repeat(width - 2)}╯`));

  return lines;
}

async function overlayActionInfo(
  ctx: ExtensionContext,
  title: string,
  content: string[] | string,
  actions: Array<{ key: string; label: string }>,
): Promise<string> {
  return ctx.ui.custom<string>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let scroll = 0;
    const rawLines = Array.isArray(content) ? content : String(content).split("\n");
    let lastWrappedTotal = rawLines.length;
    const maxVisibleRows = 18;
    const actionKeys = new Set(actions.map((a) => a.key.toLowerCase()));

    function handleInput(data: string) {
      const maxScroll = Math.max(0, lastWrappedTotal - maxVisibleRows);
      if (matchesKey(data, "escape") || data.toLowerCase() === "q") {
        done("esc");
        return;
      }
      if ((matchesKey(data, "return") || matchesKey(data, "enter")) && actionKeys.has("enter")) {
        done("enter");
        return;
      }
      const lower = data.toLowerCase();
      if (lower.length === 1 && actionKeys.has(lower)) {
        done(lower);
        return;
      }
      if (matchesKey(data, "up")) { scroll = Math.max(0, scroll - 1); tui.requestRender(); return; }
      if (matchesKey(data, "down")) { scroll = Math.min(maxScroll, scroll + 1); tui.requestRender(); return; }
      if (matchesKey(data, "pageup")) { scroll = Math.max(0, scroll - maxVisibleRows); tui.requestRender(); return; }
      if (matchesKey(data, "pagedown")) { scroll = Math.min(maxScroll, scroll + maxVisibleRows); tui.requestRender(); return; }
    }

    function render(width: number): string[] {
      const boxWidth = Math.min(100, width - 4);
      const textWidth = Math.max(20, boxWidth - 8);
      const wrapped = rawLines.flatMap((line) => wrapPlainText(line, textWidth));
      lastWrappedTotal = wrapped.length;
      const maxScroll = Math.max(0, wrapped.length - maxVisibleRows);
      scroll = Math.max(0, Math.min(scroll, maxScroll));
      const visible = wrapped.slice(scroll, scroll + maxVisibleRows);
      const body = [
        theme.fg("dim", `Showing ${wrapped.length ? scroll + 1 : 0}-${scroll + visible.length} of ${wrapped.length}`),
        "",
        ...visible.map((line) => theme.fg("text", line)),
      ];
      const footer = ["↑↓ scroll", ...actions.map((a) => a.label)].join("  |  ");
      return boxLines(theme, boxWidth, title, body, footer);
    }

    return { render, handleInput };
  }, { overlay: true });
}

async function overlayInfo(ctx: ExtensionContext, title: string, content: string[] | string): Promise<void> {
  await ctx.ui.custom<void>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let scroll = 0;
    const rawLines = Array.isArray(content) ? content : String(content).split("\n");
    // wrappedLines is lazily computed in render() since it depends on width;
    // cache the last result so handleInput can use the correct total.
    let lastWrappedTotal = rawLines.length;
    const maxVisibleRows = 18;

    function handleInput(data: string) {
      const maxScroll = Math.max(0, lastWrappedTotal - maxVisibleRows);
      if (matchesKey(data, "escape") || matchesKey(data, "return") || matchesKey(data, "enter") || data.toLowerCase() === "q") {
        done();
        return;
      }
      if (matchesKey(data, "up")) { scroll = Math.max(0, scroll - 1); tui.requestRender(); return; }
      if (matchesKey(data, "down")) { scroll = Math.min(maxScroll, scroll + 1); tui.requestRender(); return; }
      if (matchesKey(data, "pageup")) { scroll = Math.max(0, scroll - maxVisibleRows); tui.requestRender(); return; }
      if (matchesKey(data, "pagedown")) { scroll = Math.min(maxScroll, scroll + maxVisibleRows); tui.requestRender(); return; }
    }

    function render(width: number): string[] {
      const boxWidth = Math.min(100, width - 4);
      const textWidth = Math.max(20, boxWidth - 8);
      const wrapped = rawLines.flatMap((line) => wrapPlainText(line, textWidth));
      lastWrappedTotal = wrapped.length;
      const maxScroll = Math.max(0, wrapped.length - maxVisibleRows);
      scroll = Math.max(0, Math.min(scroll, maxScroll));
      const visible = wrapped.slice(scroll, scroll + maxVisibleRows);
      const body = [
        theme.fg("dim", `Showing ${wrapped.length ? scroll + 1 : 0}-${scroll + visible.length} of ${wrapped.length}`),
        "",
        ...visible.map((line) => theme.fg("text", line)),
      ];
      return boxLines(theme, boxWidth, title, body, "↑↓ scroll  |  PgUp/PgDn  |  Enter/Q/Esc close");
    }

    return { render, handleInput };
  }, { overlay: true });
}

// ── Menu ──────────────────────────────────────────────

async function overlayMenu(
  ctx: ExtensionContext,
  title: string,
  items: { label: string; action: string }[],
  opts?: { initialIndex?: number },
): Promise<string | undefined> {
  return ctx.ui.custom<string | undefined>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let sel = Math.max(0, Math.min(opts?.initialIndex ?? 0, items.length - 1));
    let query = "";
    let searching = false;

    function filteredItems() {
      const q = query.trim().toLowerCase();
      const mapped = items.map((item, index) => ({ ...item, index }));
      if (!q) return mapped;
      return mapped.filter((item) => item.label.toLowerCase().includes(q));
    }

    function clampSelection() {
      const filtered = filteredItems();
      sel = Math.max(0, Math.min(sel, Math.max(0, filtered.length - 1)));
      return filtered;
    }

    function handleSearchInput(data: string): boolean {
      if (!searching) return false;
      if (matchesKey(data, "escape")) {
        searching = false;
        query = "";
        sel = 0;
        tui.requestRender();
        return true;
      }
      if (matchesKey(data, "backspace")) {
        query = query.slice(0, -1);
        sel = 0;
        tui.requestRender();
        return true;
      }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) {
        searching = false;
        tui.requestRender();
        return true;
      }
      if (data.length === 1 && data >= " ") {
        query += data;
        sel = 0;
        tui.requestRender();
        return true;
      }
      return false;
    }

    function handleInput(data: string) {
      if (handleSearchInput(data)) return;
      const filtered = clampSelection();

      if (matchesKey(data, "escape")) { done(undefined); return; }
      if (data === "/") { searching = true; query = ""; sel = 0; tui.requestRender(); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) {
        const item = filtered[sel];
        if (item) done(item.action);
        return;
      }
      if (matchesKey(data, "up")) { sel = Math.max(0, sel - 1); tui.requestRender(); }
      else if (matchesKey(data, "down")) { sel = Math.min(filtered.length - 1, sel + 1); tui.requestRender(); }
    }

    function render(width: number): string[] {
      const filtered = clampSelection();
      const body: string[] = [];
      if (searching || query) {
        body.push(theme.fg("dim", `Filter: /${query}${searching ? "_" : ""}  (${filtered.length}/${items.length})`));
        body.push("");
      }

      if (filtered.length === 0) {
        body.push(theme.fg("warning", "No matches"));
      } else {
        body.push(...filtered.map((it, i) => {
          const arrow = i === sel ? theme.fg("accent", "▶  ") : "    ";
          const label = i === sel ? theme.fg("accent", it.label) : theme.fg("text", it.label);
          return arrow + label;
        }));
      }

      return boxLines(
        theme,
        Math.min(68, width - 4),
        title,
        body,
        searching ? "type filter  |  Enter keep  |  Esc clear" : "↑↓ navigate  |  / filter  |  Enter select  |  Esc cancel",
      );
    }

    return { render, handleInput };
  }, { overlay: true });
}

// ── Input ─────────────────────────────────────────────

async function overlayInput(
  ctx: ExtensionContext,
  title: string,
  hint: string,
  opts?: { mask?: boolean; cleanSecret?: boolean },
): Promise<string | undefined> {
  return ctx.ui.custom<string | undefined>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let text = "";
    let cursor = 0;
    let viewStart = 0;
    const mask = opts?.mask ?? false;
    const pendingInputEscape = { value: "" };

    function visibleText(value: string): string {
      return mask ? "•".repeat(value.length) : value;
    }

    const INPUT_MAX_LENGTH = 4096;

    function insertText(value: string) {
      if (!value) return;
      const clean = sanitizeOverlayInputChunk(value, pendingInputEscape);
      if (!clean) return;
      const remaining = INPUT_MAX_LENGTH - text.length;
      if (remaining <= 0) return;
      const clamped = clean.length > remaining ? clean.slice(0, remaining) : clean;
      text = text.slice(0, cursor) + clamped + text.slice(cursor);
      cursor += clamped.length;
      tui.requestRender();
    }

    function deleteWordBackward() {
      if (cursor <= 0) return;
      let start = cursor;
      while (start > 0 && /\s/.test(text[start - 1]!)) start--;
      while (start > 0 && !/\s/.test(text[start - 1]!)) start--;
      text = text.slice(0, start) + text.slice(cursor);
      cursor = start;
      tui.requestRender();
    }

    function deleteWordForward() {
      if (cursor >= text.length) return;
      let end = cursor;
      while (end < text.length && /\s/.test(text[end]!)) end++;
      while (end < text.length && !/\s/.test(text[end]!)) end++;
      text = text.slice(0, cursor) + text.slice(end);
      tui.requestRender();
    }

    function moveWordBackward() {
      let next = cursor;
      while (next > 0 && /\s/.test(text[next - 1]!)) next--;
      while (next > 0 && !/\s/.test(text[next - 1]!)) next--;
      cursor = next;
      tui.requestRender();
    }

    function moveWordForward() {
      let next = cursor;
      while (next < text.length && /\s/.test(text[next]!)) next++;
      while (next < text.length && !/\s/.test(text[next]!)) next++;
      cursor = next;
      tui.requestRender();
    }

    function finishInput() {
      const value = opts?.cleanSecret ? cleanSecretInput(text) : text.trim();
      // Return "" for empty Enter (user accepted empty), undefined only for Esc (cancel)
      done(value);
    }

    function handleInput(data: string) {
      if (matchesKey(data, "escape")) { done(undefined); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) { finishInput(); return; }
      if (matchesKey(data, "home") || matchesKey(data, "ctrl+a")) { cursor = 0; tui.requestRender(); }
      else if (matchesKey(data, "end") || matchesKey(data, "ctrl+e")) { cursor = text.length; tui.requestRender(); }
      else if (matchesKey(data, "alt+left")) { moveWordBackward(); }
      else if (matchesKey(data, "alt+right")) { moveWordForward(); }
      else if (matchesKey(data, "alt+backspace") || matchesKey(data, "ctrl+backspace") || matchesKey(data, "ctrl+w")) {
        deleteWordBackward();
      } else if (matchesKey(data, "alt+delete") || matchesKey(data, "alt+d")) {
        deleteWordForward();
      } else if (matchesKey(data, "backspace")) {
        if (cursor > 0) { text = text.slice(0, cursor - 1) + text.slice(cursor); cursor--; tui.requestRender(); }
      } else if (matchesKey(data, "left")) { cursor = Math.max(0, cursor - 1); tui.requestRender(); }
      else if (matchesKey(data, "right")) { cursor = Math.min(text.length, cursor + 1); tui.requestRender(); }
      else if (!matchesKey(data, "up") && !matchesKey(data, "down")) {
        insertText(data);
      }
    }

    function render(width: number): string[] {
      const boxWidth = Math.min(68, width - 4);
      const prefix = "  >  ";
      const fieldWidth = Math.max(8, boxWidth - 4 - visibleWidth(prefix));
      const body: string[] = [];

      if (text.length === 0) {
        const hintText = hint.slice(0, Math.max(0, fieldWidth - 1));
        body.push("");
        body.push(theme.fg("text", prefix) + "\x1b[7m \x1b[27m" + theme.fg("dim", hintText));
        body.push("");
      } else {
        const shown = visibleText(text);
        if (cursor < viewStart) viewStart = cursor;
        if (cursor >= viewStart + fieldWidth) viewStart = cursor - fieldWidth + 1;
        viewStart = Math.max(0, Math.min(viewStart, Math.max(0, shown.length - fieldWidth)));

        const cursorInView = cursor - viewStart;
        const view = shown.slice(viewStart, viewStart + fieldWidth);
        const before = view.slice(0, cursorInView);
        const curChar = cursor < shown.length ? shown[cursor]! : " ";
        const after = cursor < shown.length ? view.slice(cursorInView + 1) : "";
        const line = theme.fg("text", prefix + before + "\x1b[7m" + curChar + "\x1b[27m" + after);
        body.push("");
        body.push(line);
        body.push("");
      }
      return boxLines(
        theme,
        boxWidth,
        title,
        body,
        mask
          ? "Paste | Alt+←/→ move | Alt+Bksp del | Hidden | Enter"
          : "Paste | Alt+←/→ move | Alt+Bksp del | Enter | Esc",
      );
    }

    return { render, handleInput };
  }, { overlay: true });
}

// ── Confirm ───────────────────────────────────────────

async function overlayConfirm(ctx: ExtensionContext, title: string, message: string, opts?: { defaultNo?: boolean }): Promise<boolean> {
  const result = await ctx.ui.custom<string | undefined>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let sel = opts?.defaultNo ? 1 : 0;

    function handleInput(data: string) {
      if (matchesKey(data, "escape")) { done(undefined); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) { done(sel === 0 ? "yes" : "no"); return; }
      if (matchesKey(data, "up") || matchesKey(data, "left")) { sel = Math.max(0, sel - 1); tui.requestRender(); }
      else if (matchesKey(data, "down") || matchesKey(data, "right")) { sel = Math.min(1, sel + 1); tui.requestRender(); }
    }

    function render(width: number): string[] {
      const yesText = " Yes  ";
      const noText  = " No   ";
      const maxLineWidth = Math.min(48, width - 10);
      const messageLines = (typeof message === "string" ? message : String(message)).split("\n").flatMap(
        (line) => [truncatePlain(line, maxLineWidth)]
      );
      const body: string[] = [
        "",
        ...messageLines.map((l) => `  ${theme.fg("text", l)}`),
        "",
        (sel === 0 ? theme.fg("accent", "▶") : " ") + theme.fg("success", yesText),
        (sel === 1 ? theme.fg("accent", "▶") : " ") + theme.fg("error",  noText),
        "",
      ];
      return boxLines(theme, Math.min(56, width - 4), title, body, "←→ select  |  Enter confirm  |  Esc cancel");
    }

    return { render, handleInput };
  }, { overlay: true });

  return result === "yes";
}

// ── Select ────────────────────────────────────────────

async function overlaySelect(
  ctx: ExtensionContext,
  title: string,
  opts: string[],
  defaultValue?: string,
): Promise<string | undefined> {
  const items = opts.map((v) => ({ label: v, action: v }));
  const initialIndex = defaultValue ? Math.max(0, opts.indexOf(defaultValue)) : 0;
  return overlayMenu(ctx, title, items, { initialIndex });
}

function statusIcon(status?: { ok: boolean }): string {
  if (!status) return "?";
  return status.ok ? "✓" : "✗";
}

function modelCapabilities(model: PModel): string {
  const input = model.input?.includes("image") ? "IMG" : "TXT";
  const level = normalizeThinkingLevel(model.defaultReasoningLevel);
  const reasoning = model.reasoning
    ? (level ? `R:${level}` : "R")
    : "-";
  return `[${reasoning}] [${input}]`;
}

function modelSearchText(model: PModel): string {
  return [
    model.id,
    model.name,
    model.reasoning ? "reasoning" : "",
    model.input?.includes("image") ? "image vision" : "text",
    model.contextWindow,
    model.maxTokens,
    getModelLimitSource(model),
  ].filter((v) => v !== undefined && v !== null).join(" ").toLowerCase();
}

function toggleModelImageInput(model: PModel): void {
  const current = model.input ?? ["text"];
  model.input = current.includes("image") ? ["text"] : ["text", "image"];
}

function removeModelIndexes(cfg: PConfig, indexes: number[]): number {
  const unique = [...new Set(indexes)].filter((i) => i >= 0 && i < (cfg.models?.length ?? 0));
  unique.sort((a, b) => b - a);
  for (const index of unique) cfg.models?.splice(index, 1);
  return unique.length;
}

function applyToModelIndexes(cfg: PConfig, indexes: number[], fn: (model: PModel) => void): number {
  const unique = [...new Set(indexes)].filter((i) => i >= 0 && i < (cfg.models?.length ?? 0));
  for (const index of unique) {
    const model = cfg.models?.[index];
    if (model) fn(model);
  }
  return unique.length;
}

function formatModelRow(model: PModel, width: number): string {
  const name = model.name ?? model.id;
  const showId = name !== model.id;
  const ctx = model.contextWindow ?? "-";
  const out = model.maxTokens ?? "-";
  const source = autoOnlyModels.has(model) ? "auto" : getModelLimitSource(model);
  const flags = `${modelCapabilities(model)} ctx ${ctx} out ${out} ${source}`;
  const text = showId ? `${name}  (${model.id})` : name;
  const maxTextWidth = Math.max(12, width - visibleWidth(flags) - 3);
  return `${truncatePlain(text, maxTextWidth)}  ${flags}`;
}

function truncatePlain(text: string, width: number): string {
  if (visibleWidth(text) <= width) return text;
  if (width <= 1) return "…";
  let out = "";
  for (const ch of text) {
    if (visibleWidth(out + ch) > width - 1) break;
    out += ch;
  }
  return `${out}…`;
}

function formatProviderHealthLabel(name: string, cfg: PConfig): string {
  const h = providerHealth.get(name);
  if (cfg.autoDiscover) {
    const live = getEffectiveModels(name, cfg).length;
    const overrides = cfg.models?.length ?? 0;
    const modelLabel = overrides > 0 ? `${live} live (${overrides} override${overrides !== 1 ? "s" : ""})` : `${live} live (auto)`;
    return `Health: discovery ${statusIcon(h?.discovery)} | chat ${statusIcon(h?.chat)} | ${modelLabel}`;
  }
  const mc = cfg.models?.length ?? 0;
  return `Health: discovery ${statusIcon(h?.discovery)} | chat ${statusIcon(h?.chat)} | ${mc} model${mc !== 1 ? "s" : ""}`;
}

async function showProviderHealth(ctx: ExtensionContext, name: string, cfg: PConfig): Promise<void> {
  const h = providerHealth.get(name);
  const discovery = h?.discovery;
  const chat = h?.chat;
  const liveCount = getEffectiveModels(name, cfg).length;
  const overrideCount = cfg.models?.length ?? 0;
  await overlayInfo(ctx, `Provider health: ${name}`, [
    `Provider: ${name}`,
    `Base URL: ${cfg.baseUrl ?? "-"}`,
    `API: ${apiFmt(cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl))}`,
    `Auto-discover: ${cfg.autoDiscover ? "ON (in-memory on startup + refreshModels)" : "OFF (static models.json)"}`,
    cfg.autoDiscover
      ? `Models live: ${liveCount} (${overrideCount} static override${overrideCount !== 1 ? "s" : ""})`
      : `Models configured: ${overrideCount}`,
    `API key: ${cfg.apiKey ? "set" : "not set"}`,
    "",
    `Discovery: ${statusIcon(discovery)} ${discovery?.message ?? "not checked"}`,
    discovery?.endpoint ? `Discovery endpoint: ${discovery.endpoint}` : "",
    discovery?.checkedAt ? `Discovery checked: ${new Date(discovery.checkedAt).toLocaleString()}` : "",
    "",
    `Chat: ${statusIcon(chat)} ${chat?.message ?? "not checked"}`,
    chat?.endpoint ? `Chat endpoint: ${chat.endpoint}` : "",
    chat?.model ? `Chat model: ${chat.model}` : "",
    chat?.checkedAt ? `Chat checked: ${new Date(chat.checkedAt).toLocaleString()}` : "",
  ].filter(Boolean));
}

async function overlayModelManager(ctx: ExtensionContext, title: string, models: PModel[]): Promise<ModelManagerResult> {
  return ctx.ui.custom<ModelManagerResult>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let sel = 0;
    let scroll = 0;
    let query = "";
    let searching = false;
    const selected = new Set<number>();
    const maxVisibleRows = 12;
    let sortMode: "none" | "name" | "contextWindow" | "reasoning" | "limitSource" = "none";
    let _sortCache: { filtered: Array<{model: PModel, index: number}>; mode: string; result: Array<{model: PModel, index: number}> } | undefined;

    function filteredModels() {
      const q = query.trim().toLowerCase();
      return models
        .map((model, index) => ({ model, index }))
        .filter(({ model }) => !q || modelSearchText(model).includes(q));
    }

    function sortedModels(filtered: Array<{model: PModel, index: number}>) {
      if (sortMode === "none") return filtered;
      if (_sortCache && _sortCache.filtered === filtered && _sortCache.mode === sortMode) return _sortCache.result;
      const result = [...filtered].sort((a, b) => {
        switch (sortMode) {
          case "name": return (a.model.name ?? a.model.id).localeCompare(b.model.name ?? b.model.id);
          case "contextWindow": return (b.model.contextWindow ?? 0) - (a.model.contextWindow ?? 0);
          case "reasoning": return (b.model.reasoning ? 1 : 0) - (a.model.reasoning ? 1 : 0);
          case "limitSource": return getModelLimitSource(a.model).localeCompare(getModelLimitSource(b.model));
          default: return 0;
        }
      });
      _sortCache = { filtered, mode: sortMode, result };
      return result;
    }

    function displayModels() {
      return sortedModels(filteredModels());
    }

    function selectedOrCurrentIndexes(): number[] {
      const display = clampScroll();
      if (selected.size > 0) return [...selected].filter((i) => i >= 0 && i < models.length);
      const current = display[sel];
      return current ? [current.index] : [];
    }

    function clampScroll() {
      const display = displayModels();
      sel = Math.max(0, Math.min(sel, Math.max(0, display.length - 1)));
      const maxScroll = Math.max(0, display.length - maxVisibleRows);
      scroll = Math.max(0, Math.min(scroll, maxScroll));
      if (sel < scroll) scroll = sel;
      if (sel >= scroll + maxVisibleRows) scroll = sel - maxVisibleRows + 1;
      for (const index of [...selected]) if (index < 0 || index >= models.length) selected.delete(index);
      return display;
    }

    function toggleCurrent() {
      const current = clampScroll()[sel];
      if (!current) return;
      if (selected.has(current.index)) selected.delete(current.index);
      else selected.add(current.index);
      tui.requestRender();
    }

    function selectAll() {
      const display = displayModels();
      if (selected.size === display.length) {
        selected.clear();
      } else {
        selected.clear();
        for (const { index } of display) selected.add(index);
      }
      tui.requestRender();
    }

    function finishForCurrent(action: "edit" | "test" | "duplicate") {
      const current = clampScroll()[sel];
      if (!current) {
        if (models.length === 0) ctx.ui.notify("No models \u2014 press A to add or D to discover", "warning");
        return;
      }
      if (action === "duplicate") {
        done({ action: "duplicate", index: current.index });
      } else {
        done({ action, index: current.index });
      }
    }

    function finishForIndexes(action: "remove" | "toggleReasoning" | "toggleImage" | "autoFillLimits" | "updateLimitsFromApi" | "setReasoningLevel" | "batchContextWindow") {
      const indexes = selectedOrCurrentIndexes();
      if (indexes.length === 0) return;
      done({ action, indexes });
    }

    function cycleSortMode() {
      const modes: Array<"none" | "name" | "contextWindow" | "reasoning" | "limitSource"> = ["none", "name", "contextWindow", "reasoning", "limitSource"];
      const currentIdx = modes.indexOf(sortMode);
      sortMode = modes[(currentIdx + 1) % modes.length]!;
      sel = 0;
      scroll = 0;
      tui.requestRender();
    }

    function handleSearchInput(data: string): boolean {
      if (!searching) return false;
      if (matchesKey(data, "escape")) { searching = false; query = ""; sel = 0; scroll = 0; tui.requestRender(); return true; }
      if (matchesKey(data, "backspace")) { query = query.slice(0, -1); sel = 0; scroll = 0; tui.requestRender(); return true; }
      if (matchesKey(data, "return") || matchesKey(data, "enter")) { searching = false; tui.requestRender(); return true; }
      if (data.length === 1 && data >= " ") { query += data; sel = 0; scroll = 0; tui.requestRender(); return true; }
      return false;
    }

    function handleInput(data: string) {
      if (handleSearchInput(data)) return;
      const display = clampScroll();
      if (matchesKey(data, "escape")) { done({ action: "back" }); return; }
      if (data === "/") { searching = true; query = ""; sel = 0; scroll = 0; tui.requestRender(); return; }
      if (matchesKey(data, "up")) { sel = Math.max(0, sel - 1); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "down")) { sel = Math.min(display.length - 1, sel + 1); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "pageup")) { sel = Math.max(0, sel - maxVisibleRows); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "pagedown")) { sel = Math.min(display.length - 1, sel + maxVisibleRows); clampScroll(); tui.requestRender(); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter") || data.toLowerCase() === "e") { finishForCurrent("edit"); return; }
      if (data === " ") { toggleCurrent(); return; }
      if (data === "*" || matchesKey(data, "ctrl+a")) { selectAll(); return; }
      if (data.toLowerCase() === "a") { done({ action: "add" }); return; }
      if (data.toLowerCase() === "d") { done({ action: "discover" }); return; }
      if (data.toLowerCase() === "t") { finishForCurrent("test"); return; }
      if (data.toLowerCase() === "r") { finishForIndexes("toggleReasoning"); return; }
      if (data.toLowerCase() === "i") { finishForIndexes("toggleImage"); return; }
      if (data.toLowerCase() === "l") { finishForIndexes("autoFillLimits"); return; }
      if (data.toLowerCase() === "u") { finishForIndexes("updateLimitsFromApi"); return; }
      if (data.toLowerCase() === "k") { finishForIndexes("setReasoningLevel"); return; }
      if (data.toLowerCase() === "w") { finishForIndexes("batchContextWindow"); return; }
      if (data.toLowerCase() === "p") { finishForCurrent("duplicate"); return; }
      if (data.toLowerCase() === "s") { cycleSortMode(); return; }
      if (data.toLowerCase() === "x" || matchesKey(data, "delete")) { finishForIndexes("remove"); return; }
      if (data === "?") { done({ action: "help" }); return; }
    }

    function render(width: number): string[] {
      const display = clampScroll();
      const boxWidth = Math.min(110, width - 4);
      const rowWidth = Math.max(20, boxWidth - 12);
      const visible = display.slice(scroll, scroll + maxVisibleRows);
      const hiddenAbove = scroll;
      const hiddenBelow = Math.max(0, display.length - (scroll + visible.length));
      const showStart = display.length ? scroll + 1 : 0;
      const showEnd = scroll + visible.length;
      const sortLabel = sortMode === "none" ? "" : ` | sort: ${sortMode}`;
      const body: string[] = [
        theme.fg("dim", `${models.length} model${models.length !== 1 ? "s" : ""} | ${selected.size} selected | showing ${showStart}-${showEnd} of ${display.length}${sortLabel}`),
        searching || query ? theme.fg("dim", `Filter: /${query}${searching ? "_" : ""}`) : theme.fg("dim", "Press / to filter; S sort; L auto-fills limits; U update from API; K set reasoning level"),
        "",
      ];

      if (hiddenAbove > 0) body.push(theme.fg("dim", `... ${hiddenAbove} more above ...`));
      if (visible.length === 0) body.push(theme.fg("warning", models.length ? "No matches" : "No models configured — press A to add or D to discover"));

      for (const { model, index } of visible) {
        const displayIndex = display.findIndex((item) => item.index === index);
        const isCurrent = displayIndex === sel;
        const marker = selected.has(index) ? "[x]" : "[ ]";
        const arrow = isCurrent ? theme.fg("accent", "▶ ") : "  ";
        const line = `${marker} ${formatModelRow(model, rowWidth)}`;
        body.push(arrow + (isCurrent ? theme.fg("accent", line) : theme.fg("text", line)));
      }

      if (hiddenBelow > 0) body.push(theme.fg("dim", `... ${hiddenBelow} more below ...`));

      return boxLines(
        theme,
        boxWidth,
        title,
        body,
        searching ? "filter | Enter keep | Esc clear" : "↑↓/Pg | Space sel | * all | Enter edit | A add | D disc | U upd | S sort | ? help | Esc back",
      );
    }

    return { render, handleInput };
  }, { overlay: true });
}

async function overlayModelDetail(ctx: ExtensionContext, model: PModel): Promise<ModelDetailResult> {
  return ctx.ui.custom<ModelDetailResult>((tui: TUI, theme: Theme, _kb: KeybindingsManager, done) => {
    let sel = 0;
    const fields: Array<{ label: string; field: "id" | "name" | "input" | "contextWindow" | "maxTokens" }> = [
      { label: "ID", field: "id" },
      { label: "Name", field: "name" },
      { label: "Input", field: "input" },
      { label: "Ctx Window", field: "contextWindow" },
      { label: "Max Tokens", field: "maxTokens" },
    ];

    function finishField() {
      const field = fields[sel]?.field as "id" | "name" | "input" | "contextWindow" | "maxTokens" | undefined;
      if (field) done({ action: "editField", field });
    }

    function handleInput(data: string) {
      if (matchesKey(data, "escape")) { done({ action: "back" }); return; }
      if (matchesKey(data, "up")) { sel = Math.max(0, sel - 1); tui.requestRender(); return; }
      if (matchesKey(data, "down")) { sel = Math.min(fields.length - 1, sel + 1); tui.requestRender(); return; }
      if (matchesKey(data, "return") || matchesKey(data, "enter") || data.toLowerCase() === "e") { finishField(); return; }
      if (data.toLowerCase() === "r") { done({ action: "toggleReasoning" }); return; }
      if (data.toLowerCase() === "i") { done({ action: "toggleImage" }); return; }
      if (data.toLowerCase() === "l") { done({ action: "autoFillLimits" }); return; }
      if (data.toLowerCase() === "k") { done({ action: "setReasoningLevel" }); return; }
      if (data.toLowerCase() === "c") { done({ action: "editCost" }); return; }
      if (data.toLowerCase() === "m") { done({ action: "editThinkingMap" }); return; }
      if (data.toLowerCase() === "t") { done({ action: "test" }); return; }
      if (data.toLowerCase() === "x" || matchesKey(data, "delete")) { done({ action: "remove" }); return; }
    }

    function render(width: number): string[] {
      const boxWidth = Math.min(84, width - 4);
      const costStr = model.cost
        ? `in $${model.cost.input}/M  out $${model.cost.output}/M  cR $${model.cost.cacheRead}/M  cW $${model.cost.cacheWrite}/M`
        : "not set";
      const values: Record<string, string> = {
        id: model.id,
        name: model.name ?? "",
        input: model.input?.join(", ") ?? "text",
        contextWindow: String(model.contextWindow ?? ""),
        maxTokens: String(model.maxTokens ?? ""),
      };
      const body: string[] = [
        theme.fg("dim", `${modelCapabilities(model)} | Reasoning: ${model.reasoning ? (normalizeThinkingLevel(model.defaultReasoningLevel) ?? "global") : "disabled"} | Limits: ${getModelLimitSource(model)}`),
        "",
        ...fields.map((field, i) => {
          const line = `${field.label.padEnd(12)} ${truncatePlain(values[field.field as string] ?? "", 54)}`;
          return (i === sel ? theme.fg("accent", `▶ ${line}`) : theme.fg("text", `  ${line}`));
        }),
        "",
        theme.fg("text", `  Cost         ${costStr}`),
        theme.fg("text", `  ThinkMap     ${model.thinkingLevelMap ? Object.entries(model.thinkingLevelMap).map(([k,v]) => `${k}→${v ?? "null"}`).join(", ") : "(none — xhigh disabled)"}`),
        "",
        theme.fg("dim", "Quick toggles: R reasoning, I image, L limits, K level, C cost, M thinkMap"),
      ];
      return boxLines(theme, boxWidth, `Edit model: ${truncatePlain(model.name ?? model.id, 48)}`, body, "↑↓ field | Enter edit | R/I/L/K/C/M toggles | T test | Del remove | Esc");
    }

    return { render, handleInput };
  }, { overlay: true });
}

// ═══════════════════════════════════════════════════════════════
//  Wizard Flows
// ═══════════════════════════════════════════════════════════════

async function editDefaultThinkingLevel(ctx: ExtensionContext): Promise<void> {
  const settings = loadSettings();
  const current = settings.defaultThinkingLevel ?? "high";
  const opts = [...THINKING_LEVELS];
  const picked = await overlaySelect(ctx, `Default reasoning level (current: ${current})`, opts, current);
  if (!picked || picked === current) return;
  settings.defaultThinkingLevel = picked;
  saveSettings(settings);
  ctx.ui.notify(`Default reasoning level: ${picked}. Models without per-model override use this.`, "info");
}

async function pickReasoningLevelForModel(ctx: ExtensionContext, model: PModel): Promise<void> {
  if (!model.reasoning) {
    ctx.ui.notify(`"${model.name ?? model.id}" not a reasoning model`, "warning");
    return;
  }
  const settings = loadSettings();
  const globalDefault = settings.defaultThinkingLevel ?? "high";
  const current = model.defaultReasoningLevel;
  const opts = [`(global default: ${globalDefault})`, ...THINKING_LEVELS];
  const defaultVal = current && isValidThinkingLevel(current) ? current : opts[0]!;
  const picked = await overlaySelect(
    ctx,
    `Reasoning level: ${model.name ?? model.id}`,
    opts,
    defaultVal,
  );
  if (!picked) return;
  const isDefault = picked.startsWith("(global default");
  model.defaultReasoningLevel = isDefault ? undefined : picked;
  ctx.ui.notify(
    isDefault
      ? `${model.name ?? model.id} reasoning: uses global default (${globalDefault})`
      : `${model.name ?? model.id} reasoning: ${picked}`,
    "info",
  );
}

// Cache settings for main menu display to avoid re-reading file each loop iteration.
let _cachedDefaultThinking: string | undefined;

async function mainLoop(ctx: ExtensionContext, data: PData, snapshot?: string): Promise<MainLoopResult> {
  const provs = data.providers ?? {};
  const names = Object.keys(provs);

  const currentThinking = _cachedDefaultThinking ?? (loadSettings().defaultThinkingLevel ?? "high");
  _cachedDefaultThinking = currentThinking;

  const items: { label: string; action: string }[] = [{ label: "Add new provider", action: "ADD" }];
  for (const n of names) {
    const provCfg = provs[n]!;
    if (provCfg.autoDiscover) {
      const live = getEffectiveModels(n, provCfg).length;
      const overrides = provCfg.models?.length ?? 0;
      const summary = overrides > 0 ? `${live} auto, ${overrides} override${overrides !== 1 ? "s" : ""}` : `${live} auto`;
      items.push({ label: `  ${n}  (${summary})`, action: `EDIT:${n}` });
    } else {
      const mc = provCfg.models?.length ?? 0;
      items.push({ label: `  ${n}  (${mc} model${mc !== 1 ? "s" : ""})`, action: `EDIT:${n}` });
    }
  }
  if (names.length > 0) items.push({ label: "Remove provider", action: "REMOVE" });
  items.push({ label: `Default reasoning level: ${currentThinking}`, action: "THINKING" });
  items.push({ label: "Export providers", action: "EXPORT" });
  items.push({ label: "Import providers", action: "IMPORT" });
  items.push({ label: "Save changes", action: "SAVE" });
  items.push({ label: "Discard & exit", action: "DISCARD" });
  items.push({ label: "Exit", action: "EXIT" });

  const choice = await overlayMenu(ctx, "Custom Providers Setup", items);
  if (!choice) {
    // Esc — confirm if unsaved changes exist
    const dirty = snapshot !== undefined && JSON.stringify(data) !== snapshot;
    if (dirty) {
      const ok = await overlayConfirm(ctx, "Unsaved changes", "Discard unsaved changes and exit?", { defaultNo: true });
      return ok ? "discard" : "continue";
    }
    return "discard";
  }

  switch (choice) {
    case "EXIT":
    case "DISCARD": {
      const ok = await overlayConfirm(ctx, "Discard changes?", "Exit without saving this session's changes?", { defaultNo: true });
      return ok ? "discard" : "continue";
    }
    case "SAVE": return "save";
    case "ADD": await addProvider(ctx, data); return "continue";
    case "REMOVE": await removeProvider(ctx, data); return "continue";
    case "THINKING": await editDefaultThinkingLevel(ctx); _cachedDefaultThinking = undefined; return "continue";
    case "EXPORT": await exportProviders(ctx, data); return "continue";
    case "IMPORT": await importProviders(ctx, data); return "continue";
    default:
      if (choice.startsWith("EDIT:")) { await provMenu(ctx, data, choice.slice(5)); }
      return "continue";
  }
}

async function checkOllamaCloudTier(ctx: ExtensionContext, cfg: PConfig, providerName: string): Promise<void> {
  const configuredModels = cfg.models ?? [];
  if (configuredModels.length === 0) {
    ctx.ui.notify("No models configured — add models first to check their tier", "warning");
    return;
  }

  ctx.ui.notify("Probing Ollama Cloud account tier for configured models...", "info");

  const modelIds = configuredModels.map((m) => m.id);
  const tiers = await probeOllamaCloudTiers(cfg, modelIds);

  const freeModels: string[] = [];
  const proModels: string[] = [];
  const errorModels: string[] = [];
  const unknownModels: string[] = [];

  for (const model of configuredModels) {
    const tier = tiers.get(model.id);
    switch (tier) {
      case "free": freeModels.push(model.name ?? model.id); break;
      case "pro": proModels.push(model.name ?? model.id); break;
      case "error": errorModels.push(model.name ?? model.id); break;
      default: unknownModels.push(model.name ?? model.id); break;
    }
  }

  const lines: string[] = [
    `Ollama Cloud Account Tier Check`,
    `Provider: ${providerName}`,
    `Base URL: ${cfg.baseUrl}`,
    `API Key: ${cfg.apiKey ? "set" : "not set"}`,
    "",
    `\u2705 Free tier (${freeModels.length} models):`,
    ...freeModels.map((m) => `  \u2705 ${m}`),
    ...(freeModels.length === 0 ? ["  (none)"] : []),
    "",
    `\ud83d\udd12 Pro/subscription required (${proModels.length} models):`,
    ...proModels.map((m) => `  \ud83d\udd12 ${m}`),
    ...(proModels.length === 0 ? ["  (none)"] : []),
  ];

  if (errorModels.length > 0) {
    lines.push("", `\u26a0\ufe0f Errored (${errorModels.length}):`);
    lines.push(...errorModels.map((m) => `  \u26a0\ufe0f ${m}`));
  }
  if (unknownModels.length > 0) {
    lines.push("", `? Unknown (${unknownModels.length}):`);
    lines.push(...unknownModels.map((m) => `  ? ${m}`));
  }

  if (proModels.length > 0) {
    lines.push("", "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500");
    lines.push(`${proModels.length} model(s) require an Ollama Pro subscription.`);
    lines.push(`Upgrade at: https://ollama.com/upgrade`);
    lines.push("", "You can remove pro models from your config to avoid");
    lines.push("401 errors, or upgrade your account to use them.");
  }

  await overlayInfo(ctx, `Ollama Cloud Tier: ${providerName}`, lines);

  if (proModels.length > 0) {
    ctx.ui.notify(
      `${freeModels.length} free, ${proModels.length} pro (need subscription) | https://ollama.com/upgrade`,
      "warning",
    );
  } else {
    ctx.ui.notify(`All ${freeModels.length} configured models are available on your account`, "info");
  }
}

async function toggleProviderAutoDiscover(ctx: ExtensionContext, cfg: PConfig, name: string): Promise<void> {
  if (!cfg.autoDiscover) {
    const endpoints = buildModelEndpointCandidates(cfg.baseUrl, cfg.api);
    if (endpoints.length === 0) {
      ctx.ui.notify(`Auto-discover is not supported for ${apiFmt(cfg.api ?? "-")} without a discovery endpoint`, "warning");
      return;
    }
    cfg.autoDiscover = true;
    ctx.ui.notify(`Discovering live models for "${name}"...`, "info");
    const state = await refreshAutoDiscoveredProvider(name, cfg, "ui");
    if (state.error) {
      ctx.ui.notify(`Auto-discover enabled for "${name}", initial fetch failed: ${state.error}`, "warning");
    } else {
      ctx.ui.notify(`Auto-discover ON for "${name}" — ${state.models.length} live model(s) discovered`, "info");
    }

    if ((cfg.models?.length ?? 0) > 0) {
      const choice = await overlaySelect(
        ctx,
        `Existing static models (${cfg.models!.length})`,
        [
          "Clear static list (use pure auto-discover)",
          "Keep as per-model overrides",
        ],
      );
      if (choice?.startsWith("Clear")) {
        cfg.models = undefined;
        ctx.ui.notify(`Cleared static models for "${name}" — upstream catalog will be used directly`, "info");
      }
    }
  } else {
    cfg.autoDiscover = undefined;
    const discovered = autoDiscoveryStates.get(name)?.models ?? [];
    if (discovered.length > 0 && (cfg.models?.length ?? 0) === 0) {
      const freeze = await overlayConfirm(
        ctx,
        "Freeze current models?",
        `Auto-discover is now OFF for "${name}".\nSave the ${discovered.length} currently discovered model(s) into models.json?`,
      );
      if (freeze) {
        cfg.models = discovered.map((d) => discoveredToPModel(d, getAutoThinkingLevelMap(cfg, d.id)));
        ctx.ui.notify(`Saved ${cfg.models.length} model(s) into static config`, "info");
        return;
      }
    }
    ctx.ui.notify(`Auto-discover OFF for "${name}"`, "info");
  }
}

async function postAddProviderSetup(ctx: ExtensionContext, cfg: PConfig, name: string): Promise<void> {
  const canDiscover = buildModelEndpointCandidates(cfg.baseUrl, cfg.api).length > 0;
  if (canDiscover) {
    const mode = await overlaySelect(
      ctx,
      `Model setup for "${name}"`,
      [
        "Enable auto-discover on startup (Recommended)",
        "Discover & save models statically",
        "Add model manually",
        "Skip for now",
      ],
    );
    if (!mode || mode === "Skip for now") return;
    if (mode.startsWith("Enable auto-discover")) {
      cfg.autoDiscover = true;
      cfg.models = undefined;
      ctx.ui.notify(`Auto-discovering live models from "${name}"...`, "info");
      const state = await refreshAutoDiscoveredProvider(name, cfg, "ui");
      if (state.error) {
        ctx.ui.notify(`Auto-discover enabled, initial fetch failed: ${state.error}`, "warning");
      } else {
        ctx.ui.notify(`Auto-discover ON: ${state.models.length} live model(s) ready`, "info");
      }
      return;
    }
    if (mode.startsWith("Discover & save")) {
      await discoverAndAddModels(ctx, cfg, name);
      return;
    }
    if (mode.startsWith("Add model")) {
      await addModel(ctx, cfg, name);
    }
    return;
  }

  const addNow = await overlayConfirm(ctx, "Add first model?", `Add model to "${name}" manually now?`);
  if (addNow) await addModel(ctx, cfg, name);
}

async function provMenu(ctx: ExtensionContext, data: PData, name: string): Promise<void> {
  while (true) {
    const cfg = data.providers?.[name];
    if (!cfg) return;

    const ollama = isOllamaProvider(cfg);
    const ollamaCloud = isOllamaCloudProvider(cfg);
    const enowx = isEnowxProvider(cfg);
    const cliproxy = isCliProxyProvider(cfg);
    const autoOn = Boolean(cfg.autoDiscover);
    const liveCount = getEffectiveModels(name, cfg).length;
    const overrideCount = cfg.models?.length ?? 0;
    const items = [
      { label: formatProviderHealthLabel(name, cfg), action: "HEALTH" },
      ...(enowx ? [{ label: "\u26a1 enowX Labs service info", action: "ENOWX_INFO" }] : []),
      ...(cliproxy ? [{ label: "\ud83d\udcbb CLI Proxy API service info", action: "CLIPROXY_INFO" }] : []),
      ...(ollamaCloud ? [{ label: "\ud83d\udd0d Check account tier (free vs pro)", action: "OLLAMA_TIER" }] : []),
      { label: `Auto-discover on startup: ${autoOn ? "ON" : "OFF"}`, action: "TOGGLE_AUTO" },
      ...(autoOn ? [{ label: "Refresh auto-discovered models now", action: "REFRESH_AUTO" }] : []),
      { label: autoOn ? "Add model override" : "Add model", action: "ADD_MODEL" },
      ...(!autoOn ? [{ label: "Discover models from API", action: "DISCOVER" }] : []),
      ...(ollama && !ollamaCloud ? [{ label: "Pull model from Ollama", action: "OLLAMA_PULL" }] : []),
      { label: "Test discovery endpoint", action: "TEST_DISCOVER" },
      { label: "Test chat completion", action: "TEST_CHAT" },
      {
        label: autoOn
          ? `Manage models (${liveCount} live, ${overrideCount} override${overrideCount !== 1 ? "s" : ""})`
          : "Manage models",
        action: "LIST",
      },
      { label: "Edit config", action: "EDIT_CFG" },
      { label: "Back", action: "BACK" },
    ];

    const choice = await overlayMenu(ctx, `Provider: ${name}`, items);
    if (!choice || choice === "BACK") return;

    switch (choice) {
      case "HEALTH": await showProviderHealth(ctx, name, cfg); break;
      case "ENOWX_INFO": await showEnowxServiceInfo(ctx, cfg, name); break;
      case "CLIPROXY_INFO": await showCliProxyServiceInfo(ctx, cfg, name); break;
      case "OLLAMA_TIER": await checkOllamaCloudTier(ctx, cfg, name); break;
      case "TOGGLE_AUTO": await toggleProviderAutoDiscover(ctx, cfg, name); break;
      case "REFRESH_AUTO": {
        ctx.ui.notify(`Refreshing live models for "${name}"...`, "info");
        const state = await refreshAutoDiscoveredProvider(name, cfg, "ui");
        if (state.error) {
          ctx.ui.notify(`Refresh failed for "${name}": ${state.error}`, "warning");
        } else {
          ctx.ui.notify(`"${name}": ${state.models.length} model(s) discovered via ${state.endpoint}`, "info");
        }
        break;
      }
      case "ADD_MODEL": await addModel(ctx, cfg, name); break;
      case "DISCOVER": await discoverAndAddModels(ctx, cfg, name); break;
      case "OLLAMA_PULL": await ollamaPullModel(ctx, cfg, name); break;
      case "TEST_DISCOVER": await testDiscovery(ctx, cfg, name); break;
      case "TEST_CHAT": await testChatCompletion(ctx, cfg, name); break;
      case "LIST": await manageModels(ctx, cfg, name); break;
      case "EDIT_CFG": await editCfg(ctx, cfg, name); break;
    }
  }
}

async function addProvider(ctx: ExtensionContext, data: PData): Promise<void> {
  const mode = await overlaySelect(ctx, "Add Provider", ["From preset", "Custom"]);
  if (!mode) return;

  if (mode === "From preset") {
    await addProviderFromPreset(ctx, data);
  } else {
    await addProviderCustom(ctx, data);
  }
}

async function addProviderFromPreset(ctx: ExtensionContext, data: PData): Promise<void> {
  const presetItems = PROVIDER_PRESETS.map((p) => ({
    label: `${p.name}  —  ${p.description}`,
    action: p.name,
  }));
  const picked = await overlayMenu(ctx, "Select preset", presetItems);
  if (!picked) return;

  const preset = PROVIDER_PRESETS.find((p) => p.name === picked);
  if (!preset) return;

  // Use preset name, allow override
  const name = await overlayInput(ctx, "Provider name", preset.name);
  if (!name?.trim()) return ctx.ui.notify("Name required", "warning");
  if (data.providers?.[name.trim()]) return ctx.ui.notify(`"${name.trim()}" exists`, "warning");

  let url: string;
  let key: string | undefined;
  const resolvedApi = preset.api;

  if (!preset.needsKey) {
    // Local-first preset (e.g. Ollama, LM Studio) — ask deployment type
    const choices: string[] = [`Local  (${preset.baseUrl})`];
    if (preset.cloudUrl) choices.push(`Cloud  (${preset.cloudUrl})`);
    choices.push("Custom (enter URL)");

    const deployChoice = await overlaySelect(ctx, "Deployment type", choices);
    if (!deployChoice) return; // Esc = abort

    if (deployChoice.startsWith("Local")) {
      // Local: use default URL, no API key needed
      url = preset.baseUrl;
      key = undefined;
    } else if (deployChoice.startsWith("Cloud")) {
      // Cloud: use preset cloud URL, prompt for API key
      url = preset.cloudUrl!;
      const keyRaw = await overlayInput(ctx, "API Key (Enter to skip, Esc to cancel)", "MY_API_KEY", { mask: true, cleanSecret: true });
      if (keyRaw === undefined) return; // Esc = abort
      key = keyRaw.trim() || undefined;
    } else {
      // Custom: prompt for URL, then API key
      const remoteUrl = await overlayInput(ctx, "Custom endpoint URL", preset.cloudUrl ?? "https://");
      if (remoteUrl === undefined) return; // Esc = abort
      if (!remoteUrl.trim()) return ctx.ui.notify("URL required", "warning");
      url = remoteUrl.trim();

      const keyRaw = await overlayInput(ctx, "API Key (Enter to skip, Esc to cancel)", "MY_API_KEY", { mask: true, cleanSecret: true });
      if (keyRaw === undefined) return; // Esc = abort
      key = keyRaw.trim() || undefined;
    }
  } else {
    // Cloud preset (needsKey: true) — existing behavior unchanged
    const urlInput = await overlayInput(ctx, "Base URL (Enter to keep default)", preset.baseUrl);
    if (urlInput === undefined) return; // Esc = abort
    url = urlInput.trim() || preset.baseUrl;

    const isLocal = /localhost|127\.0\.0\.1/.test(url);
    if (preset.needsKey || !isLocal) {
      const keyRaw = await overlayInput(ctx, "API Key (Enter to skip, Esc to cancel)", "MY_API_KEY", { mask: true, cleanSecret: true });
      if (keyRaw === undefined) return; // Esc = abort entire provider add
      key = keyRaw.trim() || undefined;
    }
  }

  // Summary + confirm before committing
  const confirmed = await overlayConfirm(ctx, "Add provider?", [
    `Name:    ${name.trim()}`,
    `URL:     ${url}`,
    `API:     ${apiFmt(resolvedApi)}`,
    `API Key: ${key ? "***" : "(none)"}`,
  ].join("\n"));
  if (!confirmed) {
    ctx.ui.notify("Provider add cancelled", "info");
    return;
  }

  data.providers = data.providers ?? {};
  const newCfg: PConfig = {
    baseUrl: url,
    api: resolvedApi,
    apiKey: key,
    models: [],
  };

  // Auto-apply compat blocks for known providers
  if (isEnowxProvider(newCfg)) {
    newCfg.compat = getEnowxCompatBlock();
    ctx.ui.notify(`Detected enowxai endpoint — compat settings auto-applied`, "info");
  } else if (isCliProxyProvider(newCfg)) {
    newCfg.compat = getCliProxyCompatBlock();
    ctx.ui.notify(`Detected CLI Proxy API endpoint — compat settings auto-applied`, "info");
  } else if (isLlamaCppProvider(newCfg)) {
    newCfg.compat = getLlamaCppCompatBlock();
    ctx.ui.notify(`Detected llama.cpp endpoint — compat settings auto-applied`, "info");
  }

  data.providers[name.trim()] = newCfg;
  ctx.ui.notify(`Provider "${name.trim()}" added (preset: ${preset.name})`, "info");

  await postAddProviderSetup(ctx, data.providers[name.trim()]!, name.trim());
}

async function addProviderCustom(ctx: ExtensionContext, data: PData): Promise<void> {
  const name = await overlayInput(ctx, "Add Provider", "e.g. ollama");
  if (!name?.trim()) return ctx.ui.notify("Name required", "warning");
  if (data.providers?.[name]) return ctx.ui.notify(`"${name}" exists`, "warning");

  const url = await overlayInput(ctx, "Base URL", "http://localhost:11434/v1");
  if (!url?.trim()) return ctx.ui.notify("URL required", "warning");

  // Detect Ollama or llama.cpp pattern in URL for auto-configuration
  const isOllamaUrl = /localhost:11434|127\.0\.0\.1:11434|ollama/i.test(url);
  const isLlamaCppUrl = /localhost:8080|127\.0\.0\.1:8080|llamacpp|llama[._-]?cpp/i.test(url);
  const isEnowxUrl = /enowx|localhost:1430|127\.0\.0\.1:1430/i.test(url);
  const isCliProxyUrl = /localhost:8317|127\.0\.0\.1:8317|cliproxy/i.test(url);

  let resolvedApi: string;
  if (isEnowxUrl) {
    resolvedApi = "openai-completions";
    ctx.ui.notify(`enowX Labs detected — auto-setting API to ${apiFmt(resolvedApi)}`, "info");
  } else if (isCliProxyUrl) {
    resolvedApi = "openai-completions";
    ctx.ui.notify(`CLI Proxy API detected — auto-setting API to ${apiFmt(resolvedApi)}`, "info");
  } else if (isOllamaUrl || isLlamaCppUrl) {
    resolvedApi = "openai-completions";
    ctx.ui.notify(`${isLlamaCppUrl ? "llama.cpp" : "Ollama"} detected — auto-setting API to ${apiFmt(resolvedApi)}`, "info");
  } else {
    const suggestedApi = inferApiFromBaseUrl(url);
    const api = await overlaySelect(
      ctx,
      `Select API Type (suggested: ${apiFmt(suggestedApi)})`,
      API_OPTS.map(apiFmt),
      apiFmt(suggestedApi),
    );
    if (!api) return;
    resolvedApi = API_OPTS.find(a => apiFmt(a) === api) ?? api;
  }

  // Auto-skip API key for Ollama, llama.cpp, and other local providers
  const isLocalProvider = isOllamaUrl || isLlamaCppUrl || (/localhost|127\.0\.0\.1/.test(url) && !/enowx/.test(url) && !/8317/.test(url) && !/cliproxy/.test(url));
  let key: string | undefined;
  if (isLocalProvider) {
    key = undefined;
    const localName = isOllamaUrl ? "Ollama" : isLlamaCppUrl ? "llama.cpp" : "Local provider";
    ctx.ui.notify(`${localName} detected — no API key needed`, "info");
  } else {
    const keyRaw = await overlayInput(ctx, "API Key (Enter to skip, Esc to cancel)", "MY_API_KEY", { mask: true, cleanSecret: true });
    if (keyRaw === undefined) return; // Esc = abort entire provider add
    key = keyRaw.trim() || undefined;
  }

  // Summary + confirm before committing
  const confirmed = await overlayConfirm(ctx, "Add provider?", [
    `Name:    ${name.trim()}`,
    `URL:     ${url.trim()}`,
    `API:     ${apiFmt(resolvedApi)}`,
    `API Key: ${key ? "***" : "(none)"}`,
  ].join("\n"));
  if (!confirmed) {
    ctx.ui.notify("Provider add cancelled", "info");
    return;
  }

  data.providers = data.providers ?? {};
  const newCfg: PConfig = {
    baseUrl: url.trim(),
    api: resolvedApi,
    apiKey: key,
    models: [],
  };

  // Auto-apply compat blocks for known providers
  if (isEnowxProvider(newCfg)) {
    newCfg.compat = getEnowxCompatBlock();
    ctx.ui.notify(`Detected enowxai endpoint — compat settings auto-applied`, "info");
  } else if (isCliProxyProvider(newCfg)) {
    newCfg.compat = getCliProxyCompatBlock();
    ctx.ui.notify(`Detected CLI Proxy API endpoint — compat settings auto-applied`, "info");
  } else if (isLlamaCppProvider(newCfg)) {
    newCfg.compat = getLlamaCppCompatBlock();
    ctx.ui.notify(`Detected llama.cpp endpoint — compat settings auto-applied`, "info");
  }

  data.providers[name] = newCfg;
  ctx.ui.notify(`Provider "${name}" added`, "info");

  await postAddProviderSetup(ctx, data.providers[name]!, name);
}

async function removeProvider(ctx: ExtensionContext, data: PData): Promise<void> {
  const names = Object.keys(data.providers ?? {});
  if (!names.length) return;

  const name = await overlaySelect(ctx, "Remove Provider", names);
  if (!name) return;

  const ok = await overlayConfirm(ctx, "Delete provider?", `Remove "${name}" and all models?`, { defaultNo: true });
  if (ok) {
    delete (data.providers ?? {})[name];
    providerHealth.delete(name);
    autoDiscoveryStates.delete(name);
    ctx.ui.notify(`"${name}" removed`, "info");
  }
}

async function editCompat(ctx: ExtensionContext, cfg: PConfig, name: string): Promise<void> {
  while (true) {
    const compat = cfg.compat ?? {};

    const fields = [
      `supportsStore:              ${compat.supportsStore ?? "(not set)"}`,
      `supportsDeveloperRole:      ${compat.supportsDeveloperRole ?? "(not set)"}`,
      `supportsReasoningEffort:    ${compat.supportsReasoningEffort ?? "(not set)"}`,
      `supportsUsageInStreaming:   ${compat.supportsUsageInStreaming ?? "(not set)"}`,
      `maxTokensField:             ${compat.maxTokensField ?? "(not set)"}`,
      `supportsStrictMode:         ${compat.supportsStrictMode ?? "(not set)"}`,
      `supportsLongCacheRetention: ${compat.supportsLongCacheRetention ?? "(not set)"}`,
      `sendSessionIdHeader:        ${compat.sendSessionIdHeader ?? "(not set)"}`,
      "Auto-apply enowxai defaults",
      "Auto-apply CLI Proxy API defaults",
      "Clear all compat settings",
      "Back",
    ];

    const picked = await overlaySelect(ctx, `Compat: ${name}`, fields);
    if (!picked || picked === "Back") return;

    if (picked === "Auto-apply enowxai defaults") {
      cfg.compat = getEnowxCompatBlock();
      ctx.ui.notify("enowxai compat defaults applied", "info");
      continue;
    }

    if (picked === "Auto-apply CLI Proxy API defaults") {
      cfg.compat = getCliProxyCompatBlock();
      ctx.ui.notify("CLI Proxy API compat defaults applied", "info");
      continue;
    }

    if (picked === "Clear all compat settings") {
      const ok = await overlayConfirm(ctx, "Clear compat?", "Remove all compat settings?");
      if (ok) {
        cfg.compat = undefined;
        ctx.ui.notify("Compat settings cleared", "info");
      }
      return;
    }

    const fieldMatch = picked.match(/^(\w+):/);
    if (!fieldMatch) continue;
    const field = fieldMatch[1] as keyof PCompat;

    if (field === "maxTokensField") {
      const val = await overlayInput(ctx, `${field}`, String(compat.maxTokensField ?? "max_tokens"));
      if (val !== undefined) {
        cfg.compat = cfg.compat ?? {};
        cfg.compat.maxTokensField = val.trim() || undefined;
        ctx.ui.notify(`${field} updated`, "info");
      }
    } else {
      const current = compat[field];
      const opts = ["true", "false", "(unset)"];
      const defaultVal = current === true ? "true" : current === false ? "false" : "(unset)";
      const val = await overlaySelect(ctx, `${field}`, opts, defaultVal);
      if (val) {
        cfg.compat = cfg.compat ?? {};
        if (val === "(unset)") {
          delete (cfg.compat as any)[field];
        } else {
          (cfg.compat as any)[field] = val === "true";
        }
        ctx.ui.notify(`${field} = ${val}`, "info");
      }
    }
  }
}

async function editCfg(ctx: ExtensionContext, cfg: PConfig, name: string): Promise<void> {
  const compatStatus = cfg.compat ? "configured" : "(none)";
  const fields = [
    `Base URL:      ${cfg.baseUrl ?? "-"}`,
    `API:           ${apiFmt(cfg.api ?? "-")}`,
    `API Key:       ${cfg.apiKey ? "***" : "(none)"}`,
    `Auto-discover: ${cfg.autoDiscover ? "ON" : "OFF"}`,
    `Compat:        ${compatStatus}`,
    "Back",
  ];

  const picked = await overlaySelect(ctx, `Edit ${name}`, fields);
  if (!picked || picked === "Back") return;

  const fieldName = picked.startsWith("Base URL")      ? "baseUrl"
                  : picked.startsWith("API:")          ? "api"
                  : picked.startsWith("API Key")       ? "apiKey"
                  : picked.startsWith("Auto-discover") ? "autoDiscover"
                  : picked.startsWith("Compat")        ? "compat"
                  : null;
  if (!fieldName) return;

  if (fieldName === "autoDiscover") {
    await toggleProviderAutoDiscover(ctx, cfg, name);
  } else if (fieldName === "compat") {
    await editCompat(ctx, cfg, name);
  } else if (fieldName === "api") {
    const api = await overlaySelect(ctx, "Select API", API_OPTS.map(apiFmt), apiFmt(cfg.api ?? inferApiFromBaseUrl(cfg.baseUrl)));
    if (api) cfg.api = API_OPTS.find(a => apiFmt(a) === api) ?? api;
    ctx.ui.notify(`${fieldName} updated`, "info");
  } else if (fieldName === "apiKey") {
    const action = await overlaySelect(
      ctx,
      "API Key (Esc to keep current)",
      ["Replace", "Clear"],
    );
    if (!action) return; // Esc = keep current
    if (action === "Clear") {
      cfg.apiKey = undefined;
      ctx.ui.notify("apiKey cleared", "info");
      return;
    }
    const val = await overlayInput(ctx, "API Key", cfg.apiKey ? "paste replacement" : "MY_API_KEY", { mask: true, cleanSecret: true });
    if (val !== undefined) {
      cfg.apiKey = val.trim() || undefined;
      ctx.ui.notify("apiKey updated", "info");
    }
  } else {
    const cur = String(cfg[fieldName as keyof PConfig] ?? "");
    const val = await overlayInput(ctx, "Base URL", cur);
    if (val !== undefined) {
      const newUrl = val.trim() || undefined;
      (cfg as any)[fieldName] = newUrl;
      ctx.ui.notify(`${fieldName} updated`, "info");

      // After URL change, offer to re-detect API type
      if (newUrl && newUrl !== cur.trim()) {
        const newInferred = inferApiFromBaseUrl(newUrl);
        const currentApi = cfg.api ?? inferApiFromBaseUrl(cur);
        if (newInferred !== currentApi) {
          const redetect = await overlayConfirm(ctx, "Re-detect API type?", `API type may need updating.\nCurrent: ${apiFmt(currentApi)}\nSuggested: ${apiFmt(newInferred)}\n\nUpdate API type?`);
          if (redetect) {
            cfg.api = newInferred;
            ctx.ui.notify(`API type updated to ${apiFmt(newInferred)}`, "info");
          }
        }
      }
    }
  }
}

function ensureStaticModelIndex(cfg: PConfig, model: PModel): number {
  cfg.models ??= [];
  const key = model.id.trim().toLowerCase();
  const existing = cfg.models.findIndex((m) => m.id.trim().toLowerCase() === key);
  if (existing >= 0) return existing;
  const clone: PModel = JSON.parse(JSON.stringify(model));
  cfg.models.push(clone);
  return cfg.models.length - 1;
}

async function manageModels(ctx: ExtensionContext, cfg: PConfig, pname: string): Promise<void> {
  if (!cfg.autoDiscover) cfg.models ??= [];

  while (true) {
    const isAuto = Boolean(cfg.autoDiscover);
    const viewModels = isAuto ? getEffectiveModels(pname, cfg) : (cfg.models ??= []);
    const title = isAuto ? `Models: ${pname} (auto-discover)` : `Models: ${pname}`;
    const result = await overlayModelManager(ctx, title, viewModels);

    const resolveEditableIndexes = (indexes: number[]): number[] => {
      if (!isAuto) return indexes;
      const out: number[] = [];
      for (const i of indexes) {
        const m = viewModels[i];
        if (m) out.push(ensureStaticModelIndex(cfg, m));
      }
      return out;
    };

    switch (result.action) {
      case "back":
        return;
      case "help":
        await overlayInfo(ctx, "Model Manager — Keyboard Shortcuts", [
          "Navigation:",
          "  ↑/↓        Move selection up/down",
          "  PgUp/PgDn  Scroll by page",
          "  /          Search/filter models",
          "  S          Cycle sort mode (none/name/contextWindow/reasoning/limitSource)",
          "",
          "Actions:",
          "  Enter / E  Edit selected model (creates override in auto-discover mode)",
          "  Space      Toggle selection (multi-select)",
          "  A          Add a new model manually",
          isAuto ? "  D          Refresh live models from API" : "  D          Discover models from API",
          "  T          Test chat completion",
          "  P          Duplicate current model",
          "",
          "Toggles (apply to selection or current):",
          "  R          Toggle reasoning capability",
          "  I          Toggle image input support",
          "  L          Auto-fill context/token limits",
          "  U          Update limits from live API",
          "  K          Set reasoning level",
          "  W          Batch set context window",
          "",
          "Other:",
          isAuto ? "  X / Del    Remove static override(s) (revert to upstream)" : "  X / Del    Remove selected model(s)",
          "  Esc        Go back",
          "  ?          Show this help",
        ]);
        break;
      case "add":
        await addModel(ctx, cfg, pname);
        break;
      case "discover":
        if (isAuto) {
          ctx.ui.notify(`Refreshing live models for "${pname}"...`, "info");
          const state = await refreshAutoDiscoveredProvider(pname, cfg, "ui");
          if (state.error) {
            ctx.ui.notify(`Refresh failed: ${state.error}`, "warning");
          } else {
            ctx.ui.notify(`Refreshed ${state.models.length} live model(s) from ${state.endpoint}`, "info");
          }
        } else {
          await discoverAndAddModels(ctx, cfg, pname);
        }
        break;
      case "test": {
        const model = viewModels[result.index];
        if (model) await testChatCompletionWithModel(ctx, cfg, pname, model);
        break;
      }
      case "edit": {
        const model = viewModels[result.index];
        if (model) {
          const staticIdx = isAuto ? ensureStaticModelIndex(cfg, model) : result.index;
          await editModelLoop(ctx, cfg, pname, staticIdx);
        }
        break;
      }
      case "remove": {
        if (isAuto) {
          const selected = result.indexes.map((i) => viewModels[i]).filter((m): m is PModel => Boolean(m));
          const staticModels = cfg.models ?? [];
          const overrideIndexes: number[] = [];
          for (const m of selected) {
            const idx = staticModels.findIndex((s) => s.id.trim().toLowerCase() === m.id.trim().toLowerCase());
            if (idx >= 0) overrideIndexes.push(idx);
          }
          if (overrideIndexes.length === 0) {
            ctx.ui.notify("Auto-discovered models come from upstream — turn Auto-discover OFF to remove them", "info");
            break;
          }
          const ok = await overlayConfirm(
            ctx,
            "Remove override(s)?",
            `Remove ${overrideIndexes.length} static override${overrideIndexes.length !== 1 ? "s" : ""} (reverts to upstream defaults)?`,
            { defaultNo: true },
          );
          if (ok) {
            const removed = removeModelIndexes(cfg, overrideIndexes);
            if ((cfg.models?.length ?? 0) === 0) cfg.models = undefined;
            ctx.ui.notify(`Removed ${removed} override${removed !== 1 ? "s" : ""}`, "info");
          }
          break;
        }
        const count = result.indexes.length;
        const ok = await overlayConfirm(ctx, "Remove models?", count === 1 ? `Delete "${cfg.models?.[result.indexes[0] ?? -1]?.name ?? cfg.models?.[result.indexes[0] ?? -1]?.id ?? "model"}"?` : `Delete ${count} selected models?`, { defaultNo: true });
        if (ok) {
          const removed = removeModelIndexes(cfg, result.indexes);
          ctx.ui.notify(`Removed ${removed} model${removed !== 1 ? "s" : ""}`, "info");
        }
        break;
      }
      case "toggleReasoning": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        const changed = applyToModelIndexes(cfg, targetIndexes, (model) => {
          model.reasoning = !(model.reasoning ?? false);
          // Clear orphaned reasoning level when reasoning disabled
          if (!model.reasoning) model.defaultReasoningLevel = undefined;
        });
        ctx.ui.notify(`Toggled reasoning on ${changed} model${changed !== 1 ? "s" : ""}`, "info");
        break;
      }
      case "toggleImage": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        const changed = applyToModelIndexes(cfg, targetIndexes, toggleModelImageInput);
        ctx.ui.notify(`Toggled image input on ${changed} model${changed !== 1 ? "s" : ""}`, "info");
        break;
      }
      case "autoFillLimits": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        let changed = 0;
        const visited = applyToModelIndexes(cfg, targetIndexes, (model) => { if (autoFillModelLimits(model)) changed++; });
        ctx.ui.notify(`Auto-filled limits on ${changed}/${visited} model${visited !== 1 ? "s" : ""}`, "info");
        break;
      }
      case "updateLimitsFromApi": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        await updateModelLimitsFromApi(ctx, cfg, pname, targetIndexes);
        break;
      }
      case "setReasoningLevel": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        const reasoningModels = targetIndexes.map((i) => cfg.models?.[i]).filter((m): m is PModel => Boolean(m?.reasoning));
        if (reasoningModels.length === 0) {
          ctx.ui.notify("No reasoning models in selection", "warning");
        } else if (reasoningModels.length === 1) {
          await pickReasoningLevelForModel(ctx, reasoningModels[0]!);
        } else {
          // Batch: pick once, apply to all
          const settings = loadSettings();
          const globalDefault = settings.defaultThinkingLevel ?? "high";
          const opts = [`(global default: ${globalDefault})`, ...THINKING_LEVELS];
          const picked = await overlaySelect(ctx, `Reasoning level for ${reasoningModels.length} models`, opts, opts[0]);
          if (picked) {
            const isDefault = picked.startsWith("(global default");
            for (const model of reasoningModels) {
              model.defaultReasoningLevel = isDefault ? undefined : picked;
            }
            ctx.ui.notify(`Set reasoning level on ${reasoningModels.length} model${reasoningModels.length !== 1 ? "s" : ""}: ${isDefault ? `global (${globalDefault})` : picked}`, "info");
          }
        }
        break;
      }
      case "batchContextWindow": {
        const targetIndexes = resolveEditableIndexes(result.indexes);
        const cwStr = await overlayInput(ctx, `Set context window for ${targetIndexes.length} model${targetIndexes.length !== 1 ? "s" : ""}`, String(DEFAULT_CONTEXT_WINDOW));
        if (cwStr?.trim()) {
          const n = parseInt(cwStr, 10);
          if (!Number.isNaN(n) && n > 0) {
            const changed = applyToModelIndexes(cfg, targetIndexes, (model) => {
              model.contextWindow = n;
              model.limitSource = "manual";
            });
            ctx.ui.notify(`Set context window to ${n} on ${changed} model${changed !== 1 ? "s" : ""}`, "info");
          } else {
            ctx.ui.notify("Invalid context window value", "warning");
          }
        }
        break;
      }
      case "duplicate": {
        const srcModel = viewModels[result.index];
        if (srcModel) {
          cfg.models ??= [];
          const copy: PModel = JSON.parse(JSON.stringify(srcModel));
          copy.id = `${srcModel.id}-copy`;
          copy.name = `${srcModel.name ?? srcModel.id} (copy)`;
          const insertAt = isAuto ? cfg.models.length : result.index + 1;
          cfg.models.splice(insertAt, 0, copy);
          ctx.ui.notify(`Duplicated "${srcModel.name ?? srcModel.id}" → "${copy.name}"`, "info");
        }
        break;
      }
    }
  }
}

async function addModel(ctx: ExtensionContext, cfg: PConfig, pname: string): Promise<void> {
  const id = await overlayInput(ctx, "Model ID (API name)", "llama3.1:8b");
  const modelId = id?.trim();
  if (!modelId) return ctx.ui.notify("ID required", "warning");
  if (cfg.models?.some(m => m.id.trim().toLowerCase() === modelId.toLowerCase())) {
    return ctx.ui.notify(`Model "${modelId}" already exists (case-insensitive match)`, "warning");
  }

  const name = await overlayInput(ctx, "Display name", modelId);
  const reasoning = await overlayConfirm(ctx, "Reasoning?", "Extended thinking support?");

  let defaultReasoningLevel: string | undefined;
  if (reasoning) {
    const globalDefault = loadSettings().defaultThinkingLevel ?? "high";
    const levelOpts = [`(global default: ${globalDefault})`, ...THINKING_LEVELS];
    const levelPicked = await overlaySelect(ctx, "Default reasoning level for this model", levelOpts, levelOpts[0]);
    if (levelPicked && !levelPicked.startsWith("(global default")) {
      defaultReasoningLevel = levelPicked;
    }
    // Esc = use global default (no override), not an error
  }

  const inputOpts = ["Text only", "Text + Image"];
  const inPicked = await overlaySelect(ctx, "Input types", inputOpts);
  const input = inPicked?.includes("Image") ? ["text", "image"] as string[] : ["text"] as string[];

  const inferredLimits = inferModelLimits(modelId, name?.trim() || modelId);
  const suggestedContext = inferredLimits?.contextWindow ?? DEFAULT_CONTEXT_WINDOW;
  const suggestedMaxTokens = inferredLimits?.maxTokens ?? DEFAULT_MAX_TOKENS;
  const cwStr = await overlayInput(ctx, "Context window (tokens)", String(suggestedContext));
  const mtStr = await overlayInput(ctx, "Max output tokens", String(suggestedMaxTokens));
  const ctxWin = parseInt(cwStr ?? String(suggestedContext), 10) || suggestedContext;
  const maxT   = parseInt(mtStr ?? String(suggestedMaxTokens), 10) || suggestedMaxTokens;

  // Auto-assign thinkingLevelMap for known providers (enables xhigh)
  const thinkingMap = reasoning
    ? (isEnowxProvider(cfg)
        ? (enowxModelSupportsMax(modelId) ? getEnowxMaxThinkingLevelMap() : getEnowxThinkingLevelMap())
      : isCliProxyProvider(cfg) ? getCliProxyThinkingLevelMap()
      : undefined)
    : undefined;

  cfg.models ??= [];
  cfg.models.push({
    id: modelId,
    name: name?.trim() || modelId,
    reasoning: reasoning ?? false,
    defaultReasoningLevel,
    ...(thinkingMap ? { thinkingLevelMap: thinkingMap } : {}),
    input,
    contextWindow: ctxWin,
    maxTokens: maxT,
    limitSource: cwStr || mtStr ? "manual" : (inferredLimits ? "inferred" : "default"),
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  });

  ctx.ui.notify(`Model "${name?.trim() || modelId}" added`, "info");
}

async function editThinkingLevelMap(ctx: ExtensionContext, cfg: PConfig, model: PModel): Promise<void> {
  if (!model.reasoning) {
    ctx.ui.notify(`"${model.name ?? model.id}" is not a reasoning model — enable reasoning first`, "warning");
    return;
  }

  const opts = [
    "Auto-detect from provider",
    "Set enowxai map (enables xhigh)",
    "Set CLI Proxy API map (enables xhigh)",
    "Edit individual levels",
    "Clear (disable xhigh)",
    "Back",
  ];

  const picked = await overlaySelect(ctx, `ThinkingLevelMap: ${model.name ?? model.id}`, opts);
  if (!picked || picked === "Back") return;

  if (picked === "Auto-detect from provider") {
    if (isEnowxProvider(cfg)) {
      model.thinkingLevelMap = getEnowxThinkingLevelMap();
      ctx.ui.notify("Applied enowxai map (off→none, xhigh→xhigh)", "info");
    } else if (isCliProxyProvider(cfg)) {
      model.thinkingLevelMap = getCliProxyThinkingLevelMap();
      ctx.ui.notify("Applied CLI Proxy API map (off→none, minimal→low, xhigh→xhigh)", "info");
    } else {
      ctx.ui.notify("Unknown provider — use manual options", "warning");
    }
    return;
  }

  if (picked.includes("enowxai")) {
    model.thinkingLevelMap = getEnowxThinkingLevelMap();
    ctx.ui.notify("Applied enowxai map — xhigh now available", "info");
    return;
  }

  if (picked.includes("CLI Proxy")) {
    model.thinkingLevelMap = getCliProxyThinkingLevelMap();
    ctx.ui.notify("Applied CLI Proxy API map — xhigh now available", "info");
    return;
  }

  if (picked === "Clear (disable xhigh)") {
    model.thinkingLevelMap = undefined;
    ctx.ui.notify("ThinkingLevelMap cleared — xhigh disabled", "info");
    return;
  }

  if (picked === "Edit individual levels") {
    const current = model.thinkingLevelMap ?? {};
    const levels: Array<keyof ThinkingLevelMap> = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

    for (const level of levels) {
      const currentVal = current[level];
      const displayVal = currentVal === null ? "(disabled/hidden)" : currentVal === undefined ? "(passthrough)" : currentVal;
      const val = await overlayInput(
        ctx,
        `Map "${level}" → (empty=passthrough, "null"=disable)`,
        String(displayVal === "(passthrough)" ? "" : displayVal === "(disabled/hidden)" ? "null" : displayVal),
      );
      if (val === undefined) break; // Esc = stop editing

      const trimmed = val.trim();
      if (trimmed === "" || trimmed === "(passthrough)") {
        delete current[level];
      } else if (trimmed.toLowerCase() === "null") {
        (current as any)[level] = null;
      } else {
        (current as any)[level] = trimmed;
      }
    }

    // Only set if at least one mapping exists
    const hasEntries = Object.keys(current).length > 0;
    model.thinkingLevelMap = hasEntries ? current : undefined;
    ctx.ui.notify(
      hasEntries
        ? `ThinkingLevelMap updated: ${Object.entries(current).map(([k,v]) => `${k}→${v ?? "null"}`).join(", ")}`
        : "ThinkingLevelMap cleared",
      "info",
    );
  }
}

async function editModelCost(ctx: ExtensionContext, model: PModel): Promise<void> {
  const current = model.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

  const inputStr = await overlayInput(ctx, "Cost: input ($/M tokens)", String(current.input));
  if (inputStr === undefined) return;
  const inputVal = parseFloat(inputStr) || 0;

  const outputStr = await overlayInput(ctx, "Cost: output ($/M tokens)", String(current.output));
  if (outputStr === undefined) return;
  const outputVal = parseFloat(outputStr) || 0;

  const cacheReadStr = await overlayInput(ctx, "Cost: cache read ($/M tokens)", String(current.cacheRead));
  if (cacheReadStr === undefined) return;
  const cacheReadVal = parseFloat(cacheReadStr) || 0;

  const cacheWriteStr = await overlayInput(ctx, "Cost: cache write ($/M tokens)", String(current.cacheWrite));
  if (cacheWriteStr === undefined) return;
  const cacheWriteVal = parseFloat(cacheWriteStr) || 0;

  model.cost = {
    input: inputVal,
    output: outputVal,
    cacheRead: cacheReadVal,
    cacheWrite: cacheWriteVal,
  };
}

async function editModelFields(ctx: ExtensionContext, model: PModel, field: "id" | "name" | "input" | "contextWindow" | "maxTokens"): Promise<void> {
  if (field === "id") {
    const v = await overlayInput(ctx, "New ID", model.id);
    if (v?.trim()) model.id = v.trim();
  } else if (field === "name") {
    const v = await overlayInput(ctx, "New name", model.name ?? model.id);
    if (v !== undefined) model.name = v.trim() || model.id;
  } else if (field === "input") {
    const opts = ["Text only", "Text + Image"];
    const p = await overlaySelect(ctx, "Input", opts, model.input?.includes("image") ? "Text + Image" : "Text only");
    if (p) model.input = p.includes("Image") ? ["text", "image"] : ["text"];
  } else if (field === "contextWindow") {
    const v = await overlayInput(ctx, "Context window", String(model.contextWindow ?? "128000"));
    if (v?.trim()) {
      const n = parseInt(v, 10);
      if (!Number.isNaN(n)) { model.contextWindow = n; model.limitSource = "manual"; }
      else ctx.ui.notify("Invalid context window", "warning");
    }
  } else if (field === "maxTokens") {
    const v = await overlayInput(ctx, "Max output tokens", String(model.maxTokens ?? "16384"));
    if (v?.trim()) {
      const n = parseInt(v, 10);
      if (!Number.isNaN(n)) { model.maxTokens = n; model.limitSource = "manual"; }
      else ctx.ui.notify("Invalid max tokens", "warning");
    }
  }
}

async function editModelLoop(ctx: ExtensionContext, cfg: PConfig, pname: string, index: number): Promise<void> {
  const modelRef = cfg.models?.[index];
  if (!modelRef) return;
  while (true) {
    // Re-resolve index in case array was mutated
    const currentIndex = cfg.models?.indexOf(modelRef) ?? -1;
    if (currentIndex < 0) return;
    const model = cfg.models![currentIndex]!;

    const result = await overlayModelDetail(ctx, model);
    switch (result.action) {
      case "back":
        return;
      case "test":
        await testChatCompletionWithModel(ctx, cfg, pname, model);
        break;
      case "toggleReasoning":
        model.reasoning = !(model.reasoning ?? false);
        // Clear orphaned reasoning level when reasoning disabled
        if (!model.reasoning) model.defaultReasoningLevel = undefined;
        ctx.ui.notify(`Reasoning: ${model.reasoning ? "on" : "off"}`, "info");
        break;
      case "toggleImage":
        toggleModelImageInput(model);
        ctx.ui.notify(`Input: ${model.input?.join(", ") ?? "text"}`, "info");
        break;
      case "autoFillLimits": {
        const changed = autoFillModelLimits(model);
        ctx.ui.notify(
          changed
            ? `Limits: ctx ${model.contextWindow ?? "-"}, out ${model.maxTokens ?? "-"} (${getModelLimitSource(model)})`
            : `Limits unchanged (${getModelLimitSource(model)})`,
          "info",
        );
        break;
      }
      case "remove": {
        const ok = await overlayConfirm(ctx, "Remove model?", `Delete "${model.name ?? model.id}"?`, { defaultNo: true });
        if (ok) {
          cfg.models?.splice(currentIndex, 1);
          ctx.ui.notify("Removed", "info");
          return;
        }
        break;
      }
      case "setReasoningLevel":
        await pickReasoningLevelForModel(ctx, model);
        break;
      case "editCost":
        await editModelCost(ctx, model);
        ctx.ui.notify(
          model.cost
            ? `Cost: in $${model.cost.input}/M, out $${model.cost.output}/M, cR $${model.cost.cacheRead}/M, cW $${model.cost.cacheWrite}/M`
            : "Cost cleared",
          "info",
        );
        break;
      case "editThinkingMap":
        await editThinkingLevelMap(ctx, cfg, model);
        break;
      case "editField":
        await editModelFields(ctx, model, result.field);
        break;
    }
  }
}

// ═══════════════════════════════════════════════════════════════
//  Import / Export
// ═══════════════════════════════════════════════════════════════

const EXPORT_PATH = join(AGENT_DIR, "providers-export.json");

async function exportProviders(ctx: ExtensionContext, data: PData): Promise<void> {
  const providers = data.providers ?? {};
  const names = Object.keys(providers);
  if (names.length === 0) {
    ctx.ui.notify("No providers to export", "warning");
    return;
  }

  const opts = ["All providers", ...names];
  const picked = await overlaySelect(ctx, "Export which provider?", opts);
  if (!picked) return;

  let exportData: PData;
  if (picked === "All providers") {
    exportData = { providers: { ...providers } };
  } else {
    const cfg = providers[picked];
    if (!cfg) return;
    exportData = { providers: { [picked]: cfg } };
  }

  const json = JSON.stringify(exportData, null, 2);

  const destPath = await overlayInput(ctx, "Export destination path", EXPORT_PATH);
  if (!destPath) return;
  const finalPath = destPath.trim() || EXPORT_PATH;

  try {
    writeFileSync(finalPath, json);
    ctx.ui.notify(`Exported to ${finalPath}`, "info");
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    ctx.ui.notify(`Failed to write export file: ${msg}`, "warning");
  }

  await overlayInfo(ctx, `Exported: ${picked}`, [
    `Written to: ${finalPath}`,
    "",
    "JSON (copy from here):",
    "",
    ...json.split("\n"),
  ]);
}

async function importProviders(ctx: ExtensionContext, data: PData): Promise<void> {
  const source = await overlaySelect(ctx, "Import source", [
    `Read from ${EXPORT_PATH}`,
    "Paste JSON",
  ]);
  if (!source) return;

  let raw: string | undefined;

  if (source.startsWith("Read")) {
    try {
      if (!existsSync(EXPORT_PATH)) {
        ctx.ui.notify(`File not found: ${EXPORT_PATH}`, "warning");
        return;
      }
      raw = readFileSync(EXPORT_PATH, "utf-8");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      ctx.ui.notify(`Failed to read: ${msg}`, "warning");
      return;
    }
  } else {
    raw = await overlayInput(ctx, "Paste provider JSON", '{"providers":{...}}');
    if (raw === undefined) return;
  }

  if (!raw?.trim()) {
    ctx.ui.notify("Empty input", "warning");
    return;
  }

  let imported: PData;
  try {
    imported = JSON.parse(raw) as PData;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    ctx.ui.notify(`Invalid JSON: ${msg}`, "warning");
    return;
  }

  // Validate structure
  if (typeof imported !== "object" || imported === null || Array.isArray(imported)) {
    ctx.ui.notify("Invalid format: expected object with 'providers' key", "warning");
    return;
  }
  if (imported.providers !== undefined && (typeof imported.providers !== "object" || imported.providers === null || Array.isArray(imported.providers))) {
    ctx.ui.notify("Invalid format: 'providers' must be an object", "warning");
    return;
  }
  // Validate each provider entry
  for (const [pName, pCfg] of Object.entries(imported.providers ?? {})) {
    if (typeof pCfg !== "object" || pCfg === null || Array.isArray(pCfg)) {
      ctx.ui.notify(`Invalid provider "${pName}": must be an object`, "warning");
      return;
    }
    if (pCfg.models !== undefined && !Array.isArray(pCfg.models)) {
      ctx.ui.notify(`Invalid provider "${pName}": 'models' must be an array`, "warning");
      return;
    }
  }

  const importedProviders = imported.providers ?? {};
  const importedNames = Object.keys(importedProviders);
  if (importedNames.length === 0) {
    ctx.ui.notify("No providers found in import data", "warning");
    return;
  }

  data.providers = data.providers ?? {};
  let added = 0;
  let overwritten = 0;
  let skipped = 0;

  for (const name of importedNames) {
    const cfg = importedProviders[name]!;
    const exists = name in data.providers;
    const action = exists
      ? await overlaySelect(ctx, `"${name}" already exists`, ["Overwrite", "Skip"])
      : await overlaySelect(ctx, `Add provider "${name}"? (${cfg.models?.length ?? 0} models)`, ["Add", "Skip"]);

    if (!action || action === "Skip") {
      skipped++;
      continue;
    }

    data.providers[name] = cfg;
    if (exists) overwritten++;
    else added++;
  }

  ctx.ui.notify(
    `Import done: ${added} added, ${overwritten} overwritten, ${skipped} skipped`,
    "info",
  );
}

// ═══════════════════════════════════════════════════════════════
//  Extended Thinking Effort (/thinking-extra)
// ═══════════════════════════════════════════════════════════════

function getDiscoveredReasoningLevels(provider: string, modelId: string): string[] {
  const state = autoDiscoveryStates.get(provider);
  if (!state) return [];
  const lower = modelId.trim().toLowerCase();
  const match = state.models.find((m) => m.id.trim().toLowerCase() === lower);
  return match?.reasoningLevels ?? [];
}

function getAllDiscoveredExtraLevels(): string[] {
  const seen = new Set<string>();
  const extra: string[] = [];
  const standard: string[] = [];
  for (const state of autoDiscoveryStates.values()) {
    for (const model of state.models) {
      for (const level of model.reasoningLevels ?? []) {
        const lower = level.toLowerCase();
        if (seen.has(lower)) continue;
        seen.add(lower);
        if (BUILTIN_THINKING_SET.has(lower)) standard.push(level);
        else extra.push(level);
      }
    }
  }
  return [...extra, ...standard];
}

function updateThinkingExtraStatus(ctx: ExtensionContext): void {
  if (!ctx.hasUI || !ctx.ui?.setStatus) return;
  if (activeThinkingExtra) {
    ctx.ui.setStatus(THINKING_EXTRA_STATUS_KEY, `thinking-extra: ${activeThinkingExtra.effort}`);
  } else {
    ctx.ui.setStatus(THINKING_EXTRA_STATUS_KEY, undefined);
  }
}

function setThinkingExtra(
  ctx: ExtensionContext,
  next: ThinkingExtraState | undefined,
  opts?: { persist?: boolean },
): void {
  activeThinkingExtra = next;
  updateThinkingExtraStatus(ctx);
  if (opts?.persist !== false && activePi?.appendEntry) {
    try {
      activePi.appendEntry(THINKING_EXTRA_ENTRY_TYPE, next ?? null);
    } catch {
      // Ignore if session doesn't accept custom entries yet
    }
  }
}

function restoreThinkingExtraFromSession(ctx: ExtensionContext): void {
  activeThinkingExtra = undefined;
  const branch = (ctx as any).sessionManager?.getBranch?.();
  if (Array.isArray(branch)) {
    for (let i = branch.length - 1; i >= 0; i--) {
      const entry = branch[i];
      if (entry?.type === "custom" && entry?.customType === THINKING_EXTRA_ENTRY_TYPE) {
        const data = entry.data as ThinkingExtraState | null | undefined;
        if (
          data &&
          typeof data.provider === "string" &&
          typeof data.modelId === "string" &&
          typeof data.effort === "string" &&
          data.effort.trim()
        ) {
          const current = ctx.model;
          if (!current || (current.provider === data.provider && current.id === data.modelId)) {
            activeThinkingExtra = {
              provider: data.provider,
              modelId: data.modelId,
              effort: data.effort.trim(),
            };
          }
        }
        break;
      }
    }
  }
  updateThinkingExtraStatus(ctx);
}

function applyThinkingExtraToPayload(payload: unknown, currentModel: { provider?: string; id?: string; api?: string } | undefined): unknown {
  if (!activeThinkingExtra) return undefined;
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;
  if (
    currentModel &&
    (currentModel.provider !== activeThinkingExtra.provider || currentModel.id !== activeThinkingExtra.modelId)
  ) {
    return undefined;
  }
  const body = payload as Record<string, any>;
  // Guard against rewriting unrelated side-call requests targeting a different model
  if (typeof body.model === "string" && body.model !== activeThinkingExtra.modelId) {
    return undefined;
  }

  const effort = activeThinkingExtra.effort;
  const api = currentModel?.api;

  if (api === "openai-responses" || api === "azure-openai-responses" || api === "openai-codex-responses") {
    const existingReasoning = body.reasoning && typeof body.reasoning === "object" ? body.reasoning : {};
    return {
      ...body,
      reasoning: {
        ...existingReasoning,
        effort,
        summary: existingReasoning.summary ?? "auto",
      },
    };
  }

  if (api === "openai-completions") {
    if (body.reasoning && typeof body.reasoning === "object") {
      return {
        ...body,
        reasoning: { ...body.reasoning, effort },
      };
    }
    return {
      ...body,
      reasoning_effort: effort,
    };
  }

  // Fallback for OpenAI-style payloads on custom APIs
  if (body.reasoning && typeof body.reasoning === "object") {
    return {
      ...body,
      reasoning: { ...body.reasoning, effort },
    };
  }
  if ("reasoning_effort" in body) {
    return {
      ...body,
      reasoning_effort: effort,
    };
  }
  return undefined;
}

// ═══════════════════════════════════════════════════════════════
//  Extension Entry
// ═══════════════════════════════════════════════════════════════

export default async function (pi: ExtensionAPI) {
  activePi = pi;

  // Startup auto-discovery: Pi awaits async extension factories before startup
  // model selection and `pi --list-models`, so discovered models are immediately available.
  const initialData = load();
  if (!process.env.PI_OFFLINE) {
    await refreshAllAutoDiscoveredProviders(initialData, "startup");
  }
  registerConfiguredProviders(initialData);

  pi.registerCommand("setup-custom-providers", {
    description: "Interactive wizard to manage custom providers and models (subcommands: status, refresh [provider])",
    getArgumentCompletions: (prefix: string) => {
      const trimmed = prefix.trimStart();
      const providers = Object.keys(load().providers ?? {});
      if (trimmed.startsWith("refresh ")) {
        const sub = trimmed.slice("refresh ".length);
        return providers
          .filter((p) => p.startsWith(sub))
          .map((p) => ({ value: `refresh ${p}`, label: `refresh ${p}` }));
      }
      return ["status", "refresh"]
        .filter((v) => v.startsWith(trimmed))
        .map((v) => ({ value: v, label: v }));
    },
    handler: async (args, ctx) => {
      activePi = pi;
      const parts = (args ?? "").trim().split(/\s+/).filter(Boolean);
      const sub = parts[0]?.toLowerCase();

      if (sub === "status") {
        const data = load();
        ctx.ui.notify(formatAutoDiscoveryStatus(data), "info");
        return;
      }

      if (sub === "refresh") {
        const targetProvider = parts[1];
        const data = load();
        if (targetProvider && !data.providers?.[targetProvider]) {
          ctx.ui.notify(`Unknown provider: ${targetProvider}`, "warning");
          return;
        }
        const results = await refreshAllAutoDiscoveredProviders(data, "command", {
          signal: (ctx as any).signal,
          providerFilter: targetProvider,
        });
        if (results.length === 0) {
          ctx.ui.notify("No providers with auto-discover enabled. Open /setup-custom-providers to enable it.", "info");
          return;
        }
        registerConfiguredProviders(data);
        const hasErrors = results.some((r) => Boolean(r.state.error));
        ctx.ui.notify(formatAutoDiscoveryStatus(data), hasErrors ? "warning" : "info");
        return;
      }

      if (!ctx.hasUI) { ctx.ui.notify("Requires interactive mode", "error"); return; }
      const data = load();

      // Fix 16: notify on parse failure
      if (_loadParseError) {
        ctx.ui.notify(`Warning: models.json parse error: ${_loadParseError}. Starting with empty config.`, "warning");
      }

      // Fix 13: snapshot for dirty tracking
      const snapshot = JSON.stringify(data);

      let result: MainLoopResult = "continue";
      while (result === "continue") result = await mainLoop(ctx, data, snapshot);
      if (result === "discard") {
        const hadChanges = JSON.stringify(data) !== snapshot;
        ctx.ui.notify(hadChanges ? "Discarded changes" : "Closed", "info");
        return;
      }

      // Fix 13: skip save if nothing changed
      if (JSON.stringify(data) === snapshot) {
        ctx.ui.notify("No changes to save", "info");
        return;
      }

      // Refuse to overwrite if the file had a parse error on load
      if (_loadParseError) {
        const overwrite = await overlayConfirm(ctx, "Overwrite broken file?", `models.json had a parse error:\n${_loadParseError}\n\nOverwrite with current data?`);
        if (!overwrite) {
          ctx.ui.notify("Save cancelled — file not overwritten", "info");
          return;
        }
      }

      save(data);

      // Refresh any newly enabled auto-discover provider that hasn't been fetched yet
      if (!process.env.PI_OFFLINE) {
        const unfetched = Object.entries(data.providers ?? {}).filter(
          ([name, cfg]) => cfg.autoDiscover && cfg.baseUrl && !autoDiscoveryStates.has(name),
        );
        if (unfetched.length > 0) {
          await Promise.all(unfetched.map(([name, cfg]) => refreshAutoDiscoveredProvider(name, cfg, "ui")));
        }
      }

      // Fix 12: wrap syncEnabledModels in try/catch
      let sync: { added: number; removed: number; defaultChanged: boolean };
      try {
        sync = syncEnabledModels(data);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        ctx.ui.notify(`Saved, but failed to sync enabled models: ${msg}`, "warning");
        registerConfiguredProviders(data);
        return;
      }

      registerConfiguredProviders(data);
      ctx.ui.notify(
        sync.added > 0 || sync.removed > 0 || sync.defaultChanged
          ? `Saved! providers registered; enabled +${sync.added}, pruned -${sync.removed} scoped /model entries${sync.defaultChanged ? "; default model updated" : ""}`
          : "Saved! providers registered — use /model",
        "info",
      );
    },
  });

  pi.registerCommand("thinking-extra", {
    description: "Select extended/upstream thinking effort levels (e.g. ultra, persistent) beyond Pi's built-in /thinking",
    getArgumentCompletions: (prefix: string) => {
      const trimmed = prefix.trimStart().toLowerCase();
      const candidates = ["auto", "clear", "status", ...getAllDiscoveredExtraLevels()];
      const seen = new Set<string>();
      const out: Array<{ value: string; label: string }> = [];
      for (const c of candidates) {
        const lower = c.toLowerCase();
        if (seen.has(lower)) continue;
        seen.add(lower);
        if (lower.startsWith(trimmed)) {
          const isExtra = !["auto", "clear", "status"].includes(lower) && !BUILTIN_THINKING_SET.has(lower);
          out.push({ value: c, label: isExtra ? `${c}  [extra]` : c });
        }
      }
      return out;
    },
    handler: async (args, ctx) => {
      const currentModel = ctx.model;
      if (!currentModel) {
        ctx.ui.notify("No active model selected", "warning");
        return;
      }

      const discoveredLevels = getDiscoveredReasoningLevels(currentModel.provider, currentModel.id);
      const arg = (args ?? "").trim();
      const argLower = arg.toLowerCase();

      if (argLower === "status") {
        const builtinLevel = activePi?.getThinkingLevel?.() ?? "default";
        const activeLine = activeThinkingExtra
          ? `Active override: ${activeThinkingExtra.effort} (${activeThinkingExtra.provider}/${activeThinkingExtra.modelId})`
          : `Active override: none (following built-in /thinking: ${builtinLevel})`;
        const levelsLine = discoveredLevels.length > 0
          ? `Upstream reasoning_levels: ${discoveredLevels.join(", ")}`
          : "Upstream reasoning_levels: (none advertised)";
        ctx.ui.notify(`${activeLine}\n${levelsLine}`, "info");
        return;
      }

      if (argLower === "auto" || argLower === "clear" || argLower === "reset") {
        setThinkingExtra(ctx, undefined);
        ctx.ui.notify("Cleared /thinking-extra — following built-in /thinking", "info");
        return;
      }

      if (arg) {
        const matched = discoveredLevels.find((l) => l.toLowerCase() === argLower);
        const effort = matched ?? arg;
        setThinkingExtra(ctx, { provider: currentModel.provider, modelId: currentModel.id, effort });
        if (discoveredLevels.length > 0 && !matched) {
          ctx.ui.notify(
            `Thinking extra set to "${effort}" for ${currentModel.id} (note: not in upstream list: ${discoveredLevels.join(", ")})`,
            "warning",
          );
        } else {
          ctx.ui.notify(`Thinking extra set to "${effort}" for ${currentModel.provider}/${currentModel.id}`, "info");
        }
        return;
      }

      if (!ctx.hasUI) {
        ctx.ui.notify("Usage: /thinking-extra <level|auto|status>", "info");
        return;
      }

      const builtinLevel = activePi?.getThinkingLevel?.() ?? "default";
      const extraLevels = discoveredLevels.filter((l) => !BUILTIN_THINKING_SET.has(l.toLowerCase()));
      const standardLevels = discoveredLevels.filter((l) => BUILTIN_THINKING_SET.has(l.toLowerCase()));
      const currentOverride =
        activeThinkingExtra &&
        activeThinkingExtra.provider === currentModel.provider &&
        activeThinkingExtra.modelId === currentModel.id
          ? activeThinkingExtra.effort
          : undefined;

      const items: Array<{ label: string; action: string }> = [
        {
          label: `auto  (follow /thinking: ${builtinLevel})${!currentOverride ? "  [active]" : ""}`,
          action: "AUTO",
        },
        ...extraLevels.map((level) => ({
          label: `${level}  [extra]${currentOverride?.toLowerCase() === level.toLowerCase() ? "  [active]" : ""}`,
          action: `SET:${level}`,
        })),
        ...standardLevels.map((level) => ({
          label: `${level}${currentOverride?.toLowerCase() === level.toLowerCase() ? "  [active]" : ""}`,
          action: `SET:${level}`,
        })),
        { label: "Custom effort value...", action: "CUSTOM" },
      ];

      const choice = await overlayMenu(ctx, `Thinking Extra: ${currentModel.id}`, items);
      if (!choice) return;

      if (choice === "AUTO") {
        setThinkingExtra(ctx, undefined);
        ctx.ui.notify("Cleared /thinking-extra — following built-in /thinking", "info");
        return;
      }

      if (choice === "CUSTOM") {
        const custom = await overlayInput(ctx, "Custom reasoning.effort value", currentOverride ?? "persistent");
        if (!custom?.trim()) return;
        const effort = custom.trim();
        setThinkingExtra(ctx, { provider: currentModel.provider, modelId: currentModel.id, effort });
        ctx.ui.notify(`Thinking extra set to "${effort}" for ${currentModel.provider}/${currentModel.id}`, "info");
        return;
      }

      if (choice.startsWith("SET:")) {
        const effort = choice.slice(4);
        setThinkingExtra(ctx, { provider: currentModel.provider, modelId: currentModel.id, effort });
        ctx.ui.notify(`Thinking extra set to "${effort}" for ${currentModel.provider}/${currentModel.id}`, "info");
      }
    },
  });

  pi.on("before_provider_request", (event, ctx) => {
    return applyThinkingExtraToPayload(event.payload, ctx.model);
  });

  pi.on("model_select", (event, ctx) => {
    if (!activeThinkingExtra) return;
    const nextModel = event.model;
    if (nextModel.provider === activeThinkingExtra.provider && nextModel.id === activeThinkingExtra.modelId) {
      updateThinkingExtraStatus(ctx);
      return;
    }
    const nextLevels = getDiscoveredReasoningLevels(nextModel.provider, nextModel.id);
    const matching = nextLevels.find((l) => l.toLowerCase() === activeThinkingExtra!.effort.toLowerCase());
    if (matching) {
      setThinkingExtra(ctx, { provider: nextModel.provider, modelId: nextModel.id, effort: matching });
    } else {
      const prevEffort = activeThinkingExtra.effort;
      setThinkingExtra(ctx, undefined);
      if (ctx.hasUI) {
        ctx.ui.notify(`Cleared /thinking-extra (${prevEffort}) — not advertised by ${nextModel.id}`, "info");
      }
    }
  });

  pi.on("thinking_level_select", (event, ctx) => {
    if (!activeThinkingExtra) return;
    setThinkingExtra(ctx, undefined);
    if (ctx.hasUI) {
      ctx.ui.notify(`Switched to built-in /thinking (${event.level}); /thinking-extra cleared`, "info");
    }
  });

  pi.on("session_switch", async (_event, ctx) => {
    restoreThinkingExtraFromSession(ctx);
  });

  pi.on("session_start", async (_event, ctx) => {
    const data = load();
    // Only fetch auto-discover providers that were not already fetched during startup
    if (!process.env.PI_OFFLINE) {
      const missing = Object.entries(data.providers ?? {}).filter(
        ([name, cfg]) => cfg.autoDiscover && cfg.baseUrl && !autoDiscoveryStates.has(name),
      );
      if (missing.length > 0) {
        await Promise.all(missing.map(([name, cfg]) => refreshAutoDiscoveredProvider(name, cfg, "startup")));
      }
    }
    registerConfiguredProviders(data);
    restoreThinkingExtraFromSession(ctx);
    if (ctx.hasUI) {
      const autoCount = Object.values(data.providers ?? {}).filter((c) => c.autoDiscover).length;
      const suffix = autoCount > 0 ? ` (${autoCount} auto-discover active)` : "";
      ctx.ui.notify(`Custom providers ready${suffix} — use /setup-custom-providers to manage`, "info");
    }
    backgroundHealthCheck(data, ctx).catch(() => {});
  });
}

// ═══════════════════════════════════════════════════════════════
//  Background Health Check
// ═══════════════════════════════════════════════════════════════

let _healthCheckPromise: Promise<void> | undefined;
let _healthCheckLastRun = 0;

async function backgroundHealthCheck(data: PData, ctx: ExtensionContext): Promise<void> {
  const now = Date.now();
  if (_healthCheckPromise || now - _healthCheckLastRun < 30_000) return;
  _healthCheckLastRun = now;
  _healthCheckPromise = _doBackgroundHealthCheck(data, ctx).finally(() => {
    _healthCheckPromise = undefined;
  });
  return _healthCheckPromise;
}

async function _doBackgroundHealthCheck(data: PData, ctx: ExtensionContext): Promise<void> {
  const providers = data.providers ?? {};
  const entries = Object.entries(providers);
  if (entries.length === 0) return;

  const TIMEOUT_MS = 5000;

  const checks = entries.map(async ([name, cfg]) => {
    try {
      // Skip redundant ping if auto-discovery just checked this provider recently
      const recentAuto = autoDiscoveryStates.get(name);
      if (recentAuto?.checkedAt && Date.now() - recentAuto.checkedAt < 30_000 && !recentAuto.error) {
        return;
      }
      const endpoints = buildModelEndpointCandidates(cfg.baseUrl, cfg.api);
      // Skip providers with no discoverable endpoints (e.g. Anthropic)
      if (endpoints.length === 0) return;
      const apiKey = resolveProviderApiKey(name, cfg);
      const headers: Record<string, string> = {};
      if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

      let reachable = false;
      let lastError = "No endpoints";
      let successEndpoint = "";

      for (const url of endpoints) {
        try {
          const controller = new AbortController();
          const timeout = setTimeout(() => controller.abort(), TIMEOUT_MS);
          const res = await fetch(url, { headers, signal: controller.signal });
          clearTimeout(timeout);

          if (res.ok) {
            reachable = true;
            successEndpoint = url;
            break;
          } else {
            lastError = `${res.status} ${res.statusText} @ ${url}`;
          }
        } catch (err) {
          if (err instanceof Error && err.name === "AbortError") {
            lastError = `Timeout (${TIMEOUT_MS}ms) @ ${url}`;
          } else {
            lastError = `${err instanceof Error ? err.message : String(err)} @ ${url}`;
          }
        }
      }

      const health = healthFor(name);
      if (reachable) {
        health.discovery = {
          ok: true,
          endpoint: successEndpoint,
          message: "Reachable (background check)",
          checkedAt: Date.now(),
        };

        // For Ollama Cloud: probe configured models to warn about subscription-only ones
        if (isOllamaCloudProvider(cfg) && (cfg.models?.length ?? 0) > 0) {
          try {
            const modelIds = cfg.models!.map((m) => m.id);
            const tiers = await probeOllamaCloudTiers(cfg, modelIds, { concurrency: 4, timeoutMs: 8000 });
            const proModels = modelIds.filter((id) => tiers.get(id) === "pro");
            const freeModels = modelIds.filter((id) => tiers.get(id) === "free");

            if (proModels.length > 0 && ctx.hasUI) {
              ctx.ui.notify(
                `Ollama Cloud "${name}": ${proModels.length} model(s) need Pro subscription ` +
                `(${proModels.join(", ")}) | ${freeModels.length} free | https://ollama.com/upgrade`,
                "warning",
              );
            }
          } catch {
            // Non-critical — don't block health check
          }
        }
      } else {
        health.discovery = {
          ok: false,
          message: lastError,
          checkedAt: Date.now(),
        };
        // Don't warn for local providers — they're often intentionally offline
        const isLocal = /localhost|127\.0\.0\.1|\[::1\]/i.test(cfg.baseUrl ?? "");
        if (ctx.hasUI && !isLocal) {
          ctx.ui.notify(`Provider "${name}" unreachable: ${lastError}`, "warning");
        }
      }
    } catch {
      // Swallow any unexpected error — never crash the session
    }
  });

  await Promise.allSettled(checks);
}

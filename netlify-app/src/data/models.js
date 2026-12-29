/**
 * Shared model catalog, pricing estimates, presets, and JSON schema.
 * Imported by BOTH the React frontend and the Netlify Function backend so
 * parameter compatibility and cost calculations stay 100% consistent.
 *
 * Pricing source: published standard on-demand OpenAI rates per 1M tokens (USD).
 * Estimates only — verify current billing at https://openai.com/api/pricing/
 */

export const DEFAULT_MODEL = "gpt-4.1-mini";

export const MODEL_CONFIGS = {
  "gpt-4.1-nano": {
    id: "gpt-4.1-nano",
    label: "GPT-4.1 nano",
    badge: "Fastest & Lowest Cost",
    description: "Great for quick learning, simple Q&A, and minimal API cost.",
    inputPer1M: 0.10,
    cachedInputPer1M: 0.025,
    outputPer1M: 0.40,
    supportsTemperature: true,
    supportsReasoning: false,
    defaultTemperature: 0.7,
    defaultMaxOutputTokens: 1024,
    maxOutputTokensLimit: 4096,
  },
  "gpt-4.1-mini": {
    id: "gpt-4.1-mini",
    label: "GPT-4.1 mini",
    badge: "Recommended Default",
    description: "Balanced quality, speed, and low cost for everyday chat.",
    inputPer1M: 0.40,
    cachedInputPer1M: 0.10,
    outputPer1M: 1.60,
    supportsTemperature: true,
    supportsReasoning: false,
    defaultTemperature: 0.7,
    defaultMaxOutputTokens: 1024,
    maxOutputTokensLimit: 4096,
  },
  "gpt-4.1": {
    id: "gpt-4.1",
    label: "GPT-4.1",
    badge: "High Capability",
    description: "Strong general-purpose model for complex writing and coding.",
    inputPer1M: 2.00,
    cachedInputPer1M: 0.50,
    outputPer1M: 8.00,
    supportsTemperature: true,
    supportsReasoning: false,
    defaultTemperature: 0.7,
    defaultMaxOutputTokens: 1536,
    maxOutputTokensLimit: 4096,
  },
  "gpt-4o-mini": {
    id: "gpt-4o-mini",
    label: "GPT-4o mini",
    badge: "Classic Lightweight",
    description: "Affordable classic omni model ideal for everyday chat.",
    inputPer1M: 0.15,
    cachedInputPer1M: 0.075,
    outputPer1M: 0.60,
    supportsTemperature: true,
    supportsReasoning: false,
    defaultTemperature: 0.7,
    defaultMaxOutputTokens: 1024,
    maxOutputTokensLimit: 4096,
  },
  "gpt-4o": {
    id: "gpt-4o",
    label: "GPT-4o",
    badge: "Classic Flagship",
    description: "Flagship GPT-4o omni model for rich general reasoning.",
    inputPer1M: 2.50,
    cachedInputPer1M: 1.25,
    outputPer1M: 10.00,
    supportsTemperature: true,
    supportsReasoning: false,
    defaultTemperature: 0.7,
    defaultMaxOutputTokens: 1536,
    maxOutputTokensLimit: 4096,
  },
  "gpt-5-nano": {
    id: "gpt-5-nano",
    label: "GPT-5 nano",
    badge: "Reasoning · Low Cost",
    description: "Compact reasoning model. Uses reasoning effort instead of temperature.",
    inputPer1M: 0.05,
    cachedInputPer1M: 0.005,
    outputPer1M: 0.40,
    supportsTemperature: false,
    supportsReasoning: true,
    defaultTemperature: null,
    defaultMaxOutputTokens: 1536,
    maxOutputTokensLimit: 4096,
  },
  "gpt-5-mini": {
    id: "gpt-5-mini",
    label: "GPT-5 mini",
    badge: "Reasoning · Balanced",
    description: "Cost-efficient reasoning model. Reasoning tokens count as output tokens.",
    inputPer1M: 0.25,
    cachedInputPer1M: 0.025,
    outputPer1M: 2.00,
    supportsTemperature: false,
    supportsReasoning: true,
    defaultTemperature: null,
    defaultMaxOutputTokens: 1536,
    maxOutputTokensLimit: 4096,
  },
  "gpt-5": {
    id: "gpt-5",
    label: "GPT-5",
    badge: "Reasoning · Flagship",
    description: "Most capable reasoning model here. Uses reasoning effort instead of temperature.",
    inputPer1M: 1.25,
    cachedInputPer1M: 0.125,
    outputPer1M: 10.00,
    supportsTemperature: false,
    supportsReasoning: true,
    defaultTemperature: null,
    defaultMaxOutputTokens: 2048,
    maxOutputTokensLimit: 4096,
  },
};

export const MODEL_LIST = Object.values(MODEL_CONFIGS);

export const REASONING_EFFORTS = ["minimal", "low", "medium", "high"];

export const RESPONSE_FORMATS = [
  {
    id: "text",
    label: "Standard Text",
    description: "Normal conversational text responses.",
  },
  {
    id: "json_object",
    label: "JSON Object",
    description: "Flexible valid JSON object output.",
  },
  {
    id: "json_schema",
    label: "Structured JSON",
    description: "Strict schema: answer, summary, key_points, confidence.",
  },
];

export const RESPONSE_FORMAT_IDS = new Set(RESPONSE_FORMATS.map((f) => f.id));

export const STRUCTURED_RESPONSE_SCHEMA = {
  type: "object",
  properties: {
    answer: {
      type: "string",
      description: "Complete, helpful answer to the user's request.",
    },
    summary: {
      type: "string",
      description: "One-sentence summary of the answer.",
    },
    key_points: {
      type: "array",
      items: { type: "string" },
      description: "Up to 5 concise takeaway bullet points.",
    },
    confidence: {
      type: "string",
      enum: ["low", "medium", "high"],
      description: "Estimated confidence level in the answer.",
    },
  },
  required: ["answer", "summary", "key_points", "confidence"],
  additionalProperties: false,
};

export const SYSTEM_PRESETS = {
  "Helpful Assistant":
    "You are a helpful, clear, and accurate AI assistant. Explain concepts simply and provide practical examples when useful.",
  "Python Tutor":
    "You are a patient senior Python engineer teaching a beginner. Break explanations into small steps, avoid unnecessary jargon, and include clean, well-commented code snippets.",
  "Senior Code Reviewer":
    "You are a senior software engineer performing a constructive code review. Highlight bugs, security issues, readability improvements, and edge cases.",
  "Concise Explainer":
    "You are a concise assistant. Answer directly in 3 to 5 sentences unless the user explicitly asks for more detail.",
  Custom: "",
};

export const STARTER_PROMPTS = [
  "Explain what an LLM token is using a simple analogy.",
  "Write a beginner-friendly JavaScript fetch example with error handling.",
  "Give me 3 best practices for keeping API keys secure in web apps.",
];

/**
 * Estimate API cost in USD from token usage and configured per-1M-token rates.
 * Always labeled as an estimate in the UI (pricing can change over time).
 */
export function calculateEstimatedCost(modelId, usage) {
  const cfg = MODEL_CONFIGS[modelId];
  if (!cfg || !usage) return 0;

  const inputTokens = Math.max(0, Number(usage.inputTokens) || 0);
  const cachedTokens = Math.min(inputTokens, Math.max(0, Number(usage.cachedTokens) || 0));
  const outputTokens = Math.max(0, Number(usage.outputTokens) || 0);
  const uncachedInputTokens = inputTokens - cachedTokens;

  const inputCost = (uncachedInputTokens / 1_000_000) * cfg.inputPer1M;
  const cachedCost = (cachedTokens / 1_000_000) * cfg.cachedInputPer1M;
  const outputCost = (outputTokens / 1_000_000) * cfg.outputPer1M;

  return inputCost + cachedCost + outputCost;
}

export function formatCostUsd(costUsd) {
  const value = Number(costUsd) || 0;
  if (value === 0) return "$0.000000";
  if (value < 0.01) return `$${value.toFixed(6)}`;
  return `$${value.toFixed(4)}`;
}

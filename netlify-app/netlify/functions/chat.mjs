import OpenAI from "openai";
import {
  DEFAULT_MODEL,
  MODEL_CONFIGS,
  REASONING_EFFORTS,
  RESPONSE_FORMAT_IDS,
  STRUCTURED_RESPONSE_SCHEMA,
  SYSTEM_PRESETS,
  calculateEstimatedCost,
} from "../../src/data/models.js";

const PLACEHOLDER_KEYS = new Set([
  "",
  "your_openai_api_key_here",
  "your-api-key-here",
  "sk-your-key-here",
]);

const ALLOWED_EFFORTS = new Set(REASONING_EFFORTS);
const MAX_HISTORY_MESSAGES = 60;
const MAX_MESSAGE_CHARS = 16000;
const MAX_SYSTEM_CHARS = 4000;

export class ChatApiError extends Error {
  constructor(message, { status = 500, hint = null, category = "general" } = {}) {
    super(message);
    this.name = "ChatApiError";
    this.status = status;
    this.hint = hint;
    this.category = category;
  }
}

function jsonResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

export function getApiConfigStatus(env = process.env) {
  const raw = typeof env?.OPENAI_API_KEY === "string" ? env.OPENAI_API_KEY.trim() : "";
  if (!raw) return "missing_key";
  if (PLACEHOLDER_KEYS.has(raw.toLowerCase())) return "placeholder_key";
  return "ok";
}

export function resolveDefaultModel(env = process.env) {
  const envModel = typeof env?.OPENAI_MODEL === "string" ? env.OPENAI_MODEL.trim() : "";
  if (envModel && MODEL_CONFIGS[envModel]) return envModel;
  return DEFAULT_MODEL;
}

export function validateChatRequest(body) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw new ChatApiError("Invalid request body.", {
      status: 400,
      hint: "Send a JSON object with your chat parameters.",
      category: "validation",
    });
  }

  const action = body.action === "test" ? "test" : "chat";
  const requestedModel =
    typeof body.model === "string" && body.model.trim() ? body.model.trim() : DEFAULT_MODEL;

  const modelConfig = MODEL_CONFIGS[requestedModel];
  if (!modelConfig) {
    throw new ChatApiError(`Unsupported model selected: '${requestedModel}'.`, {
      status: 400,
      hint: "Choose one of the configured models in the sidebar.",
      category: "validation",
    });
  }

  if (action === "test") {
    return {
      action,
      model: requestedModel,
      modelConfig,
      systemPrompt: "You are a connectivity check assistant. Reply concisely.",
      messages: [{ role: "user", content: "Reply with exactly: OK" }],
      temperature: modelConfig.supportsTemperature ? 0 : null,
      maxOutputTokens: 64,
      responseFormat: "text",
      reasoningEffort: "minimal",
    };
  }

  const responseFormat =
    typeof body.responseFormat === "string" ? body.responseFormat.trim() : "text";
  if (!RESPONSE_FORMAT_IDS.has(responseFormat)) {
    throw new ChatApiError(`Unsupported response format: '${responseFormat}'.`, {
      status: 400,
      hint: "Select Standard Text, JSON Object, or Structured JSON.",
      category: "validation",
    });
  }

  const systemPromptRaw = typeof body.systemPrompt === "string" ? body.systemPrompt.trim() : "";
  if (systemPromptRaw.length > MAX_SYSTEM_CHARS) {
    throw new ChatApiError(`System prompt exceeds ${MAX_SYSTEM_CHARS} characters.`, {
      status: 400,
      hint: "Shorten your custom system instructions and try again.",
      category: "validation",
    });
  }

  if (!Array.isArray(body.messages)) {
    throw new ChatApiError("Conversation messages must be an array.", {
      status: 400,
      hint: "Reload the page and try sending your message again.",
      category: "validation",
    });
  }

  const cleanedMessages = [];
  for (const item of body.messages.slice(-MAX_HISTORY_MESSAGES)) {
    if (!item || typeof item !== "object") continue;
    const role = typeof item.role === "string" ? item.role.trim() : "";
    const content = typeof item.content === "string" ? item.content.trim() : "";
    if ((role === "user" || role === "assistant") && content.length > 0) {
      if (content.length > MAX_MESSAGE_CHARS) {
        throw new ChatApiError(`A message exceeds ${MAX_MESSAGE_CHARS} characters.`, {
          status: 400,
          hint: "Shorten the message and try again.",
          category: "validation",
        });
      }
      cleanedMessages.push({ role, content });
    }
  }

  if (cleanedMessages.length === 0) {
    throw new ChatApiError("Cannot send an empty conversation to the API.", {
      status: 400,
      hint: "Type a message in the chat box first.",
      category: "validation",
    });
  }

  const rawMaxTokens = Number(body.maxOutputTokens);
  const defaultMax = modelConfig.defaultMaxOutputTokens;
  const maxOutputTokens = Number.isFinite(rawMaxTokens)
    ? Math.max(16, Math.min(Math.round(rawMaxTokens), modelConfig.maxOutputTokensLimit))
    : defaultMax;

  let temperature = null;
  if (modelConfig.supportsTemperature) {
    const rawTemp = body.temperature === null || body.temperature === undefined
      ? modelConfig.defaultTemperature
      : Number(body.temperature);
    if (Number.isFinite(rawTemp)) {
      temperature = Math.max(0, Math.min(2, rawTemp));
    } else {
      temperature = modelConfig.defaultTemperature;
    }
  }

  const requestedEffort =
    typeof body.reasoningEffort === "string" ? body.reasoningEffort.trim() : "medium";
  const reasoningEffort = ALLOWED_EFFORTS.has(requestedEffort) ? requestedEffort : "medium";

  return {
    action,
    model: requestedModel,
    modelConfig,
    systemPrompt: systemPromptRaw || SYSTEM_PRESETS["Helpful Assistant"],
    messages: cleanedMessages,
    temperature,
    maxOutputTokens,
    responseFormat,
    reasoningEffort,
  };
}

export function buildInputMessages(systemPrompt, messages, responseFormat = "text") {
  let effectiveSystem = (systemPrompt || "").trim() || SYSTEM_PRESETS["Helpful Assistant"];

  // OpenAI requires the prompt to mention JSON when using json_object mode.
  if (responseFormat === "json_object" && !effectiveSystem.toLowerCase().includes("json")) {
    effectiveSystem +=
      "\n\nRespond ONLY with a valid JSON object. Do not include markdown fences.";
  } else if (responseFormat === "json_schema") {
    effectiveSystem += "\n\nReturn your response following the required JSON schema precisely.";
  }

  return [
    { role: "system", content: effectiveSystem },
    ...messages.map((m) => ({ role: m.role, content: m.content })),
  ];
}

export function buildRequestPayload(params) {
  const {
    model,
    modelConfig,
    systemPrompt,
    messages,
    temperature,
    maxOutputTokens,
    responseFormat,
    reasoningEffort,
  } = params;

  const payload = {
    model,
    input: buildInputMessages(systemPrompt, messages, responseFormat),
    max_output_tokens: maxOutputTokens,
  };

  if (modelConfig.supportsTemperature && temperature !== null) {
    payload.temperature = temperature;
  } else if (modelConfig.supportsReasoning) {
    payload.reasoning = { effort: reasoningEffort };
  }

  if (responseFormat === "json_object") {
    payload.text = { format: { type: "json_object" } };
  } else if (responseFormat === "json_schema") {
    payload.text = {
      format: {
        type: "json_schema",
        name: "structured_assistant_response",
        strict: true,
        schema: STRUCTURED_RESPONSE_SCHEMA,
      },
    };
  } else {
    payload.text = { format: { type: "text" } };
  }

  return payload;
}

export function extractUsageTokens(usage) {
  if (!usage) {
    return {
      inputTokens: 0,
      cachedTokens: 0,
      outputTokens: 0,
      reasoningTokens: 0,
      totalTokens: 0,
    };
  }

  const inputTokens = Math.max(0, Number(usage.input_tokens ?? usage.prompt_tokens ?? 0) || 0);
  const outputTokens = Math.max(0, Number(usage.output_tokens ?? usage.completion_tokens ?? 0) || 0);
  const totalTokens = Math.max(0, Number(usage.total_tokens ?? inputTokens + outputTokens) || 0);
  const cachedTokens = Math.max(
    0,
    Number(
      usage.input_tokens_details?.cached_tokens ??
        usage.prompt_tokens_details?.cached_tokens ??
        0
    ) || 0
  );
  const reasoningTokens = Math.max(
    0,
    Number(
      usage.output_tokens_details?.reasoning_tokens ??
        usage.completion_tokens_details?.reasoning_tokens ??
        0
    ) || 0
  );

  return {
    inputTokens,
    cachedTokens,
    outputTokens,
    reasoningTokens,
    totalTokens,
  };
}

export function parseJsonIfRequested(rawText, responseFormat, status) {
  if (responseFormat !== "json_object" && responseFormat !== "json_schema") {
    return null;
  }

  try {
    const parsed = JSON.parse(rawText);
    if (parsed && typeof parsed === "object") {
      return parsed;
    }
    throw new Error("Top-level JSON value must be an object or array.");
  } catch {
    if (status === "incomplete") {
      throw new ChatApiError("The JSON response was cut off before it finished.", {
        status: 502,
        hint: "Increase 'Max Output Tokens' in the sidebar and try again.",
        category: "json_incomplete",
      });
    }
    throw new ChatApiError("The model returned invalid JSON that could not be parsed.", {
      status: 502,
      hint: "Try 'Structured JSON' or clarify your prompt.",
      category: "json_parse",
    });
  }
}

export function mapOpenAIError(err) {
  if (err instanceof ChatApiError) return err;

  if (err instanceof OpenAI.AuthenticationError || err?.name === "AuthenticationError") {
    return new ChatApiError("Authentication failed: your OpenAI API key was rejected.", {
      status: 401,
      hint: "Check OPENAI_API_KEY in Netlify environment variables (or netlify-app/.env for local dev).",
      category: "auth",
    });
  }

  if (err instanceof OpenAI.PermissionDeniedError || err?.name === "PermissionDeniedError") {
    return new ChatApiError("Permission denied: your API key cannot access this model or project.", {
      status: 403,
      hint: "Verify your OpenAI project permissions or choose another model.",
      category: "permission",
    });
  }

  if (err instanceof OpenAI.RateLimitError || err?.name === "RateLimitError") {
    return new ChatApiError("Rate limit reached or OpenAI API quota exceeded.", {
      status: 429,
      hint: "Wait a moment before retrying, or check your OpenAI billing & usage limits.",
      category: "rate_limit",
    });
  }

  if (err instanceof OpenAI.APITimeoutError || err?.name === "APITimeoutError") {
    return new ChatApiError("The request to OpenAI timed out.", {
      status: 504,
      hint: "Lower Max Output Tokens or try again in a moment.",
      category: "timeout",
    });
  }

  if (err instanceof OpenAI.APIConnectionError || err?.name === "APIConnectionError") {
    return new ChatApiError("Network error: could not connect to the OpenAI API.", {
      status: 502,
      hint: "Check your internet connection and retry.",
      category: "network",
    });
  }

  if (err instanceof OpenAI.NotFoundError || err?.name === "NotFoundError") {
    return new ChatApiError("The requested model was not found on OpenAI.", {
      status: 404,
      hint: `Switch to another model (for example, ${DEFAULT_MODEL}) in the sidebar.`,
      category: "not_found",
    });
  }

  if (err instanceof OpenAI.BadRequestError || err?.name === "BadRequestError") {
    return new ChatApiError("OpenAI rejected this request due to an invalid parameter or prompt.", {
      status: 400,
      hint: typeof err?.message === "string" ? err.message : "Adjust your settings and try again.",
      category: "bad_request",
    });
  }

  if (err instanceof OpenAI.APIStatusError || err?.name === "APIStatusError") {
    const code = err?.status ?? "unknown";
    return new ChatApiError(`OpenAI API returned an unexpected status error (HTTP ${code}).`, {
      status: 502,
      hint: "Wait briefly and retry.",
      category: "api_status",
    });
  }

  if (err instanceof OpenAI.OpenAIError || err?.name === "OpenAIError") {
    return new ChatApiError("An OpenAI SDK error occurred while processing the request.", {
      status: 502,
      hint: "Retry in a moment or verify your server configuration.",
      category: "openai",
    });
  }

  return new ChatApiError("An unexpected server error occurred while processing your request.", {
    status: 500,
    hint: "Please try again.",
    category: "unexpected",
  });
}

export function createChatHandler({
  getEnv = () => process.env,
  createClient = (apiKey) => new OpenAI({ apiKey, timeout: 45_000, maxRetries: 2 }),
} = {}) {
  return async function handleChatRequest(request) {
    const env = getEnv();
    const configStatus = getApiConfigStatus(env);
    const defaultModel = resolveDefaultModel(env);

    if (request.method === "GET") {
      return jsonResponse({
        ok: true,
        configured: configStatus === "ok",
        configStatus,
        provider: "openai",
        defaultModel,
      });
    }

    if (request.method !== "POST") {
      return jsonResponse(
        {
          error: {
            message: `Method ${request.method} is not allowed.`,
            hint: "Use GET to check status or POST to send a chat message.",
            category: "method",
          },
        },
        405,
        { Allow: "GET, POST" }
      );
    }

    if (configStatus !== "ok") {
      const message =
        configStatus === "placeholder_key"
          ? "OPENAI_API_KEY is still set to a placeholder value."
          : "OPENAI_API_KEY is not configured on the server.";
      return jsonResponse(
        {
          error: {
            message,
            hint:
              "Add your real OPENAI_API_KEY in Netlify Site configuration → Environment variables (or netlify-app/.env when using `netlify dev`). Never prefix it with VITE_.",
            category: "auth",
          },
        },
        503
      );
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return jsonResponse(
        {
          error: {
            message: "Request body must be valid JSON.",
            hint: "Check the request payload and Content-Type header.",
            category: "validation",
          },
        },
        400
      );
    }

    try {
      const params = validateChatRequest(body);
      const payload = buildRequestPayload(params);
      const client = createClient(env.OPENAI_API_KEY.trim());

      const start = performance.now();
      let response;
      try {
        response = await client.responses.create(payload);
      } catch (err) {
        throw mapOpenAIError(err);
      }
      const latencySeconds = (performance.now() - start) / 1000;

      const outputText =
        typeof response?.output_text === "string" ? response.output_text.trim() : "";
      const status = String(response?.status || "completed");

      if (!outputText) {
        throw new ChatApiError("The model returned an empty response.", {
          status: 502,
          hint: "Try rephrasing your message or increasing Max Output Tokens.",
          category: "empty_response",
        });
      }

      const parsedJson = parseJsonIfRequested(outputText, params.responseFormat, status);
      const usage = extractUsageTokens(response?.usage);
      const estimatedCostUsd = calculateEstimatedCost(params.model, usage);

      return jsonResponse({
        content: outputText,
        parsedJson,
        meta: {
          model: params.model,
          responseFormat: params.responseFormat,
          inputTokens: usage.inputTokens,
          cachedTokens: usage.cachedTokens,
          outputTokens: usage.outputTokens,
          reasoningTokens: usage.reasoningTokens,
          totalTokens: usage.totalTokens,
          estimatedCostUsd,
          latencySeconds,
          status,
        },
      });
    } catch (err) {
      const mapped = mapOpenAIError(err);
      return jsonResponse(
        {
          error: {
            message: mapped.message,
            hint: mapped.hint,
            category: mapped.category,
          },
        },
        mapped.status
      );
    }
  };
}

export default createChatHandler();

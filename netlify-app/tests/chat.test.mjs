import assert from "node:assert/strict";
import { describe, it } from "node:test";
import OpenAI from "openai";
import {
  buildInputMessages,
  buildRequestPayload,
  createChatHandler,
  extractUsageTokens,
  getApiConfigStatus,
  parseJsonIfRequested,
  validateChatRequest,
} from "../netlify/functions/chat.mjs";
import { calculateEstimatedCost } from "../src/data/models.js";

function makeJsonRequest(body, method = "POST") {
  return new Request("http://localhost:8888/.netlify/functions/chat", {
    method,
    headers: { "Content-Type": "application/json" },
    body: method === "POST" ? JSON.stringify(body) : undefined,
  });
}

describe("getApiConfigStatus", () => {
  it("detects missing, placeholder, and valid keys", () => {
    assert.equal(getApiConfigStatus({}), "missing_key");
    assert.equal(getApiConfigStatus({ OPENAI_API_KEY: "   " }), "missing_key");
    assert.equal(
      getApiConfigStatus({ OPENAI_API_KEY: "your_openai_api_key_here" }),
      "placeholder_key"
    );
    assert.equal(getApiConfigStatus({ OPENAI_API_KEY: "sk-test-real" }), "ok");
  });
});

describe("buildInputMessages", () => {
  it("injects JSON instruction when responseFormat is json_object", () => {
    const msgs = buildInputMessages(
      "You are helpful.",
      [{ role: "user", content: "List 2 fruits." }],
      "json_object"
    );
    assert.equal(msgs[0].role, "system");
    assert.match(msgs[0].content, /json/i);
    assert.equal(msgs[1].role, "user");
  });

  it("does not duplicate JSON note if system prompt already mentions JSON", () => {
    const msgs = buildInputMessages(
      "Always respond as JSON.",
      [{ role: "user", content: "Hi" }],
      "json_object"
    );
    assert.equal(msgs[0].content, "Always respond as JSON.");
  });
});

describe("validateChatRequest & buildRequestPayload", () => {
  it("attaches temperature for GPT-4.1 models and omits reasoning", () => {
    const validated = validateChatRequest({
      model: "gpt-4.1-mini",
      messages: [{ role: "user", content: "Hello" }],
      temperature: 1.2,
      maxOutputTokens: 512,
      responseFormat: "text",
      reasoningEffort: "high",
    });
    const payload = buildRequestPayload(validated);
    assert.equal(payload.temperature, 1.2);
    assert.equal(payload.reasoning, undefined);
    assert.deepEqual(payload.text, { format: { type: "text" } });
  });

  it("uses reasoning effort and omits temperature for GPT-5 models", () => {
    const validated = validateChatRequest({
      model: "gpt-5-mini",
      messages: [{ role: "user", content: "Solve this" }],
      temperature: 0.9,
      maxOutputTokens: 2048,
      responseFormat: "json_schema",
      reasoningEffort: "high",
    });
    const payload = buildRequestPayload(validated);
    assert.equal(payload.temperature, undefined);
    assert.deepEqual(payload.reasoning, { effort: "high" });
    assert.equal(payload.text.format.type, "json_schema");
    assert.equal(payload.text.format.strict, true);
  });

  it("rejects unsupported models and empty message arrays", () => {
    assert.throws(
      () =>
        validateChatRequest({
          model: "nonexistent-model",
          messages: [{ role: "user", content: "Hi" }],
        }),
      /Unsupported model/
    );
    assert.throws(
      () =>
        validateChatRequest({
          model: "gpt-4.1-mini",
          messages: [{ role: "user", content: "   " }],
        }),
      /empty conversation/i
    );
  });
});

describe("usage, cost, and JSON parsing", () => {
  it("extracts cached and reasoning token counts safely", () => {
    const usage = extractUsageTokens({
      input_tokens: 1000,
      output_tokens: 500,
      total_tokens: 1500,
      input_tokens_details: { cached_tokens: 200 },
      output_tokens_details: { reasoning_tokens: 120 },
    });
    assert.deepEqual(usage, {
      inputTokens: 1000,
      cachedTokens: 200,
      outputTokens: 500,
      reasoningTokens: 120,
      totalTokens: 1500,
    });

    const cost = calculateEstimatedCost("gpt-4.1-mini", usage);
    // (800/1M)*0.40 + (200/1M)*0.10 + (500/1M)*1.60 = 0.00032 + 0.00002 + 0.0008 = 0.00114
    assert.ok(Math.abs(cost - 0.00114) < 1e-12);
  });

  it("parses valid JSON and throws helpful errors on invalid/incomplete JSON", () => {
    const parsed = parseJsonIfRequested('{"ok":true}', "json_object", "completed");
    assert.deepEqual(parsed, { ok: true });

    assert.throws(
      () => parseJsonIfRequested("{bad", "json_object", "incomplete"),
      /cut off/i
    );
    assert.throws(
      () => parseJsonIfRequested("not json", "json_object", "completed"),
      /invalid JSON/i
    );
  });
});

describe("createChatHandler", () => {
  it("returns safe GET status without exposing secrets", async () => {
    const handler = createChatHandler({
      getEnv: () => ({ OPENAI_API_KEY: "sk-secret-value-123", OPENAI_MODEL: "gpt-4.1-nano" }),
    });
    const res = await handler(new Request("http://localhost:8888/.netlify/functions/chat"));
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.configured, true);
    assert.equal(body.defaultModel, "gpt-4.1-nano");
    assert.equal(JSON.stringify(body).includes("sk-secret"), false);
  });

  it("rejects unsupported HTTP methods with 405", async () => {
    const handler = createChatHandler({ getEnv: () => ({ OPENAI_API_KEY: "sk-test" }) });
    const res = await handler(
      new Request("http://localhost:8888/.netlify/functions/chat", { method: "DELETE" })
    );
    assert.equal(res.status, 405);
    assert.equal(res.headers.get("allow"), "GET, POST");
  });

  it("returns 503 when OPENAI_API_KEY is missing", async () => {
    const handler = createChatHandler({ getEnv: () => ({}) });
    const res = await handler(
      makeJsonRequest({ model: "gpt-4.1-mini", messages: [{ role: "user", content: "Hi" }] })
    );
    assert.equal(res.status, 503);
    const data = await res.json();
    assert.equal(data.error.category, "auth");
  });

  it("returns structured JSON output and token usage from mocked OpenAI client", async () => {
    const sampleJson = {
      answer: "Tokens are chunks of text.",
      summary: "Text split into pieces.",
      key_points: ["~4 characters per token"],
      confidence: "high",
    };

    let capturedPayload = null;
    const mockClient = {
      responses: {
        async create(payload) {
          capturedPayload = payload;
          return {
            output_text: JSON.stringify(sampleJson),
            status: "completed",
            usage: {
              input_tokens: 100,
              output_tokens: 50,
              total_tokens: 150,
              input_tokens_details: { cached_tokens: 0 },
              output_tokens_details: { reasoning_tokens: 0 },
            },
          };
        },
      },
    };

    const handler = createChatHandler({
      getEnv: () => ({ OPENAI_API_KEY: "sk-test" }),
      createClient: () => mockClient,
    });

    const res = await handler(
      makeJsonRequest({
        model: "gpt-4.1-mini",
        systemPrompt: "Be concise.",
        messages: [{ role: "user", content: "What is a token?" }],
        responseFormat: "json_schema",
        temperature: 0.3,
        maxOutputTokens: 512,
      })
    );

    assert.equal(res.status, 200);
    const data = await res.json();
    assert.deepEqual(data.parsedJson, sampleJson);
    assert.equal(data.meta.totalTokens, 150);
    assert.ok(data.meta.estimatedCostUsd > 0);
    assert.equal(capturedPayload.model, "gpt-4.1-mini");
    assert.equal(capturedPayload.text.format.type, "json_schema");
  });

  it("supports action='test' probe", async () => {
    let capturedPayload = null;
    const handler = createChatHandler({
      getEnv: () => ({ OPENAI_API_KEY: "sk-test" }),
      createClient: () => ({
        responses: {
          async create(payload) {
            capturedPayload = payload;
            return {
              output_text: "OK",
              status: "completed",
              usage: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
            };
          },
        },
      }),
    });

    const res = await handler(makeJsonRequest({ action: "test", model: "gpt-5-nano" }));
    assert.equal(res.status, 200);
    const data = await res.json();
    assert.equal(data.content, "OK");
    assert.deepEqual(capturedPayload.reasoning, { effort: "minimal" });
    assert.equal(capturedPayload.temperature, undefined);
  });

  it("maps OpenAI AuthenticationError and RateLimitError cleanly", async () => {
    const authHandler = createChatHandler({
      getEnv: () => ({ OPENAI_API_KEY: "sk-invalid" }),
      createClient: () => ({
        responses: {
          async create() {
            throw new OpenAI.AuthenticationError(
              401,
              { message: "Incorrect API key" },
              "Incorrect API key",
              new Headers()
            );
          },
        },
      }),
    });

    const authRes = await authHandler(
      makeJsonRequest({ model: "gpt-4.1-mini", messages: [{ role: "user", content: "Hi" }] })
    );
    assert.equal(authRes.status, 401);
    const authData = await authRes.json();
    assert.equal(authData.error.category, "auth");

    const rateHandler = createChatHandler({
      getEnv: () => ({ OPENAI_API_KEY: "sk-test" }),
      createClient: () => ({
        responses: {
          async create() {
            throw new OpenAI.RateLimitError(
              429,
              { message: "Rate limit" },
              "Rate limit",
              new Headers()
            );
          },
        },
      }),
    });

    const rateRes = await rateHandler(
      makeJsonRequest({ model: "gpt-4.1-mini", messages: [{ role: "user", content: "Hi" }] })
    );
    assert.equal(rateRes.status, 429);
    const rateData = await rateRes.json();
    assert.equal(rateData.error.category, "rate_limit");
  });
});

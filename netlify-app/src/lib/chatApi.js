const CHAT_ENDPOINT = "/.netlify/functions/chat";

function createClientError(message, hint = null, category = "client") {
  const err = new Error(message);
  err.hint = hint;
  err.category = category;
  return err;
}

async function parseJsonSafe(response) {
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    return null;
  }
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export async function fetchServerStatus() {
  try {
    const response = await fetch(CHAT_ENDPOINT, {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    const data = await parseJsonSafe(response);
    if (!response.ok || !data || typeof data.configured !== "boolean") {
      return {
        reachable: false,
        configured: false,
        configStatus: "function_unavailable",
        defaultModel: null,
      };
    }

    return {
      reachable: true,
      configured: data.configured,
      configStatus: data.configStatus || (data.configured ? "ok" : "missing_key"),
      defaultModel: data.defaultModel || null,
    };
  } catch {
    return {
      reachable: false,
      configured: false,
      configStatus: "function_unavailable",
      defaultModel: null,
    };
  }
}

async function postChatPayload(payload) {
  let response;
  try {
    response = await fetch(CHAT_ENDPOINT, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
    });
  } catch {
    throw createClientError(
      "Could not reach the serverless chat endpoint.",
      "Check your network connection, or run the app locally with `netlify dev` instead of plain `npm run dev`.",
      "network"
    );
  }

  const data = await parseJsonSafe(response);

  if (!response.ok) {
    if (data?.error?.message) {
      throw createClientError(
        data.error.message,
        data.error.hint || null,
        data.error.category || "api"
      );
    }

    if (response.status === 404 || response.status === 405) {
      throw createClientError(
        "The Netlify Function endpoint (/.netlify/functions/chat) is not running.",
        "Start local development with `netlify dev` (port 8888) or deploy to Netlify.",
        "function_unavailable"
      );
    }

    throw createClientError(
      `Request failed with HTTP ${response.status}.`,
      "Check the Netlify Function logs and try again.",
      "http"
    );
  }

  if (!data || typeof data.content !== "string" || !data.meta) {
    throw createClientError(
      "Received an unexpected response format from the server.",
      "Verify that /.netlify/functions/chat is deployed correctly.",
      "invalid_response"
    );
  }

  return data;
}

export function sendChatMessage({
  model,
  messages,
  systemPrompt,
  temperature,
  maxOutputTokens,
  responseFormat,
  reasoningEffort,
}) {
  return postChatPayload({
    action: "chat",
    model,
    messages,
    systemPrompt,
    temperature,
    maxOutputTokens,
    responseFormat,
    reasoningEffort,
  });
}

export function testApiConnection(model) {
  return postChatPayload({
    action: "test",
    model,
  });
}

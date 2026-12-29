import { useEffect, useRef, useState } from "react";
import {
  DEFAULT_MODEL,
  MODEL_CONFIGS,
  STARTER_PROMPTS,
  SYSTEM_PRESETS,
  formatCostUsd,
} from "./data/models.js";
import { fetchServerStatus, sendChatMessage, testApiConnection } from "./lib/chatApi.js";
import ChatMessage from "./components/ChatMessage.jsx";
import Sidebar from "./components/Sidebar.jsx";

function createEmptyTotals() {
  return {
    inputTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
    totalTokens: 0,
    costUsd: 0,
    requests: 0,
  };
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [totals, setTotals] = useState(createEmptyTotals);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [lastError, setLastError] = useState(null);

  const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL);
  const [temperature, setTemperature] = useState(MODEL_CONFIGS[DEFAULT_MODEL].defaultTemperature);
  const [reasoningEffort, setReasoningEffort] = useState("medium");
  const [maxOutputTokens, setMaxOutputTokens] = useState(
    MODEL_CONFIGS[DEFAULT_MODEL].defaultMaxOutputTokens
  );
  const [responseFormat, setResponseFormat] = useState("text");
  const [systemPreset, setSystemPreset] = useState("Helpful Assistant");
  const [systemPrompt, setSystemPrompt] = useState(SYSTEM_PRESETS["Helpful Assistant"]);

  const [serverStatus, setServerStatus] = useState({
    loading: true,
    reachable: false,
    configured: false,
    configStatus: "checking",
  });
  const [isTestingConnection, setIsTestingConnection] = useState(false);
  const [connectionResult, setConnectionResult] = useState(null);

  const messagesEndRef = useRef(null);
  const composerRef = useRef(null);

  useEffect(() => {
    let active = true;
    fetchServerStatus().then((status) => {
      if (!active) return;
      setServerStatus({ loading: false, ...status });
      if (status.defaultModel && MODEL_CONFIGS[status.defaultModel]) {
        const cfg = MODEL_CONFIGS[status.defaultModel];
        setSelectedModel(status.defaultModel);
        setMaxOutputTokens(cfg.defaultMaxOutputTokens);
        if (cfg.supportsTemperature && cfg.defaultTemperature !== null) {
          setTemperature(cfg.defaultTemperature);
        }
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  function handleModelChange(nextModel) {
    const cfg = MODEL_CONFIGS[nextModel];
    if (!cfg) return;
    setSelectedModel(nextModel);
    setMaxOutputTokens(cfg.defaultMaxOutputTokens);
    if (cfg.supportsTemperature && cfg.defaultTemperature !== null) {
      setTemperature(cfg.defaultTemperature);
    }
    setConnectionResult(null);
  }

  function handleSystemPresetChange(preset) {
    setSystemPreset(preset);
    if (preset !== "Custom") {
      setSystemPrompt(SYSTEM_PRESETS[preset]);
    }
  }

  function handleSystemPromptChange(value) {
    setSystemPrompt(value);
    if (systemPreset !== "Custom" && value !== SYSTEM_PRESETS[systemPreset]) {
      setSystemPreset("Custom");
    }
  }

  function handleClearChat() {
    setMessages([]);
    setTotals(createEmptyTotals());
    setLastError(null);
    setConnectionResult(null);
    composerRef.current?.focus();
  }

  function handleExportJson() {
    const payload = {
      exportedAtUtc: new Date().toISOString(),
      model: selectedModel,
      responseFormat,
      systemPrompt,
      sessionTotals: totals,
      messages,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    link.href = url;
    link.download = `chat_export_${stamp}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  async function handleTestConnection() {
    setIsTestingConnection(true);
    setConnectionResult(null);
    try {
      const probe = await testApiConnection(selectedModel);
      setConnectionResult({
        level: "success",
        text: `Connected to ${probe.meta.model} in ${probe.meta.latencySeconds.toFixed(2)}s (${probe.meta.totalTokens} tokens, ${formatCostUsd(probe.meta.estimatedCostUsd)}).`,
      });
      setServerStatus((prev) => ({
        ...prev,
        reachable: true,
        configured: true,
        configStatus: "ok",
      }));
    } catch (err) {
      setConnectionResult({
        level: "error",
        text: err.hint ? `${err.message} — ${err.hint}` : err.message,
      });
    } finally {
      setIsTestingConnection(false);
    }
  }

  async function submitMessage(rawText) {
    const text = rawText.trim();
    if (!text || isSending || !serverStatus.configured) return;

    const userEntry = {
      id: `user-${Date.now()}`,
      role: "user",
      content: text,
    };

    const nextMessages = [...messages, userEntry];
    setMessages(nextMessages);
    setDraft("");
    setLastError(null);
    setIsSending(true);

    const historyForApi = nextMessages.map((m) => ({
      role: m.role,
      content: m.content,
    }));

    const cfg = MODEL_CONFIGS[selectedModel];
    try {
      const reply = await sendChatMessage({
        model: selectedModel,
        messages: historyForApi,
        systemPrompt,
        temperature: cfg.supportsTemperature ? temperature : null,
        maxOutputTokens,
        responseFormat,
        reasoningEffort,
      });

      const assistantEntry = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: reply.content,
        parsedJson: reply.parsedJson || null,
        meta: reply.meta,
      };

      setMessages((prev) => [...prev, assistantEntry]);
      setTotals((prev) => ({
        inputTokens: prev.inputTokens + reply.meta.inputTokens,
        cachedTokens: prev.cachedTokens + reply.meta.cachedTokens,
        outputTokens: prev.outputTokens + reply.meta.outputTokens,
        reasoningTokens: prev.reasoningTokens + reply.meta.reasoningTokens,
        totalTokens: prev.totalTokens + reply.meta.totalTokens,
        costUsd: prev.costUsd + reply.meta.estimatedCostUsd,
        requests: prev.requests + 1,
      }));
    } catch (err) {
      // Remove the unanswered user message so history stays clean on retry.
      setMessages(messages);
      setDraft(text);
      setLastError({
        message: err.message,
        hint: err.hint || null,
      });
    } finally {
      setIsSending(false);
      composerRef.current?.focus();
    }
  }

  function handleFormSubmit(e) {
    e.preventDefault();
    submitMessage(draft);
  }

  function handleComposerKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitMessage(draft);
    }
  }

  const serverReady = serverStatus.reachable && serverStatus.configured;

  let statusPillClass = "pill-checking";
  let statusPillText = "Checking server...";
  if (!serverStatus.loading) {
    if (serverReady) {
      statusPillClass = "pill-ok";
      statusPillText = "API Key Ready";
    } else if (serverStatus.configStatus === "function_unavailable") {
      statusPillClass = "pill-warn";
      statusPillText = "Function Offline";
    } else {
      statusPillClass = "pill-warn";
      statusPillText = "API Key Missing";
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        selectedModel={selectedModel}
        onModelChange={handleModelChange}
        temperature={temperature}
        onTemperatureChange={setTemperature}
        reasoningEffort={reasoningEffort}
        onReasoningEffortChange={setReasoningEffort}
        maxOutputTokens={maxOutputTokens}
        onMaxOutputTokensChange={setMaxOutputTokens}
        responseFormat={responseFormat}
        onResponseFormatChange={setResponseFormat}
        systemPreset={systemPreset}
        onSystemPresetChange={handleSystemPresetChange}
        systemPrompt={systemPrompt}
        onSystemPromptChange={handleSystemPromptChange}
        totals={totals}
        hasMessages={messages.length > 0}
        onClearChat={handleClearChat}
        onExportJson={handleExportJson}
        onTestConnection={handleTestConnection}
        isTestingConnection={isTestingConnection}
        connectionResult={connectionResult}
        serverReady={serverStatus.reachable}
        isSending={isSending}
      />

      <div className="main-pane">
        <header className="top-header">
          <div className="header-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open settings"
            >
              ☰
            </button>
            <div>
              <h1>AI Chat Assistant</h1>
              <p className="subtitle">OpenAI Responses API · React · Vite · Netlify Functions</p>
            </div>
          </div>

          <div className={`status-pill ${statusPillClass}`}>
            <span className="status-dot" aria-hidden="true" />
            {statusPillText}
          </div>
        </header>

        <main className="chat-scroll">
          <div className="chat-container">
            {!serverStatus.loading && !serverReady && (
              <div className="setup-banner" role="alert">
                {serverStatus.configStatus === "function_unavailable" ? (
                  <>
                    <strong>Serverless function not detected.</strong>
                    <p>
                      To run the frontend together with <code>/.netlify/functions/chat</code>{" "}
                      locally, start the app with <code>netlify dev</code> (usually{" "}
                      <code>http://localhost:8888</code>) instead of plain <code>npm run dev</code>.
                      When deployed to Netlify, this endpoint runs automatically.
                    </p>
                  </>
                ) : serverStatus.configStatus === "placeholder_key" ? (
                  <>
                    <strong>Setup required: placeholder API key detected.</strong>
                    <p>
                      Replace the placeholder <code>OPENAI_API_KEY</code> in{" "}
                      <code>netlify-app/.env</code> (local) or in Netlify Site configuration →
                      Environment variables. Never prefix secrets with <code>VITE_</code>.
                    </p>
                  </>
                ) : (
                  <>
                    <strong>Setup required: OPENAI_API_KEY is missing on the server.</strong>
                    <p>
                      Add <code>OPENAI_API_KEY=sk-...</code> inside <code>netlify-app/.env</code>{" "}
                      for local <code>netlify dev</code>, or in Netlify Site configuration →
                      Environment variables when deployed. Your key stays strictly server-side.
                    </p>
                  </>
                )}
              </div>
            )}

            {messages.length === 0 ? (
              <section className="empty-state">
                <h2>Start a conversation</h2>
                <p>
                  Adjust the <strong>model</strong>, <strong>temperature or reasoning effort</strong>
                  , <strong>response format</strong>, and <strong>system instructions</strong> in
                  the sidebar, then ask a question below.
                </p>
                <div className="starter-grid">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      className="starter-card"
                      disabled={!serverReady || isSending}
                      onClick={() => submitMessage(prompt)}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </section>
            ) : (
              <div className="message-list">
                {messages.map((msg) => (
                  <ChatMessage key={msg.id} message={msg} />
                ))}
                {isSending && (
                  <div className="message-row message-assistant">
                    <div className="avatar avatar-assistant" aria-hidden="true">
                      AI
                    </div>
                    <div className="message-content-wrap">
                      <div className="message-header">
                        <span className="message-role">Assistant</span>
                      </div>
                      <div className="message-bubble bubble-assistant thinking-bubble">
                        <span className="dot" />
                        <span className="dot" />
                        <span className="dot" />
                        <span className="thinking-text">Thinking with {selectedModel}...</span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            {lastError && (
              <div className="error-banner" role="alert">
                <strong>{lastError.message}</strong>
                {lastError.hint && <p className="error-hint">Hint: {lastError.hint}</p>}
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </main>

        <footer className="composer-bar">
          <form className="composer-form" onSubmit={handleFormSubmit}>
            <textarea
              ref={composerRef}
              className="composer-input"
              rows="1"
              placeholder={
                serverReady
                  ? "Type your message... (Enter to send, Shift+Enter for new line)"
                  : "Configure OPENAI_API_KEY on the server to start chatting..."
              }
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={handleComposerKeyDown}
              disabled={!serverReady || isSending}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!serverReady || isSending || !draft.trim()}
            >
              {isSending ? "Sending..." : "Send"}
            </button>
          </form>
        </footer>
      </div>
    </div>
  );
}

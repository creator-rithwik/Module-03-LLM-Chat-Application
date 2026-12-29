import {
  MODEL_CONFIGS,
  MODEL_LIST,
  REASONING_EFFORTS,
  RESPONSE_FORMATS,
  SYSTEM_PRESETS,
  formatCostUsd,
} from "../data/models.js";

export default function Sidebar({
  isOpen,
  onClose,
  selectedModel,
  onModelChange,
  temperature,
  onTemperatureChange,
  reasoningEffort,
  onReasoningEffortChange,
  maxOutputTokens,
  onMaxOutputTokensChange,
  responseFormat,
  onResponseFormatChange,
  systemPreset,
  onSystemPresetChange,
  systemPrompt,
  onSystemPromptChange,
  totals,
  hasMessages,
  onClearChat,
  onExportJson,
  onTestConnection,
  isTestingConnection,
  connectionResult,
  serverReady,
  isSending,
}) {
  const modelCfg = MODEL_CONFIGS[selectedModel];
  const currentFormat = RESPONSE_FORMATS.find((f) => f.id === responseFormat);

  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`sidebar ${isOpen ? "sidebar-open" : ""}`} aria-label="Chat settings">
        <div className="sidebar-top">
          <h2>Settings</h2>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onClose}
            aria-label="Close settings"
          >
            ✕
          </button>
        </div>

        <div className="sidebar-scroll">
          {/* Model selection */}
          <section className="sidebar-section">
            <label className="field-label" htmlFor="model-select">
              Model
            </label>
            <select
              id="model-select"
              className="select-input"
              value={selectedModel}
              onChange={(e) => onModelChange(e.target.value)}
            >
              {MODEL_LIST.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id} — {m.badge}
                </option>
              ))}
            </select>
            <p className="field-hint">{modelCfg.description}</p>
            <p className="pricing-line">
              <span>${modelCfg.inputPer1M.toFixed(2)}</span> in ·{" "}
              <span>${modelCfg.cachedInputPer1M.toFixed(3)}</span> cached ·{" "}
              <span>${modelCfg.outputPer1M.toFixed(2)}</span> out{" "}
              <span className="muted">/ 1M</span>
            </p>
          </section>

          {/* Temperature vs Reasoning Effort */}
          <section className="sidebar-section">
            {modelCfg.supportsTemperature ? (
              <>
                <div className="slider-header">
                  <label className="field-label" htmlFor="temperature-range">
                    Temperature
                  </label>
                  <span className="slider-value">{temperature.toFixed(1)}</span>
                </div>
                <input
                  id="temperature-range"
                  type="range"
                  className="range-input"
                  min="0"
                  max="2"
                  step="0.1"
                  value={temperature}
                  onChange={(e) => onTemperatureChange(Number(e.target.value))}
                />
                <p className="field-hint">
                  Lower (0.0–0.3) for focused answers; higher (0.8–1.2) for creativity.
                </p>
              </>
            ) : (
              <>
                <div className="info-box">
                  This reasoning model ignores <code>temperature</code>. Choose{" "}
                  <strong>Reasoning Effort</strong> instead.
                </div>
                <span className="field-label">Reasoning Effort</span>
                <div className="segmented-control" role="group" aria-label="Reasoning effort">
                  {REASONING_EFFORTS.map((effort) => (
                    <button
                      key={effort}
                      type="button"
                      className={`segment-btn ${reasoningEffort === effort ? "active" : ""}`}
                      onClick={() => onReasoningEffortChange(effort)}
                    >
                      {effort}
                    </button>
                  ))}
                </div>
                <p className="field-hint">
                  Higher effort improves complex reasoning but uses more output tokens.
                </p>
              </>
            )}

            <div className="slider-header spaced-top">
              <label className="field-label" htmlFor="max-tokens-range">
                Max Output Tokens
              </label>
              <span className="slider-value">{maxOutputTokens.toLocaleString()}</span>
            </div>
            <input
              id="max-tokens-range"
              type="range"
              className="range-input"
              min="64"
              max={modelCfg.maxOutputTokensLimit}
              step="64"
              value={maxOutputTokens}
              onChange={(e) => onMaxOutputTokensChange(Number(e.target.value))}
            />
          </section>

          {/* Response format */}
          <section className="sidebar-section">
            <label className="field-label" htmlFor="format-select">
              Response Format
            </label>
            <select
              id="format-select"
              className="select-input"
              value={responseFormat}
              onChange={(e) => onResponseFormatChange(e.target.value)}
            >
              {RESPONSE_FORMATS.map((fmt) => (
                <option key={fmt.id} value={fmt.id}>
                  {fmt.label}
                </option>
              ))}
            </select>
            {currentFormat && <p className="field-hint">{currentFormat.description}</p>}
          </section>

          {/* System instructions */}
          <section className="sidebar-section">
            <h3>System Instructions</h3>
            <label className="field-label" htmlFor="preset-select">
              Role Preset
            </label>
            <select
              id="preset-select"
              className="select-input"
              value={systemPreset}
              onChange={(e) => onSystemPresetChange(e.target.value)}
            >
              {Object.keys(SYSTEM_PRESETS).map((preset) => (
                <option key={preset} value={preset}>
                  {preset}
                </option>
              ))}
            </select>

            <label className="field-label spaced-top" htmlFor="system-prompt">
              Custom System Prompt
            </label>
            <textarea
              id="system-prompt"
              className="textarea-input"
              rows="4"
              value={systemPrompt}
              onChange={(e) => onSystemPromptChange(e.target.value)}
              placeholder="e.g., You are a Python tutor. Explain step by step."
            />
          </section>

          {/* Session metrics */}
          <section className="sidebar-section">
            <h3>Session Usage & Cost</h3>
            <div className="metrics-grid">
              <div className="metric-card">
                <span className="metric-label">Total Tokens</span>
                <span className="metric-value">{totals.totalTokens.toLocaleString()}</span>
              </div>
              <div className="metric-card">
                <span className="metric-label">Est. Cost</span>
                <span className="metric-value">{formatCostUsd(totals.costUsd)}</span>
              </div>
            </div>
            <p className="field-hint">
              Turns: <strong>{totals.requests}</strong> · In:{" "}
              <strong>{totals.inputTokens.toLocaleString()}</strong> (Cached:{" "}
              {totals.cachedTokens.toLocaleString()}) · Out:{" "}
              <strong>{totals.outputTokens.toLocaleString()}</strong>
            </p>
            <details className="help-expander">
              <summary>How tokens & pricing work</summary>
              <ul>
                <li>
                  <strong>Tokens</strong> are chunks of text (~4 characters in English).
                </li>
                <li>
                  <strong>Input tokens</strong> include your system prompt, chat history, and new
                  message.
                </li>
                <li>
                  <strong>Cached tokens</strong> are repeated prefixes billed at a lower rate.
                </li>
                <li>
                  <strong>Output tokens</strong> include hidden reasoning tokens on GPT-5 models.
                </li>
              </ul>
            </details>
          </section>

          {/* Actions */}
          <section className="sidebar-section sidebar-actions">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onClearChat}
              disabled={isSending}
            >
              Clear Chat / New Conversation
            </button>

            {hasMessages && (
              <button type="button" className="btn btn-secondary" onClick={onExportJson}>
                Download Chat (JSON)
              </button>
            )}

            <button
              type="button"
              className="btn btn-outline"
              onClick={onTestConnection}
              disabled={isTestingConnection || !serverReady}
            >
              {isTestingConnection ? "Testing connection..." : "Test API Connection"}
            </button>

            {connectionResult && (
              <div
                className={`status-alert ${
                  connectionResult.level === "success" ? "alert-success" : "alert-error"
                }`}
              >
                {connectionResult.text}
              </div>
            )}
          </section>
        </div>
      </aside>
    </>
  );
}

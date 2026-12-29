import { useState } from "react";
import { formatCostUsd } from "../data/models.js";

function sanitizeUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.href;
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Render inline markdown safely as React nodes (never uses dangerouslySetInnerHTML).
 * Supports inline code, bold, italic, and http(s) links.
 */
function renderInline(text, keyPrefix) {
  const tokenRegex =
    /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|\[[^\]]+\]\((https?:\/\/[^\s)]+)\))/g;
  const nodes = [];
  let lastIndex = 0;
  let match;
  let partIdx = 0;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const key = `${keyPrefix}-${partIdx++}`;

    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={key} className="inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(<strong key={key}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      nodes.push(<em key={key}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith("[")) {
      const linkMatch = token.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/);
      const safeHref = linkMatch ? sanitizeUrl(linkMatch[2]) : null;
      if (linkMatch && safeHref) {
        nodes.push(
          <a key={key} href={safeHref} target="_blank" rel="noopener noreferrer">
            {linkMatch[1]}
          </a>
        );
      } else {
        nodes.push(token);
      }
    } else {
      nodes.push(token);
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="code-block">
      <div className="code-block-header">
        <span className="code-lang">{language || "code"}</span>
        <button type="button" className="copy-mini-btn" onClick={handleCopy}>
          {copied ? "Copied!" : "Copy"}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

function MarkdownContent({ content }) {
  const fenceRegex = /```([\w+-]*)\n?([\s\S]*?)```/g;
  const segments = [];
  let lastIndex = 0;
  let match;
  let segIdx = 0;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: "text",
        value: content.slice(lastIndex, match.index),
        key: `seg-${segIdx++}`,
      });
    }
    segments.push({
      type: "code",
      language: match[1] || "code",
      value: match[2].replace(/\n$/, ""),
      key: `seg-${segIdx++}`,
    });
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < content.length) {
    segments.push({
      type: "text",
      value: content.slice(lastIndex),
      key: `seg-${segIdx++}`,
    });
  }

  return (
    <div className="markdown-body">
      {segments.map((seg) => {
        if (seg.type === "code") {
          return <CodeBlock key={seg.key} language={seg.language} code={seg.value} />;
        }

        const blocks = seg.value.split(/\n{2,}/);
        return blocks.map((block, bIdx) => {
          const trimmed = block.trim();
          if (!trimmed) return null;
          const bKey = `${seg.key}-b${bIdx}`;

          const lines = trimmed.split("\n");
          const isHeading = lines.length === 1 && /^#{1,4}\s+/.test(trimmed);
          if (isHeading) {
            const level = trimmed.match(/^(#{1,4})/)[1].length;
            const headingText = trimmed.replace(/^#{1,4}\s+/, "");
            const HeadingTag = level <= 2 ? "h3" : "h4";
            return (
              <HeadingTag key={bKey} className="md-heading">
                {renderInline(headingText, bKey)}
              </HeadingTag>
            );
          }

          const isUnordered = lines.every((l) => /^\s*[-*]\s+/.test(l));
          if (isUnordered) {
            return (
              <ul key={bKey} className="md-list">
                {lines.map((line, lIdx) => (
                  <li key={`${bKey}-li${lIdx}`}>
                    {renderInline(line.replace(/^\s*[-*]\s+/, ""), `${bKey}-li${lIdx}`)}
                  </li>
                ))}
              </ul>
            );
          }

          const isOrdered = lines.every((l) => /^\s*\d+\.\s+/.test(l));
          if (isOrdered) {
            return (
              <ol key={bKey} className="md-list">
                {lines.map((line, lIdx) => (
                  <li key={`${bKey}-ol${lIdx}`}>
                    {renderInline(line.replace(/^\s*\d+\.\s+/, ""), `${bKey}-ol${lIdx}`)}
                  </li>
                ))}
              </ol>
            );
          }

          return (
            <p key={bKey} className="md-paragraph">
              {lines.map((line, lIdx) => (
                <span key={`${bKey}-ln${lIdx}`}>
                  {lIdx > 0 && <br />}
                  {renderInline(line, `${bKey}-ln${lIdx}`)}
                </span>
              ))}
            </p>
          );
        });
      })}
    </div>
  );
}

function isStrictSchemaPayload(obj) {
  return (
    obj &&
    typeof obj === "object" &&
    !Array.isArray(obj) &&
    typeof obj.answer === "string" &&
    typeof obj.summary === "string" &&
    Array.isArray(obj.key_points) &&
    typeof obj.confidence === "string"
  );
}

function JsonMessageView({ parsedJson, rawContent }) {
  const [showRaw, setShowRaw] = useState(false);
  const [copied, setCopied] = useState(false);
  const formattedJson = JSON.stringify(parsedJson, null, 2);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(showRaw ? rawContent : formattedJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  const strict = isStrictSchemaPayload(parsedJson);

  return (
    <div className="json-view">
      <div className="json-toolbar">
        <span className="json-badge">{strict ? "Structured JSON" : "JSON Object"}</span>
        <div className="json-actions">
          <button
            type="button"
            className="copy-mini-btn"
            onClick={() => setShowRaw((prev) => !prev)}
          >
            {showRaw ? "Formatted View" : "View Raw JSON"}
          </button>
          <button type="button" className="copy-mini-btn" onClick={handleCopy}>
            {copied ? "Copied!" : "Copy JSON"}
          </button>
        </div>
      </div>

      {strict && !showRaw ? (
        <div className="structured-card">
          <div className="structured-section">
            <div className="structured-label">Answer</div>
            <MarkdownContent content={parsedJson.answer} />
          </div>
          <div className="structured-section">
            <div className="structured-label">Summary</div>
            <p className="structured-summary">{parsedJson.summary}</p>
          </div>
          {parsedJson.key_points.length > 0 && (
            <div className="structured-section">
              <div className="structured-label">Key Points</div>
              <ul className="md-list">
                {parsedJson.key_points.map((pt, i) => (
                  <li key={`kp-${i}`}>{String(pt)}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="structured-footer">
            <span className={`confidence-pill confidence-${parsedJson.confidence}`}>
              Confidence: {parsedJson.confidence}
            </span>
          </div>
        </div>
      ) : (
        <pre className="json-pre">
          <code>{showRaw ? rawContent : formattedJson}</code>
        </pre>
      )}
    </div>
  );
}

export default function ChatMessage({ message }) {
  const [copiedMsg, setCopiedMsg] = useState(false);
  const isUser = message.role === "user";
  const meta = message.meta;

  async function handleCopyMessage() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedMsg(true);
      setTimeout(() => setCopiedMsg(false), 1800);
    } catch {
      setCopiedMsg(false);
    }
  }

  return (
    <article className={`message-row ${isUser ? "message-user" : "message-assistant"}`}>
      <div className={`avatar ${isUser ? "avatar-user" : "avatar-assistant"}`} aria-hidden="true">
        {isUser ? "You" : "AI"}
      </div>

      <div className="message-content-wrap">
        <div className="message-header">
          <span className="message-role">{isUser ? "You" : "Assistant"}</span>
          {!isUser && (
            <button
              type="button"
              className="copy-msg-btn"
              onClick={handleCopyMessage}
              title="Copy response"
            >
              {copiedMsg ? "Copied" : "Copy"}
            </button>
          )}
        </div>

        <div className={`message-bubble ${isUser ? "bubble-user" : "bubble-assistant"}`}>
          {!isUser && message.parsedJson ? (
            <JsonMessageView parsedJson={message.parsedJson} rawContent={message.content} />
          ) : isUser ? (
            <p className="user-text">{message.content}</p>
          ) : (
            <MarkdownContent content={message.content} />
          )}
        </div>

        {!isUser && meta && (
          <div className="meta-caption">
            <strong>{meta.model}</strong>
            <span>·</span>
            <span>
              In: {meta.inputTokens.toLocaleString()} (cached: {meta.cachedTokens.toLocaleString()})
            </span>
            <span>·</span>
            <span>
              Out: {meta.outputTokens.toLocaleString()}
              {meta.reasoningTokens > 0 ? ` (reasoning: ${meta.reasoningTokens})` : ""}
            </span>
            <span>·</span>
            <span>Total: {meta.totalTokens.toLocaleString()} tokens</span>
            <span>·</span>
            <span>Est. {formatCostUsd(meta.estimatedCostUsd)}</span>
            <span>·</span>
            <span>{meta.latencySeconds.toFixed(2)}s</span>
          </div>
        )}
      </div>
    </article>
  );
}

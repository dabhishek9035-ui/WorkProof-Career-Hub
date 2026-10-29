import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";

const ROUTE_LABEL = {
  "/": "Home",
  "/verify": "Verify an Offer",
  "/resume": "Resume Scorer",
  "/jobs": "Jobs",
};

export default function Assistant() {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "bot",
      text: "Hi! I'm the WorkProof assistant. Ask me how offer verification works, what the resume score means, or where to find things.",
      sources: [],
      links: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const listRef = useRef(null);

  function scrollDown() {
    requestAnimationFrame(() => {
      if (listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight;
    });
  }

  async function send() {
    const message = input.trim();
    if (!message || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text: message, sources: [], links: [] }]);
    setBusy(true);
    scrollDown();
    try {
      const reply = await api.post("/api/assistant/chat", { message });
      setMessages((m) => [
        ...m,
        { role: "bot", text: reply.answer, sources: reply.sources || [], links: reply.links || [] },
      ]);
    } catch (err) {
      setMessages((m) => [
        ...m,
        { role: "bot", text: `The assistant could not be reached: ${err.message}`, sources: [], links: [] },
      ]);
    } finally {
      setBusy(false);
      scrollDown();
    }
  }

  return (
    <>
      {open && (
        <div className="chat-panel">
          <div className="chat-head">
            <div>
              WorkProof Assistant
              <span>Answers only from WorkProof's own documentation</span>
            </div>
          </div>
          <div className="chat-messages" ref={listRef}>
            {messages.map((m, i) => (
              <div className={`chat-msg ${m.role}`} key={i}>
                {m.text}
                {m.role === "bot" && (m.sources.length > 0 || m.links.length > 0) && (
                  <div className="chat-sources">
                    {m.sources.length > 0 && <>Source: {m.sources.join(" · ")}<br /></>}
                    {m.links.map((l) => (
                      <Link to={l} key={l} onClick={() => setOpen(false)}>
                        Open {ROUTE_LABEL[l] || l} →
                      </Link>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {busy && <div className="chat-msg bot">Thinking…</div>}
          </div>
          <div className="chat-input-row">
            <input
              type="text"
              value={input}
              placeholder="Ask about verification, scores, statuses…"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && send()}
            />
            <button className="btn btn-primary btn-small" disabled={busy || !input.trim()} onClick={send}>
              Send
            </button>
          </div>
          <div className="chat-disclaimer">
            Grounded in WorkProof's docs only — it cannot judge a specific company and says so when unsure.
          </div>
        </div>
      )}
      <button
        className="chat-fab"
        title="WorkProof assistant"
        onClick={() => setOpen((o) => !o)}
        aria-label="Toggle assistant"
      >
        {open ? "×" : "💬"}
      </button>
    </>
  );
}

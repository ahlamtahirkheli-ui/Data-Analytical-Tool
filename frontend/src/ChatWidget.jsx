import { useEffect, useRef, useState } from "react";
import { apiPost } from "./api";
import "./ChatWidget.css";

const MORE = "More detail";

const STARTERS = [
  "Which country had the largest increase?",
  "Which age group grew the most?",
  "Who is predicted to lead in 2023?",
  "What do you suggest for BCD?",
];

export default function ChatWidget() {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const inputRef = useRef(null);
  const endRef = useRef(null);
  const launchRef = useRef(null);

  useEffect(() => {
    if (open && inputRef.current) inputRef.current.focus();
  }, [open]);

  useEffect(() => {
    if (endRef.current && endRef.current.scrollIntoView) endRef.current.scrollIntoView({ block: "end" });
  }, [messages, busy]);

  function close() {
    setOpen(false);
    if (launchRef.current) launchRef.current.focus();
  }

  async function ask(question, shown) {
    const text = question.trim();
    if (!text || busy) return;
    setMessages((m) => [...m, { role: "user", text: shown || text }]);
    setInput("");
    setBusy(true);
    try {
      const res = await apiPost("/chat", { question: text });
      setMessages((m) => [...m, { role: "bot", text: res.answer, sources: res.sources, suggestions: res.suggestions,
                                  hasMore: Boolean(res.has_more), question: text }]);
    } catch (err) {
      setMessages((m) => [...m, { role: "bot", text: err.message, error: true, suggestions: [] }]);
    } finally {
      setBusy(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    ask(input);
  }

  const last = messages[messages.length - 1];
  const moreChip = last && last.role === "bot" && last.hasMore ? [MORE] : [];
  const chips = messages.length === 0 ? STARTERS
    : last && last.role === "bot" ? [...moreChip, ...(last.suggestions || []).slice(0, moreChip.length ? 2 : 3)] : [];

  function pick(chip) {
    if (chip === MORE && last && last.question) ask(`${last.question.slice(0, 470)} more detail`, MORE);
    else ask(chip);
  }

  return (
    <>
      {open && (
        <div className="chat-panel" role="dialog" aria-label="Ask a question about the data"
             onKeyDown={(e) => e.key === "Escape" && close()}>
          <div className="chat-head">
            <h2>Ask about the data</h2>
            <button type="button" className="chat-close" onClick={close}>Close</button>
          </div>
          <div className="chat-log" role="log" aria-live="polite" aria-label="Conversation">
            {messages.length === 0 && (
              <div className="chat-msg bot">
                <p>Hi! I answer questions about the loaded dataset and the results in this dashboard. Pick a question below or type your own.</p>
              </div>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`chat-msg ${m.role}${m.error ? " error" : ""}`}>
                <p>{m.text}</p>
                {m.sources && m.sources.length > 0 && <p className="chat-source">Source: {m.sources.join("; ")}</p>}
              </div>
            ))}
            {busy && <div className="chat-msg bot"><p>Working it out...</p></div>}
            <div ref={endRef} />
          </div>
          {!busy && chips.length > 0 && (
            <div className="chat-chips">
              {chips.map((c) => (
                <button key={c} type="button" className="chat-chip" onClick={() => pick(c)}>{c}</button>
              ))}
            </div>
          )}
          <form className="chat-form" onSubmit={handleSubmit}>
            <label htmlFor="chat-input" className="visually-hidden">Your question</label>
            <input id="chat-input" ref={inputRef} type="text" value={input} maxLength={500} autoComplete="off"
                   placeholder="Ask about the data or the results" onChange={(e) => setInput(e.target.value)} />
            <button type="submit" className="primary" disabled={busy || !input.trim()}>Send</button>
          </form>
          <p className="chat-note">Answers come only from the loaded data and the analysis in this tool.</p>
        </div>
      )}
      <button type="button" ref={launchRef} className="chat-launch" aria-expanded={open}
              onClick={() => (open ? close() : setOpen(true))}>
        {open ? "Close chat" : "Ask a question"}
      </button>
    </>
  );
}
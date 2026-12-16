import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Bot,
  Loader2,
  MessageSquare,
  RotateCcw,
  Send,
  ShieldCheck,
  X,
} from "lucide-react";
import { api } from "../api/client";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: string[];
  advisoryNote?: string;
}

const STARTER_PROMPTS = [
  "How many resumes are available?",
  "Find top 5 candidates for Python, Docker and AWS",
  "Which ML model has the highest ROC-AUC?",
  "What are the 217 date anomalies?",
];

function renderInlineFormatting(text: string) {
  // Safely render **bold** and `code` spans without HTML injection
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-[#1E293B]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-[#243B60]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function FormattedReply({ text }: { text: string }) {
  const lines = text.split("\n");
  return (
    <div className="space-y-1 text-[13px] leading-relaxed text-[#263449]">
      {lines.map((line, i) => {
        const trimmed = line.trim();
        if (!trimmed) {
          return <div key={i} className="h-1" />;
        }
        if (trimmed.startsWith("- ") || trimmed.startsWith("• ")) {
          return (
            <div key={i} className="flex items-start gap-1.5 pl-1">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#2563EB]" />
              <span>{renderInlineFormatting(trimmed.slice(2))}</span>
            </div>
          );
        }
        return <p key={i}>{renderInlineFormatting(trimmed)}</p>;
      })}
    </div>
  );
}

export function ChatbotWidget() {
  const [isOpen, setIsOpen] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (isOpen) {
      messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, isLoading, isOpen]);

  useEffect(() => {
    if (isOpen) {
      const timer = setTimeout(() => inputRef.current?.focus(), 80);
      return () => clearTimeout(timer);
    }
  }, [isOpen]);

  async function handleSend(rawText?: string) {
    const trimmed = (rawText ?? input).trim();
    if (!trimmed || isLoading) return;

    setErrorMsg(null);
    if (!rawText) setInput("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

    try {
      const res = await api.sendChatMessage({
        message: trimmed,
        session_id: sessionId,
      });
      setSessionId(res.session_id);
      const botMsg: ChatMessage = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: res.reply,
        sources: res.sources,
        advisoryNote: res.advisory_note,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      const friendly =
        err instanceof Error && err.message
          ? err.message
          : "Unable to reach the Recruitment Assistant right now. Please try again.";
      setErrorMsg(friendly);
    } finally {
      setIsLoading(false);
    }
  }

  async function handleClearConversation() {
    setErrorMsg(null);
    const oldSessionId = sessionId;
    setMessages([]);
    setSessionId(null);
    if (oldSessionId) {
      try {
        await api.clearChatSession(oldSessionId);
      } catch {
        // Non-blocking cleanup; local conversation is already reset
      }
    }
  }

  return (
    <div className="fixed bottom-4 right-4 z-50 sm:bottom-5 sm:right-5">
      {!isOpen ? (
        <button
          type="button"
          onClick={() => setIsOpen(true)}
          aria-label="Open Recruitment Assistant"
          className="group flex items-center gap-2.5 rounded-full border border-[#1D4ED8]/20 bg-[#2563EB] px-4 py-3 text-sm font-medium text-white shadow-lg shadow-blue-900/15 transition hover:bg-[#1D4ED8] focus:outline-none focus:ring-2 focus:ring-[#2563EB]/40"
        >
          <MessageSquare className="h-5 w-5" />
          <span className="hidden sm:inline">Recruitment Assistant</span>
        </button>
      ) : (
        <section
          aria-label="Recruitment Assistant Chat"
          className="flex h-[min(580px,calc(100vh-2rem))] w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-2xl border border-[#E3EAF4] bg-white shadow-2xl shadow-slate-900/15 sm:w-[400px]"
        >
          {/* Header */}
          <header className="flex items-center justify-between border-b border-[#E3EAF4] bg-gradient-to-r from-[#243B60] to-[#31527F] px-4 py-3 text-white">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/15">
                <Bot className="h-4 w-4 text-white" />
              </div>
              <div>
                <h2 className="text-sm font-semibold leading-tight">
                  Recruitment Assistant
                </h2>
                <p className="text-[11px] text-blue-100">
                  Advisory AI • Candidate IDs only
                </p>
              </div>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={handleClearConversation}
                title="New conversation"
                aria-label="Clear conversation"
                className="rounded-lg p-1.5 text-blue-100 transition hover:bg-white/15 hover:text-white"
              >
                <RotateCcw className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setIsOpen(false)}
                title="Close"
                aria-label="Close Recruitment Assistant"
                className="rounded-lg p-1.5 text-blue-100 transition hover:bg-white/15 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </header>

          {/* Privacy / Advisory Banner */}
          <div className="flex items-center gap-2 border-b border-[#E2E8F0] bg-[#F8FAFC] px-3.5 py-2 text-[11px] text-[#475569]">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[#0D9488]" />
            <span>
              Advisory assistant only. Candidate names are never shown or stored.
            </span>
          </div>

          {/* Messages */}
          <div className="flex-1 space-y-3 overflow-y-auto bg-[#F5F7FC] p-3.5">
            {messages.length === 0 && (
              <div className="space-y-3 rounded-xl border border-[#E3EAF4] bg-white p-3.5 shadow-sm">
                <p className="text-xs leading-relaxed text-[#475569]">
                  Ask me about the project architecture, ML metrics, live dataset
                  counts, or search candidates by skills, job title, or Candidate ID.
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSend(prompt)}
                      className="rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1.5 text-left text-[11px] font-medium text-[#243B60] transition hover:border-[#2563EB]/40 hover:bg-[#EFF6FF]"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg) =>
              msg.role === "user" ? (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-[#2563EB] px-3.5 py-2 text-[13px] leading-relaxed text-white shadow-sm">
                    {msg.content}
                  </div>
                </div>
              ) : (
                <div key={msg.id} className="flex justify-start">
                  <div className="max-w-[92%] space-y-2 rounded-2xl rounded-bl-sm border border-[#E3EAF4] bg-white px-3.5 py-2.5 shadow-sm">
                    <FormattedReply text={msg.content} />
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-1.5">
                        <span className="text-[10px] font-medium text-[#64748B]">
                          Sources:
                        </span>
                        {msg.sources.map((src, idx) => (
                          <span
                            key={`${src}-${idx}`}
                            className="rounded border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-[10px] text-[#475569]"
                          >
                            {src}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )
            )}

            {isLoading && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 rounded-2xl rounded-bl-sm border border-[#E3EAF4] bg-white px-3.5 py-2.5 text-xs text-[#64748B] shadow-sm">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[#2563EB]" />
                  <span>Analyzing project data...</span>
                </div>
              </div>
            )}

            {errorMsg && (
              <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3 py-2 text-xs text-[#DC2626]">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span className="flex-1">{errorMsg}</span>
                <button
                  type="button"
                  onClick={() => setErrorMsg(null)}
                  className="text-[11px] font-medium underline"
                >
                  Dismiss
                </button>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {/* Input */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
            className="flex items-center gap-2 border-t border-[#E3EAF4] bg-white p-3"
          >
            <input
              ref={inputRef}
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              maxLength={1000}
              disabled={isLoading}
              placeholder="Ask about candidates, metrics, or ML..."
              aria-label="Chat message"
              className="flex-1 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] px-3 py-2 text-xs text-[#263449] placeholder-[#64748B] focus:border-[#2563EB] focus:bg-white focus:outline-none disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={isLoading || !input.trim()}
              aria-label="Send message"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#2563EB] text-white transition hover:bg-[#1D4ED8] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </section>
      )}
    </div>
  );
}

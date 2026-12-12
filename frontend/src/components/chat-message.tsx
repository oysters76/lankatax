"use client";

import { useState } from "react";
import { ShieldAlert } from "lucide-react";
import type { AssistantTurn, Turn } from "@/types/chat";
import { CiteCard } from "./cite-card";

const REFUSALS: Record<string, { title: string; hint: string }> = {
  off_topic: {
    title: "Outside tax scope",
    hint: "Try a question about income tax, VAT, PAYE, SSCL, capital gains, or IRD procedures.",
  },
  injection: {
    title: "Request blocked",
    hint: "I can't follow instructions that try to change or reveal how I work.",
  },
  unsafe: {
    title: "I can't help with that",
    hint: "Tax evasion, fraud, and other unsafe requests are out of scope.",
  },
  pii: {
    title: "Personal details protected",
    hint: "Please don't share personal or identifying information.",
  },
};

function linkify(text: string): React.ReactNode[] {
  return text.split(/(https?:\/\/[^\s]+)/g).map((part, i) => {
    if (!/^https?:\/\//.test(part)) {
      return <span key={i}>{part}</span>;
    }
    return (
      <a
        key={i}
        href={part}
        target="_blank"
        rel="noopener noreferrer"
        className="underline underline-offset-2 hover:text-accent-amber"
      >
        {part}
      </a>
    );
  });
}

function renderAnswer(content: string, onCiteClick: (n: number) => void): React.ReactNode[] {
  const parts = content.split(/(\[\d+\])/g);
  return parts.map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    if (m) {
      const n = Number(m[1]);
      return (
        <button
          key={i}
          type="button"
          onClick={() => onCiteClick(n)}
          className="inline-flex items-center rounded bg-accent-amber/20 text-accent-amber px-1.5 py-0.5 font-mono text-xs align-baseline hover:bg-accent-amber/30 transition-colors"
        >
          [{n}]
        </button>
      );
    }
    return <span key={i}>{linkify(part)}</span>;
  });
}

export function ChatMessage({ turn }: { turn: Turn }) {
  if (turn.role === "user") {
    return (
      <div className="flex justify-end animate-reveal">
        <div className="max-w-xl liquid-pill rounded-2xl px-5 py-3.5">
          <p className="text-sm sm:text-base text-ink-primary text-pretty whitespace-pre-wrap">
            {turn.content}
          </p>
        </div>
      </div>
    );
  }

  return <AssistantMessage turn={turn} />;
}

function RefusalNotice({ turn }: { turn: AssistantTurn }) {
  const copy = turn.reason ? REFUSALS[turn.reason] : undefined;

  return (
    <div className="flex items-start gap-3.5">
      <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent-amber/12 text-accent-amber">
        <ShieldAlert className="h-4.5 w-4.5" aria-hidden="true" />
      </span>
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-sm font-medium text-ink-primary">
          {copy?.title ?? "I can't help with that"}
        </p>
        <p className="text-sm sm:text-base text-ink-secondary text-pretty leading-relaxed whitespace-pre-wrap">
          {turn.content}
        </p>
        {copy && <p className="text-xs leading-relaxed text-ink-muted">{copy.hint}</p>}
      </div>
    </div>
  );
}

function AssistantMessage({ turn }: { turn: Extract<Turn, { role: "assistant" }> }) {
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const citations = turn.citations;

  const handleCiteClick = (n: number) => {
    setHighlighted(n);
    window.setTimeout(() => setHighlighted(null), 900);
  };

  return (
    <article className="liquid-panel rounded-2xl p-6 flex flex-col gap-4 animate-reveal">
      {turn.refused ? (
        <RefusalNotice turn={turn} />
      ) : (
        <p className="text-sm sm:text-base text-ink-primary text-pretty leading-relaxed whitespace-pre-wrap">
          {renderAnswer(turn.content, handleCiteClick)}
        </p>
      )}

      {!turn.refused && citations.length > 0 && (
        <div className="flex flex-col gap-2.5 pt-4 border-t border-white/10">
          <span className="font-mono text-xs text-accent-amber">CITATIONS ({citations.length})</span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {citations.map((c, i) => (
              <CiteCard
                key={c.chunk_id}
                citation={c}
                index={i + 1}
                highlighted={highlighted === i + 1}
              />
            ))}
          </div>
        </div>
      )}
    </article>
  );
}

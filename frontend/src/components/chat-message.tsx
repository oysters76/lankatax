"use client";

import { useState } from "react";
import { ShieldAlert } from "lucide-react";
import type { AssistantTurn, Turn } from "@/types/chat";
import { AnswerMarkdown } from "./answer-markdown";
import { CiteCard } from "./cite-card";
import { FindAnswerGuide } from "./find-answer-guide";
import { NOT_FOUND_REASONS } from "@/lib/find-help";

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
    title: "Request declined",
    hint: "Tax evasion and fraud are out of scope. I can explain legal reliefs and exemptions instead.",
  },
  pii: {
    title: "Personal details protected",
    hint: "Please don't share personal or identifying information.",
  },
  insufficient_context: {
    title: "Not in the IRD documents I search",
    hint: "Try naming the tax and year, e.g. \"VAT registration threshold\" or \"income tax rates for 2025/26\".",
  },
  ungrounded: {
    title: "I couldn't verify an answer from the sources",
    hint: "I only answer when every statement is backed by an IRD source. Try a more specific question.",
  },
  empty: {
    title: "Ask a question",
    hint: "Type a question about Sri Lankan tax to get started.",
  },
  too_long: {
    title: "Question too long",
    hint: "Shorten the question and ask again.",
  },
};


/** `question` is the user message this turn answers (guides a "not found"). */
export function ChatMessage({ turn, question = "" }: { turn: Turn; question?: string }) {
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

  return <AssistantMessage turn={turn} question={question} />;
}

function RefusalNotice({ turn, question }: { turn: AssistantTurn; question: string }) {
  const copy = turn.reason ? REFUSALS[turn.reason] : undefined;
  const notFound = turn.reason !== null && NOT_FOUND_REASONS.has(turn.reason);

  return (
    <div className="flex items-start gap-3.5">
      <span className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent-amber/12 text-accent-amber">
        <ShieldAlert className="h-4.5 w-4.5" aria-hidden="true" />
      </span>
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-sm font-medium text-ink-primary">
          {copy?.title ?? "I couldn't answer that"}
        </p>
        <p className="text-sm sm:text-base text-ink-secondary text-pretty leading-relaxed whitespace-pre-wrap">
          {turn.content}
        </p>
        {notFound ? (
          <FindAnswerGuide question={question} />
        ) : (
          copy && <p className="text-xs leading-relaxed text-ink-muted">{copy.hint}</p>
        )}
      </div>
    </div>
  );
}

function AssistantMessage({
  turn,
  question,
}: {
  turn: Extract<Turn, { role: "assistant" }>;
  question: string;
}) {
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const citations = turn.citations;

  const handleCiteClick = (n: number) => {
    setHighlighted(n);
    window.setTimeout(() => setHighlighted(null), 900);
  };

  return (
    <article className="liquid-panel rounded-2xl p-6 flex flex-col gap-4 animate-reveal">
      {turn.refused ? (
        <RefusalNotice turn={turn} question={question} />
      ) : (
        <AnswerMarkdown content={turn.content} onCiteClick={handleCiteClick} />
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

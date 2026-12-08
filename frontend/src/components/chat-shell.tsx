"use client";

import { Menu } from "lucide-react";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import type { Conversation, Turn } from "@/types/chat";
import { ChatMessage } from "./chat-message";
import { CommandPill } from "./command-pill";
import { ConversationList } from "./conversation-sidebar";
import { EmberStatus } from "./ember-status";
import { GithubPill } from "./github-pill";

const FOLLOWUPS = [
  "What bank documents should I keep?",
  "What is the late filing penalty?",
  "How do I register for a TIN on RAMIS?",
] as const;

export function ChatShell({
  conversations,
  activeId,
  turns,
  pending,
  error,
  title,
  onAsk,
  onSelectConversation,
  onNewConversation,
}: {
  conversations: Conversation[];
  activeId: string | null;
  turns: Turn[];
  pending: boolean;
  error: string | null;
  title: string;
  onAsk: (question: string) => void;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
}) {
  const list = (
    <ConversationList
      conversations={conversations}
      activeId={activeId}
      onSelect={onSelectConversation}
      onNew={onNewConversation}
    />
  );

  return (
    <div className="flex h-full w-full">
      {/* Desktop sidebar */}
      <aside className="hidden md:flex w-72 shrink-0 border-r border-white/10 liquid-panel flex-col justify-between p-4 gap-5">
        {list}
        <div className="pt-3 border-t border-white/10 px-2">
          <span className="font-mono text-xs text-ink-muted">Read-only IRD retrieval</span>
        </div>
      </aside>

      {/* Main column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top bar */}
        <div className="max-w-3xl mx-auto w-full px-6 pt-6 pb-4 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2 min-w-0">
            <div className="md:hidden shrink-0">
              <Sheet>
                <SheetTrigger asChild>
                  <button
                    type="button"
                    className="liquid-pill inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium text-ink-primary"
                  >
                    <Menu className="h-4 w-4" aria-hidden="true" />
                    <span>Conversations</span>
                  </button>
                </SheetTrigger>
                <SheetContent side="left" className="p-4 flex flex-col justify-between gap-5">
                  <SheetHeader className="sr-only">
                    <SheetTitle>Conversations</SheetTitle>
                  </SheetHeader>
                  {list}
                  <div className="pt-3 border-t border-white/10 px-2">
                    <span className="font-mono text-xs text-ink-muted">Read-only IRD retrieval</span>
                  </div>
                </SheetContent>
              </Sheet>
            </div>
            <span className="font-mono text-xs text-ink-secondary truncate">{title}</span>
          </div>
          <GithubPill className="shrink-0" />
        </div>

        {/* Thread */}
        <main className="flex-1 w-full max-w-3xl mx-auto px-6 py-6 flex flex-col gap-6 overflow-y-auto">
          <div className="flex flex-col gap-6">
            {turns.map((t) => (
              <ChatMessage key={t.id} turn={t} />
            ))}
            {pending && <EmberStatus />}
            {error && !pending && (
              <div className="liquid-panel rounded-2xl p-4 border-accent-crimson/40 animate-reveal">
                <span className="font-mono text-xs text-accent-crimson">{error}</span>
              </div>
            )}
          </div>

          {turns.length > 0 && !pending && (
            <div
              className="flex flex-wrap items-center gap-2.5"
              role="group"
              aria-label="Follow-up questions"
            >
              {FOLLOWUPS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => onAsk(q)}
                  className="liquid-pill rounded-full px-4 py-1.5 text-xs font-medium text-ink-primary transition-all"
                >
                  {q}
                </button>
              ))}
            </div>
          )}
        </main>

        {/* Composer */}
        <div className="border-t border-white/10">
          <div className="max-w-3xl mx-auto w-full px-6 pt-4 pb-6 flex flex-col gap-3">
            <CommandPill
              onSubmit={onAsk}
              pending={pending}
              placeholder="Ask a follow-up about IRD rules, RAMIS, or tax slabs..."
            />
            <p className="text-xs text-ink-muted text-right">
              Not tax advice · Verify at{" "}
              <a
                href="https://www.ird.gov.lk"
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-ink-muted/40 underline-offset-2 transition-colors hover:text-accent-ice"
              >
                ird.gov.lk
              </a>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

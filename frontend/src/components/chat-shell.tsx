"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Menu, PanelLeftOpen } from "lucide-react";
import { NOT_FOUND_REASONS, suggestionsFor } from "@/lib/find-help";
import { FALLBACK_FOLLOW_UPS } from "@/lib/suggested-questions";
import { cn } from "@/lib/utils";
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import type { ProgressStage } from "@/types/ask";
import type { Conversation, Turn } from "@/types/chat";
import { ChatMessage } from "./chat-message";
import { CommandPill } from "./command-pill";
import { ConversationList } from "./conversation-sidebar";
import { EmberStatus } from "./ember-status";
import { GithubPill } from "./github-pill";
import { StarterChips } from "./starter-chips";

const SIDEBAR_KEY = "lankatax:sidebar-collapsed";
const sidebarListeners = new Set<() => void>();

function getSidebarSnapshot(): boolean {
  try {
    return window.localStorage.getItem(SIDEBAR_KEY) === "1";
  } catch {
    return false;
  }
}

function subscribeSidebar(callback: () => void): () => void {
  sidebarListeners.add(callback);
  return () => {
    sidebarListeners.delete(callback);
  };
}

function writeSidebarCollapsed(collapsed: boolean): void {
  try {
    window.localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
  } catch {
    // storage unavailable — non-fatal
  }
  sidebarListeners.forEach((callback) => callback());
}

/** The user message that the turn at `index` answers, or "" if there is none. */
function questionBefore(turns: Turn[], index: number): string {
  const previous = turns[index - 1];
  return previous?.role === "user" ? previous.content : "";
}

export function ChatShell({
  conversations,
  activeId,
  turns,
  pending,
  stages,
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
  stages: ProgressStage[];
  error: string | null;
  title: string;
  onAsk: (question: string) => void;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
}) {
  const listProps = {
    conversations,
    activeId,
    onSelect: onSelectConversation,
    onNew: onNewConversation,
  };

  // The mobile drawer closes once a conversation is picked or a new one started,
  // so the chosen conversation is what the user sees.
  const [drawerOpen, setDrawerOpen] = useState(false);
  const drawerListProps = {
    ...listProps,
    onSelect: (id: string) => {
      setDrawerOpen(false);
      onSelectConversation(id);
    },
    onNew: () => {
      setDrawerOpen(false);
      onNewConversation();
    },
  };

  // Keep the newest message in view when a question is sent and when it is answered.
  const threadEndRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (turns.length === 0 && !pending) return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    threadEndRef.current?.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "end" });
  }, [turns.length, pending, stages.length, error]);

  let followUps: readonly string[] = FALLBACK_FOLLOW_UPS;
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const turn = turns[i];
    if (turn.role !== "assistant") continue;
    if (turn.refused && turn.reason !== null && NOT_FOUND_REASONS.has(turn.reason)) {
      followUps = suggestionsFor(questionBefore(turns, i));
    } else {
      followUps = turn.followUpQuestions?.length ? turn.followUpQuestions : FALLBACK_FOLLOW_UPS;
    }
    break;
  }

  const sidebarCollapsed = useSyncExternalStore(
    subscribeSidebar,
    getSidebarSnapshot,
    () => false,
  );

  const toggleSidebar = () => {
    writeSidebarCollapsed(!sidebarCollapsed);
  };

  return (
    <div className="flex h-full w-full">
      {/* Desktop sidebar */}
      <aside
        id="desktop-sidebar"
        aria-label="Conversations"
        className={cn(
          "hidden md:flex shrink-0 flex-col overflow-hidden liquid-panel border-white/10 border-r transition-[width] duration-200 ease-out",
          sidebarCollapsed ? "w-14" : "w-72",
        )}
      >
        {sidebarCollapsed ? (
          <div className="flex justify-center pt-4">
            <button
              type="button"
              onClick={toggleSidebar}
              aria-label="Show conversations"
              aria-expanded={false}
              aria-controls="desktop-sidebar"
              title="Show conversations"
              className="liquid-pill inline-flex items-center justify-center rounded-full p-1.5 text-ink-secondary hover:text-ink-primary transition-colors"
            >
              <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        ) : (
          <div className="flex w-72 shrink-0 flex-col p-4">
            <ConversationList {...listProps} onToggleSidebar={toggleSidebar} />
          </div>
        )}
      </aside>

      {/* Main column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top bar */}
        <div className="max-w-3xl mx-auto w-full px-6 pt-6 pb-4 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2 min-w-0">
            <div className="md:hidden shrink-0">
              <Sheet open={drawerOpen} onOpenChange={setDrawerOpen}>
                <SheetTrigger asChild>
                  <button
                    type="button"
                    className="liquid-pill inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium text-ink-primary"
                  >
                    <Menu className="h-4 w-4" aria-hidden="true" />
                    <span>Conversations</span>
                  </button>
                </SheetTrigger>
                <SheetContent side="left" className="p-4 flex flex-col gap-5">
                  <SheetHeader className="sr-only">
                    <SheetTitle>Conversations</SheetTitle>
                  </SheetHeader>
                  <ConversationList {...drawerListProps} />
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
            {turns.map((t, i) => (
              <ChatMessage key={t.id} turn={t} question={questionBefore(turns, i)} />
            ))}
            {pending && <EmberStatus stages={stages} />}
            {error && !pending && (
              <div className="liquid-panel rounded-2xl p-4 border-accent-crimson/40 animate-reveal">
                <span className="font-mono text-xs text-accent-crimson">{error}</span>
              </div>
            )}
          </div>

          {turns.length === 0 && !pending && (
            <div className="flex-1 flex flex-col items-center justify-center text-center gap-5 py-10">
              <div className="flex flex-col items-center gap-2 max-w-md">
                <h2 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-ink-primary text-balance">
                  Ask about Sri Lankan tax
                </h2>
                <p className="text-sm text-ink-secondary text-balance">
                  Answers come from public IRD documents, with a source for every fact.
                </p>
              </div>
              <StarterChips onSelect={onAsk} />
            </div>
          )}

          {turns.length > 0 && !pending && (
            <div
              className="flex flex-wrap items-center gap-2.5"
              role="group"
              aria-label="Follow-up questions"
            >
              {followUps.map((q) => (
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
          <div ref={threadEndRef} aria-hidden="true" />
        </main>

        {/* Composer */}
        <div className="border-t border-white/10">
          <div className="max-w-3xl mx-auto w-full px-6 pt-4 pb-6 flex flex-col gap-3">
            <CommandPill
              onSubmit={onAsk}
              pending={pending}
              placeholder={
                turns.length === 0
                  ? "Ask about income tax rates, VAT, TIN registration, or tax relief..."
                  : "Ask a follow-up about IRD rules, RAMIS, or tax slabs..."
              }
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

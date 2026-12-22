"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { askQuestionStream } from "@/lib/api";
import { applyStage } from "@/lib/progress";
import { useConversationStore } from "@/hooks/use-conversation-store";
import type { ProgressStage } from "@/types/ask";
import type { AssistantTurn, Turn, UserTurn } from "@/types/chat";
import { ChatShell } from "./chat-shell";
import { GithubPill } from "./github-pill";
import { LandingHero } from "./landing-hero";

function titleFrom(question: string): string {
  const t = question.trim().replace(/\s+/g, " ");
  return t.length > 48 ? `${t.slice(0, 48)}…` : t;
}

export function App({ initialView }: { initialView: "home" | "chat" }) {
  const router = useRouter();
  const store = useConversationStore();

  const [isChat, setIsChat] = useState(initialView === "chat");
  const [activeId, setActiveId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [pending, setPending] = useState(false);
  const [stages, setStages] = useState<ProgressStage[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [restoredSession, setRestoredSession] = useState(false);
  const restoreChecked = useRef(false);
  const { conversations, loadTurns } = store;

  useEffect(() => {
    if (restoreChecked.current || conversations.length === 0) return;
    restoreChecked.current = true;

    let latest = conversations[0];
    let history = loadTurns(latest.id);
    if (history.length === 0) {
      for (const conversation of conversations.slice(1)) {
        const saved = loadTurns(conversation.id);
        if (saved.length > 0) {
          latest = conversation;
          history = saved;
          break;
        }
      }
    }

    setActiveId(latest.id);
    setTurns(history);
    setRestoredSession(true);
    setIsChat(true);
  }, [conversations, loadTurns]);

  const showMorph = initialView === "home" && !restoredSession;

  const ask = useCallback(
    async (question: string) => {
      const q = question.trim();
      if (!q || pending) return;

      const userTurn: UserTurn = { role: "user", id: crypto.randomUUID(), content: q };
      const nextTurns: Turn[] = [...turns, userTurn];
      setTurns(nextTurns);
      setIsChat(true);
      setPending(true);
      setStages([]);
      setError(null);

      try {
        const res = await askQuestionStream({ question: q, conversation_id: activeId }, (stage) =>
          setStages((rows) => applyStage(rows, stage)),
        );
        const assistantTurn: AssistantTurn = {
          role: "assistant",
          id: crypto.randomUUID(),
          content: res.answer,
          citations: res.citations,
          refused: res.refused,
          reason: res.reason,
          followUpQuestions: res.follow_up_questions,
        };
        const final: Turn[] = [...nextTurns, assistantTurn];
        setTurns(final);
        setActiveId(res.conversation_id);
        store.saveTurns(res.conversation_id, final);
        store.upsert({
          id: res.conversation_id,
          title: res.conversation_title || titleFrom(q),
          updatedAt: Date.now(),
        });
      } catch (e) {
        setError(e instanceof Error ? e.message : "Something went wrong. Please try again.");
      } finally {
        setPending(false);
      }
    },
    [activeId, turns, pending, store],
  );

  const selectConversation = useCallback(
    (id: string) => {
      setActiveId(id);
      setTurns(store.loadTurns(id));
      setError(null);
      setIsChat(true);
    },
    [store],
  );

  const newConversation = useCallback(() => {
    setActiveId(null);
    setTurns([]);
    setError(null);
    if (showMorph) {
      setIsChat(false);
    } else {
      router.push("/");
    }
  }, [showMorph, router]);

  const currentTitle =
    store.conversations.find((c) => c.id === activeId)?.title ??
    turns.find((t) => t.role === "user")?.content ??
    "New conversation";

  return (
    <div className={showMorph ? `morph-up ${isChat ? "is-chat" : ""}` : undefined}>
      <div className={showMorph ? "liquid-backdrop relative min-h-dvh" : "liquid-backdrop h-dvh"}>
        {showMorph && (
          <div className="home-view min-h-dvh flex flex-col">
            <div className="home-github w-full max-w-5xl mx-auto px-6 pt-6 flex justify-end">
              <GithubPill />
            </div>

            <main className="flex-1 flex flex-col justify-center max-w-5xl mx-auto w-full px-6 py-12">
              <LandingHero onAsk={ask} pending={pending} />
            </main>

            <footer className="home-footer max-w-5xl mx-auto w-full px-6 py-7 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 border-t border-white/10">
              <span className="font-mono text-xs text-ink-muted">Risira Nissanka</span>
              <span className="text-xs text-ink-secondary">
                Informational Q&amp;A on public IRD rules only—not tax advice or filing. Verify at{" "}
                <a
                  href="https://www.ird.gov.lk"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="underline decoration-ink-secondary/40 underline-offset-2 transition-colors hover:text-accent-ice"
                >
                  ird.gov.lk
                </a>
              </span>
            </footer>
          </div>
        )}

        <div className={showMorph ? "chat-view absolute inset-0" : "chat-view h-full"}>
          <ChatShell
            conversations={store.conversations}
            activeId={activeId}
            turns={turns}
            pending={pending}
            stages={stages}
            error={error}
            title={currentTitle}
            onAsk={ask}
            onSelectConversation={selectConversation}
            onNewConversation={newConversation}
          />
        </div>
      </div>
    </div>
  );
}

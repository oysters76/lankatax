"use client";

import { PanelLeftClose, Plus } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Conversation } from "@/types/chat";

function relativeTime(ts: number): string {
  const diff = Date.now() - ts;
  const minutes = Math.floor(diff / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days === 1) return "Yesterday";
  if (days < 7) return `${days} days ago`;
  return "Last week";
}

export function ConversationList({
  conversations,
  activeId,
  onSelect,
  onNew,
  onToggleSidebar,
}: {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onToggleSidebar?: () => void;
}) {
  return (
    <div className="flex flex-col gap-5">
      <div className="flex items-center justify-between gap-2 px-1">
        <span className="font-display text-base font-bold text-ink-primary">LankaTax</span>
        {onToggleSidebar && (
          <button
            type="button"
            onClick={onToggleSidebar}
            aria-label="Hide conversations"
            aria-expanded
            aria-controls="desktop-sidebar"
            title="Hide conversations"
            className="liquid-pill -mr-1 inline-flex shrink-0 items-center justify-center rounded-full p-1.5 text-ink-secondary hover:text-ink-primary transition-colors"
          >
            <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>

      <button
        type="button"
        onClick={onNew}
        className="liquid-cta w-full inline-flex items-center justify-center gap-2 rounded-full px-4 py-2.5 text-sm font-semibold transition-all"
      >
        <Plus className="h-4 w-4" aria-hidden="true" />
        <span>New conversation</span>
      </button>

      <nav className="flex flex-col gap-1.5" aria-label="Conversations">
        <span className="px-2 pb-1 font-mono text-xs text-ink-muted uppercase tracking-wider">
          Conversations
        </span>

        {conversations.length === 0 && (
          <span className="px-2 py-1 text-xs text-ink-muted">No conversations yet</span>
        )}

        {conversations.map((c) => {
          const active = c.id === activeId;
          return (
            <button
              key={c.id}
              type="button"
              onClick={() => onSelect(c.id)}
              className={cn(
                "text-left rounded-xl px-3 py-2.5 flex flex-col gap-0.5 transition-colors",
                active
                  ? "liquid-cite-card border-accent-amber/40"
                  : "hover:bg-white/[0.05]",
              )}
            >
              <span
                className={cn(
                  "text-xs font-medium truncate",
                  active ? "text-ink-primary" : "text-ink-secondary",
                )}
              >
                {c.title}
              </span>
              <span
                className={cn("font-mono text-xs", active ? "text-accent-amber" : "text-ink-muted")}
              >
                {active ? `Active · ${relativeTime(c.updatedAt)}` : relativeTime(c.updatedAt)}
              </span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}

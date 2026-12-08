"use client";

import { useCallback, useSyncExternalStore } from "react";
import type { Conversation, Turn } from "@/types/chat";

const CONVERSATIONS_KEY = "lankatax:conversations";
const messagesKey = (id: string) => `lankatax:messages:${id}`;

function read<T>(key: string, fallback: T): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function write(key: string, value: unknown): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // storage full / unavailable — non-fatal
  }
}

const EMPTY_CONVERSATIONS: Conversation[] = [];

let conversationsCache: Conversation[] | null = null;
const listeners = new Set<() => void>();

function getConversationsSnapshot(): Conversation[] {
  if (conversationsCache === null) {
    conversationsCache = read(CONVERSATIONS_KEY, []);
  }
  return conversationsCache;
}

function subscribeConversations(callback: () => void): () => void {
  listeners.add(callback);
  return () => {
    listeners.delete(callback);
  };
}

function setConversationsSnapshot(list: Conversation[]): void {
  conversationsCache = list;
  write(CONVERSATIONS_KEY, list);
  listeners.forEach((cb) => cb());
}

export function useConversationStore() {
  const conversations = useSyncExternalStore(
    subscribeConversations,
    getConversationsSnapshot,
    () => EMPTY_CONVERSATIONS,
  );

  const loadTurns = useCallback((id: string): Turn[] => read<Turn[]>(messagesKey(id), []), []);

  const saveTurns = useCallback((id: string, turns: Turn[]) => write(messagesKey(id), turns), []);

  const upsert = useCallback((next: Conversation) => {
    const prev = getConversationsSnapshot();
    const existing = prev.find((c) => c.id === next.id);
    const merged: Conversation = existing ? { ...existing, updatedAt: next.updatedAt } : next;
    const list = [merged, ...prev.filter((c) => c.id !== next.id)].sort(
      (a, b) => b.updatedAt - a.updatedAt,
    );
    setConversationsSnapshot(list);
  }, []);

  return { conversations, loadTurns, saveTurns, upsert };
}

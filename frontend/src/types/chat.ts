import type { Citation } from "./ask";

export interface UserTurn {
  role: "user";
  id: string;
  content: string;
}

export interface AssistantTurn {
  role: "assistant";
  id: string;
  content: string;
  citations: Citation[];
  refused: boolean;
  reason: string | null;
  followUpQuestions?: string[];
}

export type Turn = UserTurn | AssistantTurn;

export interface Conversation {
  id: string;
  title: string;
  updatedAt: number;
}

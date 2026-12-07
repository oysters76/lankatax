import type { AskRequest, AskResponse } from "@/types/ask";

const BASE = "/api/v1";

export async function askQuestion(payload: AskRequest): Promise<AskResponse> {
  const res = await fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string; message?: string };
      detail = body.detail ?? body.message ?? detail;
    } catch {
      // non-JSON error body; keep the status-based message
    }
    throw new Error(detail);
  }

  return (await res.json()) as AskResponse;
}

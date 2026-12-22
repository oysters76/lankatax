import type { AskRequest, AskResponse, ProgressStage } from "@/types/ask";

const BASE = "/api/v1";

async function errorFrom(res: Response): Promise<Error> {
  let detail = `Request failed (${res.status})`;
  try {
    const body = (await res.json()) as { detail?: string; message?: string };
    detail = body.detail ?? body.message ?? detail;
  } catch {
    // non-JSON error body; keep the status-based message
  }
  return new Error(detail);
}

export async function askQuestion(payload: AskRequest): Promise<AskResponse> {
  const res = await fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!res.ok) throw await errorFrom(res);

  return (await res.json()) as AskResponse;
}

interface StreamError {
  status: number;
  code: string;
  detail: string;
}

/**
 * Ask with live progress: `onStage` receives each real pipeline step as the
 * server reports it; the promise resolves with the same body as `askQuestion`.
 * EventSource cannot POST, so the SSE frames are parsed from the fetch body.
 */
export async function askQuestionStream(
  payload: AskRequest,
  onStage: (stage: ProgressStage) => void,
): Promise<AskResponse> {
  const res = await fetch(`${BASE}/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
  });

  // An API without the stream route (e.g. deployed behind this frontend):
  // answer without live progress rather than fail.
  if (res.status === 404 || res.status === 405) return askQuestion(payload);
  // Quota, validation and busy errors arrive before the stream, as plain JSON.
  if (!res.ok) throw await errorFrom(res);
  if (!res.body) throw new Error("The answer stream was empty. Please try again.");

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffer = (buffer + value).replace(/\r\n/g, "\n");

    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");

      let event = "message";
      const data: string[] = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length === 0) continue;
      const body: unknown = JSON.parse(data.join("\n"));

      if (event === "stage") onStage(body as ProgressStage);
      else if (event === "answer") {
        void reader.cancel();
        return body as AskResponse;
      } else if (event === "error") {
        void reader.cancel();
        throw new Error((body as StreamError).detail || "Something went wrong. Please try again.");
      }
    }

    if (done) break;
  }

  throw new Error("The answer stream ended early. Please try again.");
}

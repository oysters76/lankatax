import type { ProgressStage } from "@/types/ask";

/**
 * Fold one streamed stage into the checklist.
 *
 * A "done" event completes the latest row for its stage. An "active" event
 * starts a new row, unless that stage's latest row is still active, so a
 * strict retry ("Rewriting so every claim is sourced") shows up as extra rows
 * after the check that triggered it instead of overwriting history.
 */
export function applyStage(rows: ProgressStage[], event: ProgressStage): ProgressStage[] {
  let index = -1;
  for (let i = rows.length - 1; i >= 0; i--) {
    if (rows[i].stage === event.stage) {
      index = i;
      break;
    }
  }

  const reuse = index !== -1 && (event.status === "done" || rows[index].status === "active");
  if (!reuse) return [...rows, event];

  const next = rows.slice();
  next[index] = event;
  return next;
}

"use client";

import { useMemo } from "react";
import { Check } from "lucide-react";
import { useScramble } from "@/hooks/use-scramble";
import type { ProgressStage } from "@/types/ask";

/**
 * Live checklist of the answer pipeline: every row is a step the server
 * actually reported, in the order it happened.
 */
export function EmberStatus({ stages }: { stages: ProgressStage[] }) {
  const current = stages.findLast((s) => s.status === "active");
  const done = stages.filter((s) => s !== current);
  const label = current?.label ?? (stages.length === 0 ? "Connecting…" : null);
  const phrases = useMemo(() => (label ? [label] : []), [label]);
  const html = useScramble(phrases);

  return (
    <div
      className="liquid-cite-card rounded-xl p-4 flex flex-col gap-3 animate-reveal"
      role="status"
      aria-live="polite"
    >
      {done.length > 0 && (
        <ol className="flex flex-col gap-1.5">
          {done.map((s, i) => (
            <li key={`${s.stage}-${i}`} className="flex items-center gap-2.5 animate-reveal">
              <Check className="h-3.5 w-3.5 shrink-0 text-accent-mint" aria-hidden />
              <span className="font-mono text-xs text-ink-secondary">{s.label}</span>
            </li>
          ))}
        </ol>
      )}
      {label && (
        <div className="flex items-center gap-2.5 min-h-6">
          <span className="h-2 w-2 rounded-full bg-accent-crimson orb-dot shrink-0" />
          {/* The scramble is visual only; screen readers get the plain label. */}
          <p className="font-mono text-xs text-ink-primary">
            <span aria-hidden dangerouslySetInnerHTML={{ __html: html }} />
            <span className="sr-only">{label}</span>
          </p>
        </div>
      )}
      <div className="flex flex-col gap-2">
        <div className="shimmer-bar h-2 w-full rounded-full" />
        <div className="shimmer-bar h-2 w-3/4 rounded-full" />
      </div>
    </div>
  );
}

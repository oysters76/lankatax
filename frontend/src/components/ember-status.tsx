"use client";

import { useScramble } from "@/hooks/use-scramble";

const PHRASES = [
  "Scanning IRD circulars...",
  "Checking Sec. 90 rules...",
  "Verifying citation pages...",
] as const;

export function EmberStatus() {
  const html = useScramble(PHRASES);

  return (
    <div className="liquid-cite-card rounded-xl p-4 flex flex-col gap-3 animate-reveal">
      <div className="flex items-center gap-2.5 min-h-6">
        <span className="h-2 w-2 rounded-full bg-accent-crimson orb-dot shrink-0" />
        <p
          className="font-mono text-xs text-ink-primary"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      </div>
      <div className="flex flex-col gap-2">
        <div className="shimmer-bar h-2 w-full rounded-full" />
        <div className="shimmer-bar h-2 w-3/4 rounded-full" />
      </div>
    </div>
  );
}

"use client";

import { CommandPill } from "./command-pill";
import { StarterChips } from "./starter-chips";

export function LandingHero({
  onAsk,
  pending,
}: {
  onAsk: (question: string) => void;
  pending: boolean;
}) {
  return (
    <section className="flex flex-col items-center text-center gap-7">
      <div className="home-hero-copy flex flex-col items-center gap-4 max-w-2xl">
        <h1 className="font-display text-3xl sm:text-5xl md:text-6xl font-bold tracking-tight text-ink-primary text-balance leading-tight">
          Sri Lanka IRD tax clarity, autonomously.
        </h1>
        <p className="text-sm sm:text-lg text-ink-secondary text-pretty max-w-xl">
          Look up Sri Lanka tax rules, IRD circulars, and RAMIS steps without digging through PDFs.
        </p>
      </div>

      <div className="w-full max-w-3xl flex flex-col gap-5">
        <div className="home-dock w-full">
          <CommandPill
            onSubmit={onAsk}
            pending={pending}
            placeholder="Ask about income tax rates, VAT, TIN registration, or tax relief..."
          />
        </div>
        <StarterChips className="home-starters" onSelect={onAsk} />
      </div>
    </section>
  );
}

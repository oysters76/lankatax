"use client";

import { cn } from "@/lib/utils";

export const STARTERS = [
  "What is the tax-free relief for 2025/26?",
  "How are USD freelance earnings taxed?",
  "How do I register for a TIN on RAMIS?",
  "When are quarterly tax installments due?",
  "What is the penalty for late IRD filing?",
  "Are bank fixed deposit interests taxed?",
] as const;

export function StarterChips({
  onSelect,
  className,
}: {
  onSelect: (question: string) => void;
  className?: string;
}) {
  return (
    <div
      className={cn("flex flex-wrap items-center justify-center gap-2.5", className)}
      role="group"
      aria-label="Starter Sri Lanka IRD questions"
    >
      {STARTERS.map((q) => (
        <button
          key={q}
          type="button"
          onClick={() => onSelect(q)}
          className="liquid-pill rounded-full px-4 py-1.5 text-xs font-medium text-ink-secondary hover:text-ink-primary transition-all"
        >
          {q}
        </button>
      ))}
    </div>
  );
}

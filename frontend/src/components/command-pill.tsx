"use client";

import { useState } from "react";
import { Bolt, Terminal } from "lucide-react";
import { cn } from "@/lib/utils";

export function CommandPill({
  onSubmit,
  placeholder,
  pending = false,
  className,
}: {
  onSubmit: (question: string) => void;
  placeholder?: string;
  pending?: boolean;
  className?: string;
}) {
  const [value, setValue] = useState("");

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = value.trim();
    if (!q || pending) return;
    onSubmit(q);
    setValue("");
  };

  return (
    <form
      onSubmit={submit}
      className={cn(
        "liquid-panel rounded-full p-2 pl-5 flex items-center gap-3 focus-within:border-accent-ice/60 transition-colors",
        className,
      )}
    >
      <Terminal className="h-5 w-5 text-accent-ice shrink-0" aria-hidden="true" />
      <input
        type="text"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        aria-label="Ask LankaTax Agent"
        placeholder={placeholder ?? "Ask about IRD relief, TIN, or taxes..."}
        className="w-full bg-transparent border-0 px-1 py-2.5 text-sm sm:text-base text-ink-primary placeholder:text-ink-muted focus:ring-0 focus:outline-none"
      />
      <button
        type="submit"
        disabled={pending}
        className="liquid-cta inline-flex items-center justify-center gap-1.5 rounded-full px-6 py-2.5 text-sm font-semibold shrink-0 disabled:opacity-60"
      >
        <Bolt className="h-4 w-4" aria-hidden="true" />
        <span>Ask</span>
      </button>
    </form>
  );
}

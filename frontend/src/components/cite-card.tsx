"use client";

import { ExternalLink } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Citation } from "@/types/ask";

function hostname(href: string): string {
  try {
    return new URL(href).hostname.replace(/^www\./, "");
  } catch {
    return "ird.gov.lk";
  }
}

export function CiteCard({
  citation,
  index,
  highlighted = false,
  className,
}: {
  citation: Citation;
  index: number;
  highlighted?: boolean;
  className?: string;
}) {
  const href = citation.url ?? "https://www.ird.gov.lk";
  const host = hostname(href);

  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className={cn(
        "group liquid-cite-card rounded-xl p-3.5 flex flex-col gap-1.5 transition-colors",
        highlighted && "is-highlighted",
        className,
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="inline-flex items-center rounded bg-accent-amber/20 text-accent-amber px-1.5 py-0.5 font-mono text-xs shrink-0">
            [{index}]
          </span>
          <span className="font-mono text-xs text-ink-primary truncate">{citation.title}</span>
        </div>
        <ExternalLink
          className="h-4 w-4 text-ink-secondary group-hover:text-accent-amber shrink-0"
          aria-hidden="true"
        />
      </div>
      <p
        className="text-xs text-ink-secondary leading-relaxed line-clamp-3"
        title={citation.snippet}
      >
        &ldquo;{citation.snippet}{citation.truncated ? "…" : ""}&rdquo;
      </p>
      <span className="font-mono text-xs text-ink-muted">
        {host}
        {citation.page_start != null ? ` · p. ${citation.page_start}` : ""}
      </span>
    </a>
  );
}

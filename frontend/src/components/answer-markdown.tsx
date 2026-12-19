"use client";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";

const CITE_PREFIX = "#cite-";

// Answers cite sources as [1], [2]. Rewrite each marker as an internal link so
// markdown keeps it inline, then render that link as a citation button. A
// marker already followed by "(" is a real markdown link and is left alone.
function linkCitations(content: string): string {
  return content.replace(/\[(\d+)\](?!\()/g, (_, n: string) => `[\\[${n}\\]](${CITE_PREFIX}${n})`);
}

function components(onCiteClick: (n: number) => void): Components {
  return {
    a({ href, children }) {
      if (href?.startsWith(CITE_PREFIX)) {
        const n = Number(href.slice(CITE_PREFIX.length));
        return (
          <button
            type="button"
            onClick={() => onCiteClick(n)}
            className="inline-flex items-center rounded bg-accent-amber/20 text-accent-amber px-1.5 py-0.5 font-mono text-xs align-baseline hover:bg-accent-amber/30 transition-colors"
          >
            [{n}]
          </button>
        );
      }
      // react-markdown blanks unsafe URLs (e.g. javascript:); show their text only.
      if (!href) return <span>{children}</span>;
      return (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="underline underline-offset-2 hover:text-accent-amber"
        >
          {children}
        </a>
      );
    },
    p: ({ children }) => <p className="leading-relaxed">{children}</p>,
    strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
    ul: ({ children }) => <ul className="list-disc pl-5 flex flex-col gap-1.5">{children}</ul>,
    ol: ({ children }) => <ol className="list-decimal pl-5 flex flex-col gap-1.5">{children}</ol>,
    li: ({ children }) => <li className="leading-relaxed pl-1">{children}</li>,
    h1: ({ children }) => <h3 className="font-semibold text-ink-primary">{children}</h3>,
    h2: ({ children }) => <h3 className="font-semibold text-ink-primary">{children}</h3>,
    h3: ({ children }) => <h3 className="font-semibold text-ink-primary">{children}</h3>,
    h4: ({ children }) => <h4 className="font-semibold text-ink-primary">{children}</h4>,
    blockquote: ({ children }) => (
      <blockquote className="border-l-2 border-white/20 pl-3 text-ink-secondary">{children}</blockquote>
    ),
    code: ({ children }) => (
      <code className="font-mono text-[0.85em] rounded bg-white/10 px-1 py-0.5">{children}</code>
    ),
    table: ({ children }) => (
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-sm">{children}</table>
      </div>
    ),
    th: ({ children }) => (
      <th className="border border-white/15 px-2.5 py-1.5 text-left font-semibold">{children}</th>
    ),
    td: ({ children }) => <td className="border border-white/15 px-2.5 py-1.5 align-top">{children}</td>,
  };
}

// Renders an assistant answer as markdown. Raw HTML in the answer is never
// rendered (react-markdown escapes it), and unsafe link protocols are dropped.
export function AnswerMarkdown({
  content,
  onCiteClick,
}: {
  content: string;
  onCiteClick: (n: number) => void;
}) {
  return (
    <div className="flex flex-col gap-3 text-sm sm:text-base text-ink-primary text-pretty">
      <ReactMarkdown remarkPlugins={[remarkGfm, remarkBreaks]} components={components(onCiteClick)}>
        {linkCitations(content)}
      </ReactMarkdown>
    </div>
  );
}

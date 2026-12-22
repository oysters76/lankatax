import { ExternalLink, Mail, MessageSquareText, Phone, Search } from "lucide-react";
import { IRD_CONTACT, linksFor, specificityTips } from "@/lib/find-help";

/**
 * Next steps when the IRD documents don't answer the question: sharpen the
 * question, try a related one (the chips under this card), read the official
 * page, or ask the IRD. Everything is derived from the question on the client.
 */
export function FindAnswerGuide({ question }: { question: string }) {
  const tips = specificityTips(question);
  const links = linksFor(question);

  return (
    <ol className="mt-2 flex flex-col gap-4 border-t border-white/10 pt-4" aria-label="How to find this answer">
      <Step icon={<Search className="h-3.5 w-3.5" aria-hidden />} title="Make the question more specific">
        <ul className="flex flex-col gap-1">
          {tips.map((tip) => (
            <li key={tip} className="text-sm text-ink-secondary text-pretty">
              {tip}
            </li>
          ))}
        </ul>
      </Step>

      <Step icon={<MessageSquareText className="h-3.5 w-3.5" aria-hidden />} title="Try a related question">
        <p className="text-sm text-ink-secondary text-pretty">
          The suggestions below are answered from the IRD documents, with sources.
        </p>
      </Step>

      <Step icon={<ExternalLink className="h-3.5 w-3.5" aria-hidden />} title="Check the official IRD page">
        <div className="flex flex-wrap gap-2">
          {links.map((link) => (
            <a
              key={link.url}
              href={link.url}
              target="_blank"
              rel="noopener noreferrer"
              className="liquid-pill inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-medium text-ink-primary transition-all hover:text-accent-ice"
            >
              {link.label}
              <ExternalLink className="h-3 w-3 shrink-0 text-ink-muted" aria-hidden />
            </a>
          ))}
        </div>
      </Step>

      <Step icon={<Phone className="h-3.5 w-3.5" aria-hidden />} title="Ask the IRD directly">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-sm text-ink-secondary">
          <a
            href={`tel:${IRD_CONTACT.phone}`}
            className="inline-flex items-center gap-1.5 underline decoration-ink-muted/40 underline-offset-2 hover:text-accent-ice"
          >
            <Phone className="h-3.5 w-3.5 text-ink-muted" aria-hidden />
            {IRD_CONTACT.phone} · {IRD_CONTACT.phoneLabel}
          </a>
          <a
            href={`mailto:${IRD_CONTACT.email}`}
            className="inline-flex items-center gap-1.5 underline decoration-ink-muted/40 underline-offset-2 hover:text-accent-ice"
          >
            <Mail className="h-3.5 w-3.5 shrink-0 text-ink-muted" aria-hidden />
            {/* On narrow screens, wrap after the @ rather than mid-domain. */}
            <span>
              {IRD_CONTACT.email.split("@")[0]}@<wbr />
              {IRD_CONTACT.email.split("@")[1]}
            </span>
          </a>
        </div>
      </Step>
    </ol>
  );
}

function Step({
  icon,
  title,
  children,
}: {
  icon: React.ReactNode;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <li className="flex items-start gap-3">
      <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-accent-ice/10 text-accent-ice">
        {icon}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1.5">
        <p className="text-xs font-semibold uppercase tracking-wide text-ink-muted">{title}</p>
        {children}
      </div>
    </li>
  );
}

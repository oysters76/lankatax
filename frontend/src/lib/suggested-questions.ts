// Questions the UI suggests before the user has typed anything. Each one was
// asked on the live site on 2026-12-19 (follow-ups re-tested on 2026-12-22) and
// answered with citations from the IRD corpus. A suggestion that ends in "I
// couldn't find enough..." is a bad first impression, so re-test every entry in
// the browser when you edit these.

// Home-page and empty-conversation chips.
export const STARTERS = [
  "What are the income tax rates for 2025/26?",
  "What is the tax-free relief for 2025/26?",
  "What is the standard VAT rate in Sri Lanka?",
  "How do I register for a TIN on RAMIS?",
  "When are quarterly income tax instalments due?",
  "Are bank fixed deposit interests taxed?",
] as const;

// Shown under an answer when the API returns no follow-ups, which is always the
// case after a refusal: these must be answerable, or one refusal leads to
// another.
export const FALLBACK_FOLLOW_UPS = [
  "When is the income tax return due?",
  "What is the VAT registration threshold?",
  "What is the penalty for not filing a return of income on time?",
] as const;

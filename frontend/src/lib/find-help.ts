// Guidance shown when the assistant can't find (or can't verify) an answer in
// the IRD documents: what to add to the question, related questions it CAN
// answer, the official page to check, and how to reach the IRD.
//
// Every entry in `questions` must return a cited answer on the live site: a
// suggestion that is itself refused sends the user round in circles. Re-test
// them all against /api/v1/ask whenever you edit this file.
// Link URLs are the IRD pages the corpus is built from
// (src/lankatax_ai/backend/scraper/data/urls.json); keep the two in step.
// Contact details are quoted in IRD guides and notices in the corpus.

import { FALLBACK_FOLLOW_UPS } from "./suggested-questions";

export interface HelpLink {
  label: string;
  url: string;
}

export interface Topic {
  id: string;
  label: string;
  match: RegExp;
  /** Cross-cutting (dates, penalties): ranked after any specific tax. */
  generic?: boolean;
  links: HelpLink[];
  questions: string[];
}

const IRD = "https://www.ird.gov.lk/en";

export const TOPICS: Topic[] = [
  {
    id: "paye",
    label: "PAYE / APIT",
    match: /\b(paye|apit|salary|salaries|wages?|employ(?:er|ee|ment)|pay ?slip|terminal benefits?)\b/i,
    links: [
      { label: "APIT Tax Tables", url: `${IRD}/publications/sitepages/apit_tax_tables.aspx?menuid=1502` },
      {
        label: "Employer Responsibilities (PAYE)",
        url: `${IRD}/Type%20of%20Taxes/SitePages/Employer%20responsibilities%20(PAYE).aspx?menuid=1409`,
      },
    ],
    questions: [
      "What are an employer's responsibilities under APIT?",
      "What is the tax-free relief for 2025/26?",
    ],
  },
  {
    id: "vat",
    label: "VAT",
    match: /\b(s?vat|value added tax)\b/i,
    links: [
      {
        label: "Value Added Tax (VAT)",
        url: `${IRD}/Type%20of%20Taxes/SitePages/Value%20Added%20Tax%20(VAT).aspx?menuid=1204`,
      },
      { label: "VAT Refund Procedure", url: `${IRD}/publications/SitePages/VAT%20Refund%20Procedure.aspx?menuid=1410` },
    ],
    questions: [
      "What is the standard VAT rate in Sri Lanka?",
      "What is the VAT registration threshold?",
    ],
  },
  {
    id: "sscl",
    label: "SSCL",
    match: /\b(sscl|social security contribution)\b/i,
    links: [
      {
        label: "Social Security Contribution Levy (SSCL)",
        url: `${IRD}/type%20of%20taxes/sitepages/social%20security%20contribution%20levy%20(sscl).aspx?menuid=1207`,
      },
    ],
    questions: ["What is the SSCL rate?", "Who is liable to pay SSCL?"],
  },
  {
    id: "cgt",
    label: "Capital gains tax",
    match: /\b(cgt|capital gains?|(?:sale of|sell(?:ing)?) (?:a |my |the )?(?:land|house|property|shares)|investment assets?)\b/i,
    links: [
      {
        label: "Capital Gain Tax (CGT)",
        url: `${IRD}/Type%20of%20Taxes/SitePages/Capital%20Gain%20Tax%20(CGT).aspx?menuid=1208`,
      },
    ],
    questions: ["What is the capital gains tax rate?"],
  },
  {
    id: "wht",
    label: "Withholding tax",
    match: /\b(wht|ait|withholding|advance income tax|interest income|fixed deposits?|dividends?|rent(?:al)?)\b/i,
    links: [
      { label: "Tax Chart 2025/2026", url: `${IRD}/publications/SitePages/tax_chart_2526.aspx?menuid=1404` },
    ],
    questions: ["Are bank fixed deposit interests taxed?"],
  },
  {
    id: "stamp",
    label: "Stamp duty",
    match: /\b(stamp duty|stamp)\b/i,
    links: [
      { label: "Stamp Duty (SD)", url: `${IRD}/Type%20of%20Taxes/SitePages/StampDuty.aspx?menuid=1209` },
    ],
    questions: ["What is stamp duty charged on?"],
  },
  {
    id: "registration",
    label: "TIN and registration",
    match: /\b(tin|register|registration|ramis|e-?services?|taxpayer identification)\b/i,
    links: [
      { label: "Guide to Registration and Update", url: `${IRD}/Downloads/SiteAssets/TPR_Guidelines_2026_E.pdf` },
      { label: "e-Services Quick Guides", url: `${IRD}/eServices/sitepages/Registration.aspx?menuid=180101` },
    ],
    questions: ["How do I register for a TIN on RAMIS?"],
  },
  {
    id: "deadlines",
    label: "Payments, due dates and penalties",
    generic: true,
    match: /\b(due|deadline|late|penalt(?:y|ies)|pay(?:ment|ing)? (?:online|taxes)|instalments?|calendar|refunds?)\b/i,
    links: [
      { label: "Tax Calendar", url: `${IRD}/publications/SitePages/Tax%20Calendar.aspx?menuid=1405` },
      { label: "Upcoming Due Dates", url: `${IRD}/SitePages/UpcomingDueDatesList.aspx?menuid=1417` },
    ],
    questions: [
      "When are quarterly income tax instalments due?",
      "What is the penalty for late payment of tax?",
    ],
  },
  {
    id: "income",
    label: "Income tax",
    match: /\b(income tax|tax[- ]free|relief|slabs?|tax rates?|return of income|tax returns?|personal tax|corporate tax|company tax)\b/i,
    links: [
      { label: "Tax Chart 2025/2026", url: `${IRD}/publications/SitePages/tax_chart_2526.aspx?menuid=1404` },
      { label: "Income Tax (IT)", url: `${IRD}/Type%20of%20Taxes/SitePages/Income%20Tax.aspx?menuid=1201` },
    ],
    questions: [
      "What are the income tax rates for 2025/26?",
      "When is the income tax return due?",
    ],
  },
];

export const GENERAL_LINKS: HelpLink[] = [
  { label: "IRD FAQs", url: `${IRD}/SitePages/FAQs.aspx` },
  { label: "Guide to Taxpayers", url: `${IRD}/publications/SitePages/Guide%20to%20Taxpayers.aspx?menuid=1403` },
  { label: "Tax Calendar", url: `${IRD}/publications/SitePages/Tax%20Calendar.aspx?menuid=1405` },
];

export const IRD_CONTACT = {
  phone: "1944",
  phoneLabel: "Inland Revenue Call Centre",
  email: "callcentreservice@ird.gov.lk",
} as const;

const MAX_TOPICS = 2;
const MAX_LINKS = 3;
const MAX_SUGGESTIONS = 3;

const YEAR = /\b20\d\d(?:\s*\/\s*\d{2,4})?\b|\b(?:this|last|next|current) (?:year|tax year)\b/i;
const TAXPAYER =
  /\b(individuals?|employees?|employers?|compan(?:y|ies)|residents?|non-residents?|partnerships?|trusts?|charit(?:y|ies)|sme|sole proprietors?|self-employed|business(?:es)?|senior citizens?|pensioners?)\b/i;

/** Topics the question mentions: specific taxes first, then by position. */
export function matchTopics(question: string): Topic[] {
  return TOPICS.map((topic) => ({ topic, at: question.search(topic.match) }))
    .filter(({ at }) => at !== -1)
    .sort((a, b) => Number(!!a.topic.generic) - Number(!!b.topic.generic) || a.at - b.at)
    .slice(0, MAX_TOPICS)
    .map(({ topic }) => topic);
}

/** What the question leaves out that would help retrieval find the passage. */
export function specificityTips(question: string): string[] {
  const tips: string[] = [];
  if (matchTopics(question).length === 0) {
    tips.push("Name the tax: income tax, VAT, PAYE/APIT, SSCL, capital gains or stamp duty.");
  }
  if (!YEAR.test(question)) {
    tips.push("Add the year of assessment, e.g. 2025/26.");
  }
  if (!TAXPAYER.test(question)) {
    tips.push("Say who it's for: an individual, an employer or a company.");
  }
  if (tips.length === 0) {
    tips.push("Ask about one rule at a time, e.g. the rate, who must pay, or the due date.");
  }
  return tips;
}

function unique<T>(items: T[], key: (item: T) => string): T[] {
  const seen = new Set<string>();
  return items.filter((item) => {
    const k = key(item);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

/** Official IRD pages most likely to hold the answer. */
export function linksFor(question: string): HelpLink[] {
  const topical = matchTopics(question).flatMap((topic) => topic.links);
  const links = topical.length > 0 ? topical : GENERAL_LINKS;
  return unique(links, (link) => link.url).slice(0, MAX_LINKS);
}

/** Related questions the assistant is known to answer with citations. */
export function suggestionsFor(question: string): string[] {
  const asked = question.trim().toLowerCase();
  const topical = matchTopics(question).flatMap((topic) => topic.questions);
  const pool = topical.length > 0 ? topical : [...FALLBACK_FOLLOW_UPS];
  return unique(pool, (q) => q.toLowerCase())
    .filter((q) => q.toLowerCase() !== asked)
    .slice(0, MAX_SUGGESTIONS);
}

/** Refusal reasons that mean "the sources don't (verifiably) answer this". */
export const NOT_FOUND_REASONS: ReadonlySet<string> = new Set(["insufficient_context", "ungrounded"]);

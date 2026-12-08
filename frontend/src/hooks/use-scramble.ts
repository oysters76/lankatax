"use client";

import { useEffect, useState } from "react";

const GLYPHS = "ABCDEF0123456789§#/%";
const BRAND_COLORS = ["#FF5451", "#F7BE1D", "#FFB3AD", "#34D399", "#FFDF9A"];

function scrambleFrame(target: string, resolved: number): string {
  let out = "";
  for (let i = 0; i < target.length; i++) {
    const ch = target[i];
    if (ch === " ") {
      out += " ";
      continue;
    }
    if (i < resolved) {
      out += `<span style="color:#F2ECEC">${ch}</span>`;
      continue;
    }
    const glyph = GLYPHS[Math.floor(Math.random() * GLYPHS.length)];
    const color = BRAND_COLORS[Math.floor(Math.random() * BRAND_COLORS.length)];
    out += `<span style="color:${color}">${glyph}</span>`;
  }
  return out;
}

/**
 * Cycles through `phrases`, scrambling each into place ("ember leading edge"
 * effect). Returns an HTML string safe for `dangerouslySetInnerHTML`; the only
 * interpolated values are the caller-provided phrases and fixed glyphs.
 */
export function useScramble(phrases: readonly string[]): string {
  const [html, setHtml] = useState(() => phrases[0] ?? "");

  useEffect(() => {
    if (phrases.length === 0) return;

    let cancelled = false;
    const timers: number[] = [];
    let phraseIndex = 0;

    const run = () => {
      if (cancelled) return;
      const target = phrases[phraseIndex % phrases.length];
      phraseIndex += 1;

      let frame = 0;
      const total = 18;
      const id = window.setInterval(() => {
        frame += 1;
        const resolved = Math.floor((frame / total) * target.length);
        setHtml(scrambleFrame(target, resolved));
        if (frame >= total) {
          window.clearInterval(id);
          setHtml(target);
        }
      }, 32);
      timers.push(id);
    };

    run();
    const cycle = window.setInterval(run, 2400);
    timers.push(cycle);

    return () => {
      cancelled = true;
      timers.forEach((t) => window.clearInterval(t));
    };
  }, [phrases]);

  return html;
}

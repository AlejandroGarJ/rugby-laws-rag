import { ClauseLine, Segment, Source } from './models';

const TOKEN = /\[([^\[\]]{1,60})\]|\*\*([^*]+)\*\*/g;

/**
 * Splits the model's answer into text, **bold** and [citation] segments.
 * "[9.13, 9.14]" becomes two citations. `known` refs are the ones present in
 * the sources, so they can be linked to their card.
 */
export function segmentAnswer(answer: string, known: Set<string>): Segment[] {
  const out: Segment[] = [];
  let last = 0;
  for (const m of answer.matchAll(TOKEN)) {
    if (m.index! > last) out.push({ kind: 'text', text: answer.slice(last, m.index) });
    if (m[2] !== undefined) {
      out.push({ kind: 'bold', text: m[2] });
    } else {
      for (const raw of m[1].split(/[;,]\s*/)) {
        const ref = raw.trim().replace(/^(law|ley)\s+/i, '');
        if (ref) out.push({ kind: 'cite', ref, known: known.has(ref) });
      }
    }
    last = m.index! + m[0].length;
  }
  if (last < answer.length) out.push({ kind: 'text', text: answer.slice(last) });
  return out;
}

/** Splits a source chunk into its clauses ("9.12 ... 9.13 ...") by its refs. */
export function clauseLines(source: Source): ClauseLine[] {
  const lines = source.text.split('\n');
  if (lines.length === source.refs.length && lines.every((l, i) => l.startsWith(source.refs[i]))) {
    return lines.map((l, i) => ({
      ref: source.refs[i],
      text: l.slice(source.refs[i].length).trim(),
    }));
  }
  if (source.refs.length === 1)
    return [{ ref: source.refs[0], text: stripRef(source.text, source.refs[0]) }];
  return [{ ref: null, text: source.text }];
}

function stripRef(text: string, ref: string): string {
  return text.startsWith(ref) ? text.slice(ref.length).trim() : text;
}

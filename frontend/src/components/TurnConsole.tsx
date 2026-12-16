import { useEffect, useRef, useState } from 'react';
import { AI_MODES } from '../config';
import { READING_LABEL } from '../types';
import type { Reading, TurnReport } from '../types';

export interface ConsoleEntry {
  report: TurnReport;
  /** Which option was kept (always 0 for Greedy); null while the player is still choosing. */
  kept: number | null;
}

interface Props {
  entries: ConsoleEntry[];
  onClear: () => void;
}

const score = (n: number | null | undefined) => (n == null ? '—' : n.toFixed(3));
const secs = (n: number | undefined) => (n == null ? '—' : n.toFixed(2));
const px = (n: number | undefined) => (n == null ? '—' : `${Math.round(n)} px`);
const signed = (n: number) => `${n >= 0 ? '+' : ''}${n.toFixed(3)}`;
const modeLabel = (id: string) => AI_MODES.find((m) => m.id === id)?.label ?? id;
const subjectLabel = (s: string) => s.replace(/_/g, ' ');
/** "a cat", "an owl". */
const a = (s: string) => `${/^[aeiou]/i.test(s) ? 'an' : 'a'} ${subjectLabel(s)}`;

/** Across the session's duels: how often the player kept each kind of reading. */
function keptReadings(entries: ConsoleEntry[]): Record<Reading, number> {
  const tally: Record<Reading, number> = { obvious: 0, reinterpretation: 0 };
  for (const { report, kept } of entries) {
    const readings = report.recognition?.readings;
    if (kept != null && readings && new Set(readings).size > 1) tally[readings[kept]] += 1;
  }
  return tally;
}

const NOT_ANALYZED: Record<string, string> = {
  off: 'not analyzed (Subjects: Random) · picking random subjects',
  blank: 'nothing to analyze yet (blank canvas) · picking random subjects',
  unavailable: 'recognizer unavailable · picking random subjects',
};

function lines({ report: r, kept }: ConsoleEntry): { key: string; label: string; text: string }[] {
  const out = [];
  const t = r.timings;
  const options = r.options ?? [];
  const isDuel = options.length > 1;

  const inkUsed = options.map((o) => px(o.ink)).join(' / ');
  out.push({
    key: 'ink',
    label: 'ink',
    text: `you ${px(r.humanInk)} → AI ${inkUsed || '—'}${isDuel ? ' (option 1 / 2)' : ''}`
      + (r.inkBudget != null ? ` · limit ${px(r.inkBudget)}` : ''),
  });

  // What the AI analyzed the drawing as.
  const rec = r.recognition;
  const pct = (p: number) => `${Math.round(p * 100)}%`;
  if (rec && rec.guesses.length) {
    const [top, ...rest] = rec.guesses;
    out.push({
      key: 'sees',
      label: 'analyzed',
      text: `top guess: ${subjectLabel(top.subject)} (${pct(top.probability)})`
        + (rest.length ? ` · also ${rest.map((g) => `${subjectLabel(g.subject)} ${pct(g.probability)}`).join(', ')}` : ''),
    });
  } else if (r.subjectsFrom && r.subjectsFrom !== 'recognized') {
    out.push({ key: 'sees', label: 'analyzed', text: NOT_ANALYZED[r.subjectsFrom] });
  }

  // What it's attempting to draw. In a duel, anything that differs between the two
  // options stays hidden until the player chooses, so the choice is blind.
  const subjects = r.subjects ?? [];
  if (subjects.some(Boolean)) {
    const blind = isDuel && kept == null;
    const reading = rec?.reading ? ` [${READING_LABEL[rec.reading]}]` : '';
    const readings = rec?.readings;
    /** Option i's subject probability before and after the AI adds strokes. */
    const stats = (i: number) => {
      const v = rec?.variations?.[i];
      const tw = r.toward?.[i];
      return [
        tw ? `recognizer: ${subjectLabel(tw.subject)} ${pct(tw.before)} before → ${pct(tw.after)} after` : '',
        v?.strength != null ? `variation ${v.strength.toFixed(2)}` : '',
      ].filter(Boolean).join(', ');
    };
    const detail = (s: string, i: number) => subjectLabel(s)
      + (readings?.[i] ? ` [${READING_LABEL[readings[i]]}]` : '')
      + (stats(i) ? ` (${stats(i)})` : '');
    const option = (i: number) => `${readings?.[i] ? READING_LABEL[readings[i]] : `option ${i + 1}`}${i === kept ? ' (kept)' : ''}`;
    let text: string;
    if (!isDuel) {
      text = detail(subjects[0], 0) + reading;
    } else if (new Set(subjects).size === 1) {
      text = `${a(subjects[0])}${reading}, two variations`
        + (blind ? ' · details shown after you choose'
          : ': ' + subjects.map((_, i) => `${option(i)} ${stats(i) || '—'}`).join(' · '));
    } else if (blind) {
      text = readings && new Set(readings).size > 1
        ? 'one most likely subject, one alternative · subjects and scores shown after you choose'
        : 'two different subjects · shown after you choose';
    } else {
      text = subjects.map((s, i) => `${option(i)}: ${detail(s, i)}`).join(' · ');
    }
    out.push({ key: 'drew', label: 'drawing', text });
  }

  if (r.variety) {
    out.push({
      key: 'variety',
      label: 'variety',
      text: `${r.variety.candidates} candidate drawings generated`
        + (r.variety.eligible != null && r.variety.eligible < r.variety.candidates
          ? ` · ${r.variety.eligible} passed the subject match filter` : '')
        + ' · offered the most visually different eligible pair'
        + ` (visual difference ${r.variety.distance.toFixed(2)} vs ${r.variety.averageDistance.toFixed(2)} average, measured by HOG)`,
    });
  }

  const g = r.greedy;
  if (g && g.candidates.length) {
    const scored = g.candidates.some((c) => c.score != null);
    const chosen = g.chosenIndex != null ? g.candidates[g.chosenIndex] : undefined;
    const byAudra = g.objective === 'audra';
    out.push({
      key: 'greedy',
      label: 'greedy',
      text: `${g.candidates.length} generated · picked by ${byAudra ? 'AuDrA only' : 'novelty × value'}`
        + (scored ? ` · AuDrA average ${score(g.averageScore)}, chosen ${score(g.chosenScore)}` : ' · AuDrA unscored')
        + (g.averageSurprise != null && chosen ? ` · surprise average ${g.averageSurprise.toFixed(2)}, chosen ${chosen.surprise.toFixed(2)}` : '')
        + (g.scoringError ? ` · ${g.scoringError}` : ''),
    });
    if (chosen) {
      out.push({
        key: 'chosen',
        label: 'chosen',
        text: `#${(g.chosenIndex ?? 0) + 1}: ${chosen.strategy}, temp ${chosen.temperature.toFixed(2)}`
          + (chosen.strength ? `, variation ${chosen.strength.toFixed(2)}` : '')
          + ` · value ${chosen.value.toFixed(2)} · novelty ${chosen.novelty.toFixed(2)}`
          + (chosen.recognizability != null ? ` · recognizer score for subject ${Math.round(chosen.recognizability * 100)}%` : ''),
      });
    }
    out.push({
      key: 'candidates',
      label: byAudra ? 'AuDrA' : 'creativity',
      text: g.candidates.map((c, i) => {
        const v = byAudra ? score(c.score) : c.creativity.toFixed(2);
        return i === g.chosenIndex ? `[${v}]` : v;
      }).join(' '),
    });
  }

  // AuDrA for the whole drawing. In a duel, wait until the player has chosen so the
  // scores can't influence the choice.
  if (r.before == null) {
    out.push({ key: 'audra', label: 'AuDrA', text: `unavailable${r.scoringError ? `: ${r.scoringError}` : ''}` });
  } else if (isDuel && kept == null) {
    out.push({ key: 'audra', label: 'AuDrA', text: 'scored — shown after you choose' });
  } else if (isDuel) {
    out.push({
      key: 'audra',
      label: 'AuDrA',
      text: options.map((o, i) => `option ${i + 1}${i === kept ? ' (kept)' : ''} ${score(o.after)}`
        + ` (AI alone ${score(o.aiOnly)})`).join(' · '),
    });
    const k = options[kept ?? 0];
    if (k?.after != null) {
      out.push({ key: 'score-change', label: 'AuDrA change', text: `whole drawing ${score(r.before)} before AI → ${score(k.after)} after AI (${signed(k.after - r.before)})` });
    }
  } else if (options[0]?.after != null) {
    const o = options[0];
    out.push({
      key: 'audra',
      label: 'AuDrA',
      text: `whole drawing ${score(r.before)} before AI → ${score(o.after)} after AI (${signed(o.after! - r.before)}) · AI strokes alone ${score(o.aiOnly)}`,
    });
  }

  const parts = [`${secs(t.total)} s total`];
  if (t.recognize != null) parts.push(`recognize ${secs(t.recognize)}`);
  parts.push(`model ${secs(t.model)}`);
  if (t.generate != null) {
    parts[parts.length - 1] += ` (generate ${secs(t.generate)}, render ${secs(t.renderCandidates)}, score ${secs(t.scoreCandidates)})`;
  }
  if (t.render != null) parts.push(`render ${secs(t.render)}`);
  parts.push(`score ${secs(t.scoreDrawing)}`);
  out.push({ key: 'time', label: 'time', text: parts.join(' · ') });
  return out;
}

/** A console-style log under the canvas: one block per AI turn. */
export default function TurnConsole({ entries, onClear }: Props) {
  const bodyRef = useRef<HTMLDivElement>(null);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (expanded) bodyRef.current?.scrollTo({ top: bodyRef.current.scrollHeight });
  }, [entries, expanded]);
  const tally = keptReadings(entries);
  const choices = tally.obvious + tally.reinterpretation;

  return (
    <section className="console" aria-label="AI turn console">
      <div className={`console-head${expanded ? ' is-open' : ''}`}>
        <span>Console</span>
        {choices > 0 && (
          <span className="console-tally" title="Duels where you chose between the top guess and an alternative subject">
            you kept: most likely {tally.obvious} · alternative {tally.reinterpretation}
          </span>
        )}
        <button type="button" className="link" aria-expanded={expanded} aria-controls="turn-console-body"
          onClick={() => setExpanded((open) => !open)}>
          {expanded ? 'Hide' : 'Show'}
        </button>
        {expanded && <button type="button" className="link" onClick={onClear} disabled={!entries.length}>
          Clear
        </button>}
      </div>
      <div className="console-body" id="turn-console-body" ref={bodyRef} role="log" hidden={!expanded}>
        {!entries.length && <div className="console-empty">AI turn reports will appear here.</div>}
        {entries.map((entry, i) => (
          <div className="console-entry" key={i}>
            <div className="console-title">
              ── {entry.report.totalTurns === null
                ? `Turn ${entry.report.turn}`
                : `Turn ${entry.report.turn}/${entry.report.totalTurns}`} · {modeLabel(entry.report.mode)}
            </div>
            {lines(entry).map((l) => (
              <div className="console-line" key={l.key}>
                <span className="console-label">{l.label}</span>
                <span>{l.text}</span>
              </div>
            ))}
          </div>
        ))}
      </div>
    </section>
  );
}

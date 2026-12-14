import {
  AI_MODES, GREEDY_OBJECTIVES, MAX_GREEDY_ITERATIONS, MAX_TURNS, SUBJECT_SOURCES, VARIATIONS,
} from '../config';
import type { AIMode, GreedyObjective, SubjectSource, Variation } from '../types';

interface Props {
  mode: AIMode;
  onChange: (mode: AIMode) => void;
  disabled: boolean;
  totalTurns: number | null;
  /** Lowest allowed turn count (the current turn: you can't end before it). */
  minTurns: number;
  onTotalTurnsChange: (turns: number | null) => void;
  iterations: number;
  onIterationsChange: (iterations: number) => void;
  /** Turn and candidate counts can still change while the AI's options are shown. */
  settingsDisabled: boolean;
  subjectSource: SubjectSource;
  onSubjectSourceChange: (source: SubjectSource) => void;
  objective: GreedyObjective;
  onObjectiveChange: (objective: GreedyObjective) => void;
  variation: Variation;
  onVariationChange: (variation: Variation) => void;
}

/** Parse a number input, clamped to [min, max]; null while the field is empty or invalid. */
function clampInput(value: string, min: number, max: number): number | null {
  const n = Math.round(Number(value));
  if (value.trim() === '' || !Number.isFinite(n)) return null;
  return Math.min(max, Math.max(min, n));
}

export default function ModeSelector({ mode, onChange, disabled, totalTurns, minTurns, onTotalTurnsChange,
  iterations, onIterationsChange, settingsDisabled, subjectSource, onSubjectSourceChange,
  objective, onObjectiveChange, variation, onVariationChange }: Props) {
  const current = AI_MODES.find((m) => m.id === mode);
  return (
    <div className="mode-bar">
      <span className="mode-title" id="mode-label">AI partner</span>
      <div className="mode-options" role="radiogroup" aria-labelledby="mode-label">
        {AI_MODES.map((m) => (
          <button key={m.id} type="button" role="radio" aria-checked={mode === m.id}
            className={`mode-btn${mode === m.id ? ' active' : ''}`}
            onClick={() => onChange(m.id)} disabled={disabled} title={m.description}>
            {m.label}
          </button>
        ))}
      </div>
      <label className="subject-select"
        title="Recognize: the AI guesses what you drew and picks among its likelier interpretations, not always the most obvious">
        <span className="mode-title">Subjects</span>
        <select value={subjectSource} disabled={disabled}
          onChange={(e) => onSubjectSourceChange(e.target.value as SubjectSource)}>
          {SUBJECT_SOURCES.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
        </select>
      </label>
      <label className="subject-select" title={VARIATIONS.find((v) => v.id === variation)?.description}>
        <span className="mode-title">Models</span>
        <select value={variation} disabled={disabled}
          onChange={(e) => onVariationChange(e.target.value as Variation)}>
          {VARIATIONS.map((v) => <option key={v.id} value={v.id} title={v.description}>{v.label}</option>)}
        </select>
      </label>
      <label className="number-setting" title="N/A has no turn limit; use Finish drawing to end">
        <span className="mode-title">Turns</span>
        <select value={totalTurns === null ? 'na' : String(totalTurns)} disabled={settingsDisabled}
          onChange={(e) => {
            onTotalTurnsChange(e.target.value === 'na' ? null : Number(e.target.value));
          }}>
          <option value="na">N/A</option>
          {Array.from({ length: Math.max(MAX_TURNS, minTurns) - minTurns + 1 }, (_, i) => minTurns + i)
            .map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
      </label>
      {mode === 'greedy' && (
        <label className="number-setting" title="How many drawings Greedy tries before keeping the most creative">
          <span className="mode-title">Candidates</span>
          <input type="number" min={1} max={MAX_GREEDY_ITERATIONS} value={iterations} disabled={disabled}
            onChange={(e) => {
              const n = clampInput(e.target.value, 1, MAX_GREEDY_ITERATIONS);
              if (n !== null) onIterationsChange(n);
            }} />
        </label>
      )}
      {mode === 'greedy' && (
        <label className="subject-select" title="How Greedy chooses which candidate to keep">
          <span className="mode-title">Picks by</span>
          <select value={objective} disabled={disabled}
            onChange={(e) => onObjectiveChange(e.target.value as GreedyObjective)}>
            {GREEDY_OBJECTIVES.map((o) => <option key={o.id} value={o.id} title={o.description}>{o.label}</option>)}
          </select>
        </label>
      )}
      {current && <p className="mode-description">{current.description}</p>}
    </div>
  );
}

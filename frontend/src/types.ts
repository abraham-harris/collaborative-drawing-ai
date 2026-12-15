export type Tool = 'brush';

export interface Point {
  x: number;
  y: number;
}

export interface BrushSettings {
  tool: Tool;
  color: string;
  size: number;
  /** 0..1 */
  opacity: number;
  filled: boolean;
}

/**
 * One thing the human did on the canvas, in canvas pixel coordinates.
 * `points` is the full pen stroke path.
 */
export interface DrawAction {
  tool: Tool;
  color: string;
  size: number;
  opacity: number;
  filled: boolean;
  points: Point[];
}

/** Which drawing model the AI uses (keys of MODELS in backend/drawing_models). */
export type AIMode = 'complete' | 'continue' | 'greedy';

/** Body POSTed to the Python server when the human clicks Submit. */
export interface SubmitPayload {
  /** 1-based index of the current turn. */
  turn: number;
  /** How many turns this game has. */
  totalTurns: number | null;
  width: number;
  height: number;
  /** The full current canvas as a PNG data URL ("data:image/png;base64,..."). */
  image: string;
  /** Vector record of what the human drew during this turn. */
  actions: DrawAction[];
  /** Accepted human and AI strokes from earlier rounds, plus this turn. */
  contextActions: DrawAction[];
  /** Which drawing mode both candidates should use. */
  mode: AIMode;
  /** How many candidates Greedy generates. */
  greedyIterations: number;
  /** Where the AI's subjects come from: interpretations of the drawing, or random. */
  subjectSource: SubjectSource;
  /** How Greedy picks among its candidates. */
  greedyObjective: GreedyObjective;
  /** Which SketchRNN models draw. */
  variation: Variation;
}

export type SubjectSource = 'recognize' | 'random';

/** An interpretation of the drawing: the recognizer's top guess, or a less obvious guess. */
export type Reading = 'obvious' | 'reinterpretation';

/** Display names for the recognizer's subject roles. The API keeps its existing keys. */
export const READING_LABEL: Record<Reading, string> = {
  obvious: 'most likely',
  reinterpretation: 'alternative',
};

/** How Greedy picks among its candidates. */
export type GreedyObjective = 'novelty-value' | 'audra';

/** Which SketchRNN models draw: VAE guided by the drawing ('latent') or decoder-only ('handoff'). */
export type Variation = 'latent' | 'handoff';

export interface AICandidate {
  /** The combined human + AI drawing as a PNG data URL. */
  image: string;
  message: string;
  mode: AIMode;
  aiActions: DrawAction[];
}

/** Two candidates to choose between, or (Greedy) one the AI already chose. */
export interface AIResponse {
  candidates: [AICandidate, AICandidate] | [AICandidate];
  report?: TurnReport;
}

/** One of Greedy's candidates (subjects are hidden, as in a duel). */
export interface GreedyCandidate {
  strategy: 'complete' | 'continue';
  /** Index (in the drawing so far) of the stroke a "continue" candidate extended. */
  extends: number | null;
  temperature: number;
  /** px of line drawn. */
  ink: number;
  /** AuDrA score of the whole drawing with this candidate added (null if unscored). */
  score: number | null;
  /** How clearly the drawing with this candidate reads as the subject (recognizer probability). */
  recognizability: number | null;
  /** How unexpected the candidate's strokes are to the subject's SketchRNN (mean negative log-likelihood). */
  surprise: number;
  /** value (AuDrA + recognizability) and novelty (surprise), each scaled 0–1 within the turn, and their combination. */
  value: number;
  novelty: number;
  creativity: number;
  /** Drawing-aware models: how far this candidate's latent vector was mixed away from the drawing's (0–1). */
  strength: number;
}

/** What happened during one AI turn (see backend/server.py and ai_model.py). Times are seconds. */
export interface TurnReport {
  turn: number;
  totalTurns: number | null;
  mode: AIMode;
  /** px of line the human drew this turn, and the most the AI could use. */
  humanInk?: number;
  inkBudget?: number;
  /** AuDrA score of the drawing before the AI's turn. */
  before?: number;
  /** Each returned drawing: its ink, and AuDrA scores for the whole drawing with it and its strokes alone. */
  options?: { ink: number; strokes: number; after?: number; aiOnly?: number }[];
  scoringError?: string;
  /** Complete / Continue: how many options were drawn, and the HOG embedding distance of the
   *  two kept (the most different pair) versus the average pair. */
  variety?: { candidates: number; eligible?: number; distance: number; averageDistance: number };
  /** Per returned option: how strongly the recognizer reads the drawing as the option's
   *  subject before and with its strokes (does it build toward its subject?). */
  toward?: { subject: string; before: number; after: number }[];
  /** How subjects were picked: recognized from the drawing, or random (recognition off,
   *  blank canvas, or recognizer unavailable). */
  subjectsFrom?: 'recognized' | 'off' | 'blank' | 'unavailable';
  /** What each returned option set out to draw. */
  subjects?: string[];
  /** What the recognizer thinks the drawing is (only when subjects come from recognition). */
  recognition?: {
    guesses: { subject: string; probability: number }[];
    /** Duel: which option draws the top guess ('obvious') and which a less obvious one. */
    readings?: Reading[];
    /** Greedy: whether the turn's subject is the top guess or a less obvious one. */
    reading?: Reading;
    /** For each option (drawing-aware models only): how far its latent vector was mixed
     *  away from the drawing's own (0–1). */
    variations?: ({ strength?: number } | null)[];
  };
  greedy?: {
    iterations: number;
    objective?: GreedyObjective;
    averageSurprise?: number;
    candidates: GreedyCandidate[];
    averageScore?: number | null;
    chosenIndex?: number;
    chosenScore?: number | null;
    scoringError?: string;
  };
  timings: Partial<Record<'total' | 'recognize' | 'model' | 'generate' | 'novelty' | 'renderCandidates' | 'scoreCandidates' | 'render' | 'scoreDrawing', number>>;
}

export type Phase = 'human' | 'ai' | 'choose' | 'done';

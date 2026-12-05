import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';

import {
  api,
  type BenchmarkPlan,
  type BenchmarkResult,
  type Comparison,
  type CompareModel,
  type Model,
  type PromptRun,
} from '../api/client';
import JobStatus, { useJob } from '../components/JobStatus';
import { Card, CardHead, Empty, ErrorBox, Notice } from '../components/ui';
import { compactNumber, plural, relativeDate } from '../lib/format';
import { jobBusy, percent } from '../lib/measure';
import { duration } from '../lib/training';
import {
  AddExam,
  AnswersPanel,
  FindBenchmark,
  hasAnswers,
  OWN,
  QuestionPairs,
  StopJob,
  UNCHECKED,
} from './BenchmarkExtras';
import EvaluationsPage from './EvaluationsPage';

const NOT_YET = 'Not measured yet';

function measured(value: number | null, text: string | null): string {
  if (value === null) return NOT_YET;
  return text ? `${value.toFixed(3)} on ${text}` : value.toFixed(3);
}

function trainedOn(m: CompareModel): string {
  const own = m.tokens_seen ?? 0;
  if (m.tokens_before && m.base_name)
    return `${compactNumber(m.tokens_before + own)} (${compactNumber(m.tokens_before)} by ${m.base_name}, then ${compactNumber(own)} here)`;
  if (m.base_name) return `${compactNumber(own)} here, on top of ${m.base_name}`;
  return own ? compactNumber(own) : 'None here';
}

// about this much held-out text is read for a quick measure
const SAMPLE_BYTES = 1_000_000;

// two tabs: side by side, and measuring one model
export default function ComparePage() {
  const measure = useLocation().pathname === '/compare/measure';
  return (
    <>
      <div className="page-intro">
        <h1 className="h1">Compare</h1>
      </div>
      <nav className="tabs" aria-label="Compare">
        <Link
          to="/compare"
          className={measure ? undefined : 'active'}
          aria-current={measure ? undefined : 'page'}
        >
          Side by side
        </Link>
        <Link
          to="/compare/measure"
          className={measure ? 'active' : undefined}
          aria-current={measure ? 'page' : undefined}
        >
          Measure
        </Link>
      </nav>
      {measure ? <EvaluationsPage /> : <TwoModels />}
    </>
  );
}

function TwoModels() {
  const models = useQuery({ queryKey: ['models', 'all'], queryFn: api.listAllModels });
  const [params] = useSearchParams();
  const [first, setFirst] = useState(params.get('model') ?? '');
  const [second, setSecond] = useState(params.get('with') ?? '');
  const chosen = [first, second].filter(Boolean);
  const compared = useQuery({
    queryKey: ['compare', chosen],
    queryFn: () => api.compare(chosen),
    enabled: chosen.length > 0,
  });
  const list = models.data?.items ?? [];

  return (
    <>
      <div className="page-intro">
        <p className="lede">
          Put two models side by side: their size and loss, benchmark scores with how sure each
          score is, and their answers to the same prompts.
        </p>
      </div>

      <Card>
        <CardHead title="Models" />
        <div className="card-body">
          {models.error ? (
            <ErrorBox message={models.error.message} onRetry={() => void models.refetch()} />
          ) : models.isPending ? (
            <p className="muted" role="status">
              Loading models…
            </p>
          ) : !list.length ? (
            <Empty
              title="No models yet"
              hint="Train one on the Train page, or import one from Hugging Face on the Models page."
            />
          ) : (
            <div className="dataset-form">
              <ModelSelect label="First model" models={list} value={first} onChange={setFirst} />
              <ModelSelect
                label="Second model"
                models={list.filter((m) => m.id !== first)}
                value={second}
                onChange={setSecond}
                optional
              />
            </div>
          )}
        </div>
      </Card>

      {compared.error ? (
        <ErrorBox message={compared.error.message} onRetry={() => void compared.refetch()} />
      ) : compared.data ? (
        <>
          <SideBySide out={compared.data} />
          {compared.data.models.map((side) => (
            <BenchmarkCard key={side.id} side={side} />
          ))}
          {compared.data.models.length === 2 ? (
            <QuestionPairs models={compared.data.models} />
          ) : null}
          <PromptsCard models={compared.data.models} runs={compared.data.prompt_runs} />
        </>
      ) : chosen.length ? (
        <p className="muted" role="status">
          Loading the comparison…
        </p>
      ) : null}
    </>
  );
}

function ModelSelect({
  label,
  models,
  value,
  onChange,
  optional,
}: {
  label: string;
  models: Model[];
  value: string;
  onChange: (next: string) => void;
  optional?: boolean;
}) {
  return (
    <label className="field">
      <span className="label">{label}</span>
      <select
        className="input"
        aria-label={label}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      >
        <option value="">{optional ? 'None' : 'Choose a model'}</option>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
            {m.source === 'hub' ? ' (imported)' : ''}
          </option>
        ))}
      </select>
    </label>
  );
}

function SameText({ models }: { models: CompareModel[] }) {
  const queryClient = useQueryClient();
  const texts = useQuery({ queryKey: ['datasets'], queryFn: api.listDatasets });
  const ready = (texts.data?.items ?? []).filter((d) => d.status === 'ready');
  const [picked, setPicked] = useState('');
  const text =
    ready.find((d) => d.id === picked) ?? ready.find((d) => d.id === models[0].text_id) ?? ready[0];
  const [jobIds, setJobIds] = useState<string[]>([]);
  const done = () => void queryClient.invalidateQueries({ queryKey: ['compare'] });
  const first = useJob(jobIds[0] ?? null, done);
  const second = useJob(jobIds[1] ?? null, done);
  const start = useMutation({
    mutationFn: async () => {
      const made: string[] = [];
      for (const m of models) {
        const one = await api.createBpbEvaluation({
          model_id: m.id,
          model_source: 'native',
          dataset_id: (text as { id: string }).id,
          sample_bytes: SAMPLE_BYTES,
          device: 'auto',
        });
        if (one.job_id) made.push(one.job_id);
      }
      return made;
    },
    onSuccess: setJobIds,
  });
  const busy = start.isPending || jobBusy(first.data) || jobBusy(second.data);
  if (!text) return null;
  return (
    <form
      className="card-body stack"
      onSubmit={(event) => {
        event.preventDefault();
        if (!busy) start.mutate();
      }}
    >
      <div className="dataset-form">
        <label className="field">
          <span className="label">Measure on the same text</span>
          <select
            className="input"
            aria-label="Text to measure on"
            value={text.id}
            onChange={(event) => setPicked(event.target.value)}
          >
            {ready.map((d) => (
              <option key={d.id} value={d.id}>
                {typeof d.config.bucket_name === 'string' ? d.config.bucket_name : d.name} (saved{' '}
                {relativeDate(d.created_at)})
              </option>
            ))}
          </select>
          <span className="hint">
            {models.length > 1
              ? 'Both models read the same held-out text, about the first 1 MB of it. Each gets its bits per byte.'
              : 'The model reads held-out text, about the first 1 MB of it, and gets its bits per byte.'}{' '}
            Lower is better.
          </span>
        </label>
        <div>
          <button type="submit" className="btn btn-primary" disabled={busy}>
            {busy ? 'Measuring…' : models.length > 1 ? 'Measure both' : 'Measure it'}
          </button>
        </div>
      </div>
      {start.error ? <Notice tone="bad">{start.error.message}</Notice> : null}
      <JobStatus job={first.data} />
      <JobStatus job={second.data} />
    </form>
  );
}

function SideBySide({ out }: { out: Comparison }) {
  const models = out.models;
  const rows: [string, (m: CompareModel) => string][] = [
    ['Where it came from', (m) => (m.source === 'hub' ? 'Imported' : 'Trained here')],
    ['Weights', (m) => compactNumber(m.parameters)],
    ['Vocabulary', (m) => `${m.vocab_size.toLocaleString()} word pieces`],
    ['Context', (m) => `${m.ctx_len.toLocaleString()} word pieces`],
    ['Licence', (m) => m.license ?? (m.source === 'hub' ? 'Unknown' : 'Yours')],
    ['Word pieces trained on', trainedOn],
    ['Best validation loss', (m) => measured(m.best_val_loss, m.loss_on)],
    ['Bits per byte', (m) => measured(m.bits_per_byte, m.bits_on)],
  ];
  return (
    <Card>
      <CardHead title="Side by side" />
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">
                <span className="muted">What</span>
              </th>
              {models.map((m) => (
                <th key={m.id} scope="col">
                  {m.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, value]) => (
              <tr key={label}>
                <th scope="row">{label}</th>
                {models.map((m) => (
                  <td key={m.id}>{value(m)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="card-body stack">
        {out.loss_same_text === false ? (
          <Notice tone="warn">
            These two losses were measured on different text, so they do not say which model is
            better.{' '}
            {out.bits_same_text
              ? 'Compare their bits per byte instead: both are from the same text.'
              : 'Measure both on the same text below.'}
          </Notice>
        ) : null}
        {out.bits_same_text === false ? (
          <Notice tone="warn">
            These two bits per byte were measured on different text. Measure both on the same text
            below.
          </Notice>
        ) : null}
        <p className="hint">
          Loss is only comparable between models that read the same vocabulary and were measured on
          the same text. Bits per byte does not depend on the vocabulary.
        </p>
      </div>
      <SameText models={models} />
    </Card>
  );
}

type Benchmark = BenchmarkPlan['allowed'][number];

const QUICK_LIMIT = 200;

// the question limit counts for each part of a benchmark
function asked(b: Benchmark, limit: number | null): number {
  return limit ? Math.min(b.questions, limit * b.parts) : b.questions;
}

function BenchmarkCard({ side }: { side: CompareModel }) {
  const queryClient = useQueryClient();
  const plan = useQuery({
    queryKey: ['benchmarkPlan', side.id],
    queryFn: () => api.benchmarkPlan(side.id),
  });
  // null until you pick something, then the plan's quick look counts
  const [picked, setPicked] = useState<string[] | null>(null);
  const [typed, setTyped] = useState<string | null>(null);
  const [shots, setShots] = useState('');
  const [asChat, setAsChat] = useState(false);
  const [marker, setMarker] = useState('');
  const models = useQuery({ queryKey: ['models', 'all'], queryFn: api.listAllModels });
  const [jobId, setJobId] = useState<string | null>(null);
  // found in the harness's own list, so their size is not known
  const [extra, setExtra] = useState<string[]>([]);
  const job = useJob(jobId, () => {
    void queryClient.invalidateQueries({ queryKey: ['compare'] });
    void queryClient.invalidateQueries({ queryKey: ['benchmarkPlan', side.id] });
  });
  const allowed = plan.data?.allowed ?? [];
  const refused = plan.data?.refused ?? [];
  const quick = allowed.filter((b) => b.quick).map((b) => b.task);
  const ticked = new Set(picked ?? (quick.length ? quick : allowed.map((b) => b.task)));
  const limit = typed ?? (quick.length ? String(QUICK_LIMIT) : '');
  const chosen = allowed.filter((b) => ticked.has(b.task));
  const extraOn = extra.filter((task) => ticked.has(task));
  const count = chosen.length + extraOn.length;
  const everything = [...allowed.map((b) => b.task), ...extra];
  const scored = new Set(side.benchmark?.scores.map((score) => score.task));
  const unscored = scored.size ? allowed.filter((b) => !scored.has(b.task)).map((b) => b.task) : [];
  const refreshPlans = () => void queryClient.invalidateQueries({ queryKey: ['benchmarkPlan'] });
  const removeExam = useMutation({
    mutationFn: (task: string) => api.deleteExam(task),
    onSuccess: refreshPlans,
  });
  const groups = [...new Set(allowed.map((b) => b.group))];
  const inGroup = (group: string) => allowed.filter((b) => b.group === group);
  const all = (tasks: string[]) => tasks.every((task) => ticked.has(task));
  const flip = (tasks: string[]) => {
    const next = new Set(ticked);
    const on = all(tasks);
    for (const task of tasks) {
      if (on) next.delete(task);
      else next.add(task);
    }
    setPicked([...next]);
  };
  const cap = limit ? Number(limit) : null;
  const questions = chosen.reduce((sum, b) => sum + asked(b, cap), 0);
  // a choice question is scored once per choice
  const passes = chosen.reduce((sum, b) => sum + asked(b, cap) * b.cost, 0);
  const perPass = plan.data?.seconds_per_pass ?? null;
  const unknown = extraOn.length ? `, plus ${extraOn.length} of unknown size` : '';
  const sizeText = `About ${questions.toLocaleString()} questions${unknown}.`;
  const timeText =
    perPass !== null
      ? `It takes about ${duration(passes * perPass)}.`
      : 'Run once to see how long it takes.';
  const quickOn = count === quick.length && all(quick);
  const resumeOn = count === unscored.length && all(unscored);
  // an exam with a marking guide is marked by another model, and a small one cannot do it
  const needsMarker = chosen.some((b) => b.judged);
  const markers = (models.data?.items ?? []).filter((m) => m.param_count >= 900_000_000);
  const start = useMutation({
    mutationFn: (fetchOnly: boolean) =>
      api.startBenchmark({
        model_id: side.id,
        tasks: [...chosen.map((b) => b.task), ...extraOn],
        limit: cap,
        device: 'auto',
        fewshot: shots === '' ? null : Number(shots),
        chat: asChat,
        fetch_only: fetchOnly,
        marker_id: needsMarker && marker ? marker : null,
      }),
    onSuccess: (started) => setJobId(started.id),
  });
  const busy = start.isPending || jobBusy(job.data);

  return (
    <Card>
      <CardHead title={`Benchmarks: ${side.name}`} />
      <div className="card-body stack">
        {plan.error ? (
          <ErrorBox message={plan.error.message} onRetry={() => void plan.refetch()} />
        ) : null}
        {allowed.length ? (
          <form
            className="stack"
            onSubmit={(event) => {
              event.preventDefault();
              if (count && !busy) start.mutate(false);
            }}
          >
            <div className="seg" role="group" aria-label="Benchmark sets">
              {quick.length ? (
                <button
                  type="button"
                  className={quickOn ? 'on' : undefined}
                  aria-pressed={quickOn}
                  onClick={() => {
                    setPicked(quick);
                    setTyped(String(QUICK_LIMIT));
                  }}
                >
                  Quick look
                </button>
              ) : null}
              {groups.map((group) => {
                const tasks = inGroup(group).map((b) => b.task);
                return (
                  <button
                    key={group}
                    type="button"
                    className={all(tasks) ? 'on' : undefined}
                    aria-pressed={all(tasks)}
                    onClick={() => flip(tasks)}
                  >
                    {group}
                  </button>
                );
              })}
              <button
                type="button"
                className={count === everything.length ? 'on' : undefined}
                aria-pressed={count === everything.length}
                onClick={() => setPicked(everything)}
              >
                Everything
              </button>
              {unscored.length ? (
                <button
                  type="button"
                  className={resumeOn ? 'on' : undefined}
                  aria-pressed={resumeOn}
                  onClick={() => setPicked(unscored)}
                >
                  Not scored yet
                </button>
              ) : null}
            </div>
            <details className="disclosure">
              <summary>
                Pick single benchmarks{' '}
                <span className="muted">
                  ({count} of {everything.length})
                </span>
              </summary>
              <div className="stack">
                {groups.map((group) => (
                  <div key={group} role="group" aria-label={group}>
                    <span className="label">{group}</span>
                    {inGroup(group).map((b) => (
                      <div key={b.task}>
                        <label className="help-toggle">
                          <input
                            type="checkbox"
                            checked={ticked.has(b.task)}
                            onChange={() => flip([b.task])}
                          />
                          {b.name}{' '}
                          <span className="muted">
                            {plural(b.questions, 'question')}
                            {b.locked ? ', needs a Hugging Face sign-in' : ''}
                          </span>
                        </label>
                        {group === OWN ? (
                          <>
                            {' '}
                            <button
                              type="button"
                              className="btn-link"
                              aria-label={`Delete ${b.name}`}
                              disabled={removeExam.isPending}
                              onClick={() => removeExam.mutate(b.task)}
                            >
                              Delete
                            </button>
                          </>
                        ) : null}
                      </div>
                    ))}
                  </div>
                ))}
                {extra.length ? (
                  <div role="group" aria-label={UNCHECKED}>
                    <span className="label">{UNCHECKED}</span>
                    {extra.map((task) => (
                      <div key={task}>
                        <label className="help-toggle">
                          <input
                            type="checkbox"
                            checked={ticked.has(task)}
                            onChange={() => flip([task])}
                          />
                          {task} <span className="muted">size not known</span>
                        </label>
                      </div>
                    ))}
                  </div>
                ) : null}
                {removeExam.error ? <Notice tone="bad">{removeExam.error.message}</Notice> : null}
                <AddExam
                  onAdded={(exam) => {
                    setPicked([...ticked, exam.task]);
                    refreshPlans();
                  }}
                />
                <FindBenchmark
                  added={extra}
                  onAdd={(task) => {
                    setExtra([...extra, task]);
                    setPicked([...ticked, task]);
                  }}
                />
              </div>
            </details>
            <div className="dataset-form">
              <label className="field">
                <span className="label">Questions per benchmark (optional)</span>
                <input
                  type="number"
                  className="input"
                  aria-label="Questions per benchmark"
                  min={1}
                  placeholder="All of them"
                  value={limit}
                  onChange={(event) => setTyped(event.target.value)}
                />
                <span className="hint">A few hundred gives a quick look with wide intervals.</span>
              </label>
              <label className="field">
                <span className="label">Solved examples shown first (optional)</span>
                <input
                  type="number"
                  className="input"
                  aria-label="Solved examples shown first"
                  min={0}
                  max={25}
                  placeholder="Each benchmark's own"
                  value={shots}
                  onChange={(event) => setShots(event.target.value)}
                />
                <span className="hint">Published scores often use 5.</span>
              </label>
              <div>
                <button type="submit" className="btn btn-primary" disabled={!count || busy}>
                  {busy ? 'Answering…' : `Run ${plural(count, 'benchmark')}`}
                </button>{' '}
                <button
                  type="button"
                  className="btn"
                  disabled={!count || busy}
                  title="Download them now, so a later run needs no internet"
                  onClick={() => start.mutate(true)}
                >
                  Only get the questions
                </button>
              </div>
            </div>
            {plan.data?.chat ? (
              <label className="help-toggle">
                <input
                  type="checkbox"
                  checked={asChat}
                  onChange={(event) => setAsChat(event.target.checked)}
                />
                Lay the questions out as a chat
              </label>
            ) : null}
            {needsMarker ? (
              <div className="dataset-form">
                <ModelSelect
                  label="Marker model"
                  models={markers}
                  value={marker}
                  onChange={setMarker}
                />
                <p className="hint">
                  {markers.length
                    ? 'It reads each answer and its marking guide, and says if it earns the mark.'
                    : 'Import a model of about 1 billion parameters or more to mark these answers.'}
                </p>
              </div>
            ) : null}
            {count ? (
              <p className="hint">
                {chosen.length ? `${sizeText} ${timeText}` : 'Size not known.'}
              </p>
            ) : null}
          </form>
        ) : null}
        {start.error ? <Notice tone="bad">{start.error.message}</Notice> : null}
        <JobStatus job={job.data} />
        <StopJob job={job.data} />
        {side.benchmark ? (
          <Scores result={side.benchmark} modelId={side.id} />
        ) : allowed.length ? (
          <p className="muted">No benchmark results yet.</p>
        ) : null}
        {side.benchmark?.stopped ? (
          <p className="hint">Stopped early. The scores so far are kept.</p>
        ) : null}
        {side.benchmark?.failed.length ? (
          <details className="disclosure" open>
            <summary>
              No score <span className="muted">({side.benchmark.failed.length})</span>
            </summary>
            <ul>
              {side.benchmark.failed.map((row) => (
                <li key={row.task}>
                  <strong>{row.name}</strong>: {row.reason}
                </li>
              ))}
            </ul>
          </details>
        ) : null}
        {side.source === 'hub' ? (
          <p className="hint">
            An imported model may have seen these public questions in its training. A model trained
            here has not.
          </p>
        ) : null}
        {refused.length ? (
          <details className="disclosure" open={!allowed.length}>
            <summary>
              Not run on this size <span className="muted">({refused.length})</span>
            </summary>
            <ul>
              {refused.map((row) => (
                <li key={row.task}>
                  <strong>{row.name}</strong>: {row.reason}
                </li>
              ))}
            </ul>
          </details>
        ) : null}
      </div>
    </Card>
  );
}

export function Scores({ result, modelId }: { result: BenchmarkResult; modelId: string }) {
  const [looking, setLooking] = useState<string | null>(null);
  const looked = result.scores.filter(hasAnswers).find((score) => score.task === looking);
  return (
    <>
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              <th>Benchmark</th>
              <th className="num">Score</th>
              <th>95% interval</th>
              <th className="num">Chance</th>
              <th className="num">Questions</th>
            </tr>
          </thead>
          <tbody>
            {result.scores.map((score) => (
              <tr key={score.task}>
                <td>
                  {score.name}
                  {score.note ? <span className="muted"> ({score.note})</span> : null}
                  {hasAnswers(score) ? (
                    <>
                      {' '}
                      <button
                        type="button"
                        className="btn-link"
                        aria-label={`Answers for ${score.name}`}
                        aria-expanded={looking === score.task}
                        onClick={() => setLooking(looking === score.task ? null : score.task)}
                      >
                        Answers
                      </button>
                    </>
                  ) : null}
                </td>
                <td className="num">
                  <strong>
                    {score.metric === 'bits_per_byte'
                      ? `${score.score.toFixed(3)} bits per byte`
                      : percent(score.score)}
                  </strong>
                </td>
                <td>
                  {score.low !== null && score.high !== null
                    ? `${percent(score.low)} to ${percent(score.high)}`
                    : 'Not known'}
                </td>
                <td className="num">{score.chance !== null ? percent(score.chance, 0) : 'None'}</td>
                <td className="num">
                  {score.questions?.toLocaleString() ?? 'Not known'}
                  {score.limit ? ' (quick look)' : ''}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="hint" style={{ margin: 0 }}>
        A score whose interval reaches down to chance is not better than guessing.
        {result.scores.some((score) => score.metric === 'bits_per_byte')
          ? ' For bits per byte, lower is better.'
          : ''}
        {result.finished_at ? ` Measured ${relativeDate(result.finished_at)}.` : ''}
      </p>
      <div>
        <a className="btn btn-sm" href={api.benchmarkExportUrl(modelId)} download>
          Download scores (CSV)
        </a>
      </div>
      {looked ? <AnswersPanel key={`${looked.job_id} ${looked.task}`} score={looked} /> : null}
    </>
  );
}

function PromptsCard({ models, runs }: { models: CompareModel[]; runs: PromptRun[] }) {
  const queryClient = useQueryClient();
  const [prompts, setPrompts] = useState('');
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [length, setLength] = useState(64);
  const [seed, setSeed] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJob(jobId, () => {
    void queryClient.invalidateQueries({ queryKey: ['compare'] });
  });
  const lines = prompts
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  const start = useMutation({
    mutationFn: () =>
      api.comparePrompts({
        model_ids: models.map((m) => m.id),
        prompts: lines,
        temperature,
        top_k: topK,
        max_new_tokens: length,
        seed,
        device: 'auto',
      }),
    onSuccess: (started) => setJobId(started.id),
  });
  const busy = start.isPending || jobBusy(job.data);
  const two = models.length === 2;

  return (
    <Card>
      <CardHead title="Same prompts" />
      <div className="card-body stack">
        {!two ? (
          <p className="muted">Choose a second model to ask both the same prompts.</p>
        ) : (
          <form
            className="stack"
            onSubmit={(event) => {
              event.preventDefault();
              if (lines.length && !busy) start.mutate();
            }}
          >
            <label className="field">
              <span className="label">Prompts, one per line</span>
              <textarea
                className="input"
                aria-label="Prompts, one per line"
                rows={4}
                value={prompts}
                onChange={(event) => setPrompts(event.target.value)}
              />
              <span className="hint">
                Both models get the same settings and the same seed, so the only difference is the
                model.
              </span>
            </label>
            <div className="dataset-form">
              <NumberInput
                label="Temperature"
                value={temperature}
                onChange={setTemperature}
                step={0.1}
              />
              <NumberInput label="Top-k" value={topK} onChange={setTopK} />
              <NumberInput
                label="Answer length (word pieces)"
                value={length}
                onChange={setLength}
              />
              <NumberInput label="Seed" value={seed} onChange={setSeed} />
            </div>
            {lines.length > 20 ? (
              <Notice tone="warn">Keep it to 20 prompts at a time.</Notice>
            ) : null}
            {start.error ? <Notice tone="bad">{start.error.message}</Notice> : null}
            <JobStatus job={job.data} />
            <div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={!lines.length || lines.length > 20 || busy}
              >
                {busy ? 'Asking…' : 'Compare answers'}
              </button>
            </div>
          </form>
        )}
        {runs.map((run) => (
          <PromptAnswers key={run.job_id} run={run} />
        ))}
      </div>
    </Card>
  );
}

function NumberInput({
  label,
  value,
  onChange,
  step = 1,
}: {
  label: string;
  value: number;
  onChange: (next: number) => void;
  step?: number;
}) {
  return (
    <label className="field">
      <span className="label">{label}</span>
      <input
        type="number"
        className="input"
        aria-label={label}
        step={step}
        min={0}
        value={Number.isFinite(value) ? value : ''}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

export function PromptAnswers({ run }: { run: PromptRun }) {
  const settings = run.settings as {
    temperature?: number;
    top_k?: number;
    max_new_tokens?: number;
    seed?: number;
  };
  return (
    <div className="stack">
      <p className="muted" style={{ margin: 0 }}>
        Temperature {settings.temperature}, top-k {settings.top_k}, up to {settings.max_new_tokens}{' '}
        word pieces, seed {settings.seed}
        {run.finished_at ? `, ${relativeDate(run.finished_at)}` : ''}.
      </p>
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              <th>Prompt</th>
              {run.model_names.map((name) => (
                <th key={name}>{name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {run.rows.map((row, index) => (
              <tr key={index}>
                <td>{row.prompt}</td>
                {row.answers.map((answer, side) => (
                  <td key={side} style={{ whiteSpace: 'pre-wrap' }}>
                    {answer || <span className="muted">(nothing)</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

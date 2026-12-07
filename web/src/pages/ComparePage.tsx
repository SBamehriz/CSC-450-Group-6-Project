import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Fragment, useState } from 'react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';

import {
  api,
  type BenchmarkPlan,
  type BenchmarkScore,
  type Comparison,
  type CompareModel,
  type Job,
  type Model,
  type PromptRun,
} from '../api/client';
import JobStatus, { useJob } from '../components/JobStatus';
import { Card, CardHead, ConfirmButton, Empty, ErrorBox, Notice } from '../components/ui';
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

const TABS = [
  { path: '/compare', label: 'Overview' },
  { path: '/compare/benchmarks', label: 'Benchmarks' },
  { path: '/compare/answers', label: 'Answers' },
];

function useBusyJobs(type: string): Job[] {
  const found = useQuery({
    queryKey: ['jobs', 'busy', type],
    queryFn: () => api.jobsOfType(type),
  });
  return (found.data?.items ?? []).filter(jobBusy);
}

const jobModel = (job: Job) => (job.payload as { model_id?: string }).model_id;

type Jobs = Partial<Record<string, string>>;

type Picks = {
  picked: string[] | null;
  typed: string | null;
  shots: string;
  asChat: boolean;
  marker: string;
  extra: string[];
  target: string;
};
const NO_PICKS: Picks = {
  picked: null,
  typed: null,
  shots: '',
  asChat: false,
  marker: '',
  extra: [],
  target: 'both',
};

export default function ComparePage() {
  const { pathname, search } = useLocation();
  const tab = TABS.find((t) => t.path === pathname) ?? TABS[0];
  return (
    <>
      <div className="page-intro">
        <h1 className="h1">Compare</h1>
      </div>
      <nav className="tabs" aria-label="Compare">
        {TABS.map((t) => (
          <Link
            key={t.path}
            to={{ pathname: t.path, search }}
            className={t === tab ? 'active' : undefined}
            aria-current={t === tab ? 'page' : undefined}
          >
            {t.label}
          </Link>
        ))}
      </nav>
      <TwoModels show={tab.label} />
    </>
  );
}

function TwoModels({ show }: { show: string }) {
  const models = useQuery({ queryKey: ['models', 'all'], queryFn: api.listAllModels });
  const [params, setParams] = useSearchParams();
  const first = params.get('model') ?? '';
  const second = params.get('with') === first ? '' : (params.get('with') ?? '');
  const pick = (key: string, id: string) => {
    const next = new URLSearchParams(params);
    if (id) next.set(key, id);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const [started, setStarted] = useState<Jobs>({});
  const [picks, setPicks] = useState(NO_PICKS);
  const chosen = [first, second].filter(Boolean);
  const going = useBusyJobs('benchmark');
  const jobs: Jobs = { ...started };
  for (const id of chosen) jobs[id] ??= going.find((job) => jobModel(job) === id)?.id;
  const compared = useQuery({
    queryKey: ['compare', chosen],
    queryFn: () => api.compare(chosen),
    enabled: chosen.length > 0,
  });
  const list = models.data?.items ?? [];
  const out = compared.data;

  return (
    <>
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
              <ModelSelect
                label="First model"
                models={list}
                value={first}
                onChange={(id) => pick('model', id)}
              />
              <ModelSelect
                label="Second model"
                models={list.filter((m) => m.id !== first)}
                value={second}
                onChange={(id) => pick('with', id)}
                optional
              />
            </div>
          )}
        </div>
      </Card>

      {compared.error ? (
        <ErrorBox message={compared.error.message} onRetry={() => void compared.refetch()} />
      ) : out ? (
        show === 'Benchmarks' ? (
          <>
            <Benchmarks
              models={out.models}
              jobs={jobs}
              onStarted={(modelId, jobId) => setStarted((old) => ({ ...old, [modelId]: jobId }))}
              picks={picks}
              onPicks={(change) => setPicks((old) => ({ ...old, ...change }))}
            />
            {out.models.length === 2 ? <QuestionPairs models={out.models} /> : null}
          </>
        ) : show === 'Answers' ? (
          <PromptsCard models={out.models} runs={out.prompt_runs} />
        ) : (
          <>
            <SideBySide out={out} />
            <SameText out={out} />
          </>
        )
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

// bits per byte: the button and its result sit in one card
function SameText({ out }: { out: Comparison }) {
  const models = out.models;
  const queryClient = useQueryClient();
  const texts = useQuery({ queryKey: ['datasets'], queryFn: api.listDatasets });
  const ready = (texts.data?.items ?? []).filter((d) => d.status === 'ready');
  const [picked, setPicked] = useState('');
  const text =
    ready.find((d) => d.id === picked) ?? ready.find((d) => d.id === models[0].text_id) ?? ready[0];
  const [started, setStarted] = useState<string[] | null>(null);
  const going = useBusyJobs('eval');
  const jobIds =
    started ?? models.flatMap((m) => going.find((job) => jobModel(job) === m.id)?.id ?? []);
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
    onSuccess: setStarted,
  });
  const busy = start.isPending || jobBusy(first.data) || jobBusy(second.data);
  return (
    <Card>
      <CardHead title="Bits per byte" />
      {text ? (
        <form
          className="card-body stack"
          onSubmit={(event) => {
            event.preventDefault();
            if (!busy) start.mutate();
          }}
        >
          <div className="dataset-form">
            <label className="field">
              <span className="label">Text to measure on</span>
              <select
                className="input"
                aria-label="Text to measure on"
                value={text.id}
                onChange={(event) => setPicked(event.target.value)}
              >
                {ready.map((d) => (
                  <option key={d.id} value={d.id}>
                    {typeof d.config.bucket_name === 'string' ? d.config.bucket_name : d.name}{' '}
                    (saved {relativeDate(d.created_at)})
                  </option>
                ))}
              </select>
              <span className="hint">
                About the first 1 MB of its held-out text. Lower is better.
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
      ) : null}
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              {models.map((m) => (
                <th key={m.id} scope="col">
                  {m.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              {models.map((m) => (
                <td key={m.id}>
                  {m.bits_per_byte === null ? (
                    <span className="muted">{NOT_YET}</span>
                  ) : (
                    <>
                      <strong>{m.bits_per_byte.toFixed(3)}</strong>
                      {m.bits_on ? <span className="muted"> on {m.bits_on}</span> : null}
                    </>
                  )}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      {out.bits_same_text === false ? (
        <div className="card-body">
          <Notice tone="warn">
            These two were measured on different text. Measure both on the same text.
          </Notice>
        </div>
      ) : null}
    </Card>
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
      {out.loss_same_text === false ? (
        <div className="card-body">
          <Notice tone="warn">
            These two losses were measured on different text, so they do not say which model is
            better. Compare their bits per byte instead.
          </Notice>
        </div>
      ) : null}
    </Card>
  );
}

type Benchmark = BenchmarkPlan['allowed'][number];

const QUICK_LIMIT = 200;

// the question limit counts for each part of a benchmark
function asked(b: Benchmark, limit: number | null): number {
  return limit ? Math.min(b.questions, limit * b.parts) : b.questions;
}

// one card for one model or two: the same picks run on each
function Benchmarks({
  models,
  jobs,
  onStarted,
  picks,
  onPicks,
}: {
  models: CompareModel[];
  jobs: Jobs;
  onStarted: (modelId: string, jobId: string) => void;
  picks: Picks;
  onPicks: (change: Partial<Picks>) => void;
}) {
  const queryClient = useQueryClient();
  const one = models[0];
  const two: CompareModel | undefined = models[1];
  const planOne = useQuery({
    queryKey: ['benchmarkPlan', one.id],
    queryFn: () => api.benchmarkPlan(one.id),
  });
  const planTwo = useQuery({
    queryKey: ['benchmarkPlan', two?.id],
    queryFn: () => api.benchmarkPlan((two as CompareModel).id),
    enabled: Boolean(two),
  });
  const planOf = (m: CompareModel) => (m.id === one.id ? planOne.data : planTwo.data);
  const { picked, typed, shots, asChat, marker, extra, target } = picks;
  const setPicked = (next: string[]) => onPicks({ picked: next });
  const setTyped = (next: string) => onPicks({ typed: next });
  const setShots = (next: string) => onPicks({ shots: next });
  const setAsChat = (next: boolean) => onPicks({ asChat: next });
  const setMarker = (next: string) => onPicks({ marker: next });
  const setExtra = (next: string[]) => onPicks({ extra: next });
  const setTarget = (next: string) => onPicks({ target: next });
  const only = two ? models.find((m) => m.id === target) : undefined;
  const on = only ? [only] : models;
  const everyModel = useQuery({ queryKey: ['models', 'all'], queryFn: api.listAllModels });
  const done = () => {
    void queryClient.invalidateQueries({ queryKey: ['compare'] });
    void queryClient.invalidateQueries({ queryKey: ['benchmarkPlan'] });
  };
  const jobOne = useJob(jobs[one.id] ?? null, done);
  const jobTwo = useJob((two && jobs[two.id]) ?? null, done);
  const jobOf = (m: CompareModel) => (m.id === one.id ? jobOne.data : jobTwo.data);
  const allowedOf = (m: CompareModel) => planOf(m)?.allowed ?? [];
  const refusedOf = (m: CompareModel) => planOf(m)?.refused ?? [];
  // what any model in this run can take, each benchmark once
  const allowed = on
    .flatMap(allowedOf)
    .filter((b, at, list) => list.findIndex((other) => other.task === b.task) === at);
  const quick = allowed.filter((b) => b.quick).map((b) => b.task);
  const ticked = new Set(picked ?? (quick.length ? quick : allowed.map((b) => b.task)));
  const limit = typed ?? (quick.length ? String(QUICK_LIMIT) : '');
  const chosen = allowed.filter((b) => ticked.has(b.task));
  const extraOn = extra.filter((task) => ticked.has(task));
  const count = chosen.length + extraOn.length;
  const everything = [...allowed.map((b) => b.task), ...extra];
  const scoredBy = (m: CompareModel) => new Set(m.benchmark?.scores.map((score) => score.task));
  const lacks = (m: CompareModel, task: string) =>
    allowedOf(m).some((b) => b.task === task) && !scoredBy(m).has(task);
  const unscored = on.some((m) => scoredBy(m).size)
    ? allowed.filter((b) => on.some((m) => lacks(m, b.task))).map((b) => b.task)
    : [];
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
    const turnOff = all(tasks);
    for (const task of tasks) {
      if (turnOff) next.delete(task);
      else next.add(task);
    }
    setPicked([...next]);
  };
  const cap = limit ? Number(limit) : null;
  const questions = chosen.reduce((sum, b) => sum + asked(b, cap), 0);
  // a choice question is scored once per choice
  const passes = chosen.reduce((sum, b) => sum + asked(b, cap) * b.cost, 0);
  const paces = on.map((m) => planOf(m)?.seconds_per_pass ?? null);
  const perPass = paces.includes(null) ? null : paces.reduce<number>((sum, p) => sum + (p ?? 0), 0);
  const unknown = extraOn.length ? `, plus ${extraOn.length} of unknown size` : '';
  const each = on.length > 1 ? ', for each model' : '';
  const sizeText = `About ${questions.toLocaleString()} questions${unknown}${each}.`;
  const timeText =
    perPass !== null
      ? `It takes about ${duration(passes * perPass)}${on.length > 1 ? ' for both' : ''}.`
      : 'Run once to see how long it takes.';
  const quickOn = count === quick.length && all(quick);
  const resumeOn = count === unscored.length && all(unscored);
  const chatOk = on.every((m) => planOf(m)?.chat);
  // an exam with a marking guide is marked by another model, and a small one cannot do it
  const needsMarker = chosen.some((b) => b.judged);
  const markers = (everyModel.data?.items ?? []).filter((m) => m.param_count >= 900_000_000);
  // each model gets what it can take, and with Not scored yet only what it lacks
  const tasksFor = (m: CompareModel) => [
    ...chosen
      .filter((b) => allowedOf(m).some((own) => own.task === b.task))
      .filter((b) => !resumeOn || lacks(m, b.task))
      .map((b) => b.task),
    ...extraOn,
  ];
  const start = useMutation({
    mutationFn: async (fetchOnly: boolean) => {
      // the questions are the same for every model, so one of them gets them
      for (const m of fetchOnly ? on.slice(0, 1) : on) {
        const tasks = tasksFor(m);
        if (!tasks.length) continue;
        const started = await api.startBenchmark({
          model_id: m.id,
          tasks,
          limit: cap,
          device: 'auto',
          fewshot: shots === '' ? null : Number(shots),
          chat: asChat && chatOk,
          fetch_only: fetchOnly,
          marker_id: needsMarker && marker ? marker : null,
        });
        onStarted(m.id, started.id);
      }
    },
  });
  const busy = start.isPending || on.some((m) => jobBusy(jobOf(m)));
  const onWhom = !two ? '' : only ? ` on ${only.name}` : ' on both';
  const tasksOf = (m: CompareModel) =>
    refusedOf(m)
      .map((row) => row.task)
      .join();
  const sameRefused = two !== undefined && tasksOf(one) === tasksOf(two);
  const named = (m: CompareModel) => (two ? `: ${m.name}` : '');

  return (
    <Card>
      <CardHead title="Benchmarks" />
      <div className="card-body stack">
        {[planOne, planTwo].map((plan, at) =>
          plan.error ? (
            <ErrorBox key={at} message={plan.error.message} onRetry={() => void plan.refetch()} />
          ) : null,
        )}
        {allowed.length ? (
          <form
            className="stack"
            onSubmit={(event) => {
              event.preventDefault();
              if (count && !busy) start.mutate(false);
            }}
          >
            {two ? (
              <div className="field">
                <span className="label">Run on</span>
                <div className="seg" role="group" aria-label="Run on">
                  <button
                    type="button"
                    className={only ? undefined : 'on'}
                    aria-pressed={!only}
                    onClick={() => setTarget('both')}
                  >
                    Both
                  </button>
                  {models.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      className={only === m ? 'on' : undefined}
                      aria-pressed={only === m}
                      onClick={() => setTarget(m.id)}
                    >
                      {m.name}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}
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
            </div>
            {chatOk ? (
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
            <div>
              <button type="submit" className="btn btn-primary" disabled={!count || busy}>
                {busy ? 'Answering…' : `Run ${plural(count, 'benchmark')}${onWhom}`}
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
            {count ? (
              <p className="hint">
                {chosen.length ? `${sizeText} ${timeText}` : 'Size not known.'}
              </p>
            ) : null}
          </form>
        ) : null}
        {start.error ? <Notice tone="bad">{start.error.message}</Notice> : null}
        {models.map((m) => {
          const job = jobOf(m);
          return job && job.status !== 'completed' ? (
            <div key={m.id} className="stack">
              {two ? <span className="label">{m.name}</span> : null}
              <JobStatus job={job} />
              <StopJob job={job} />
            </div>
          ) : null;
        })}
        {models.some((m) => m.benchmark) ? (
          <Scores models={models} />
        ) : allowed.length ? (
          <p className="muted">No benchmark results yet.</p>
        ) : null}
        {models.map((m) => (
          <Fragment key={m.id}>
            {m.benchmark?.stopped ? (
              <p className="hint">
                {two ? `${m.name}: ` : ''}Stopped early. The scores so far are kept.
              </p>
            ) : null}
            {m.benchmark?.failed.length ? (
              <details className="disclosure" open>
                <summary>
                  No score{named(m)} <span className="muted">({m.benchmark.failed.length})</span>
                </summary>
                <ul>
                  {m.benchmark.failed.map((row) => (
                    <li key={row.task}>
                      <strong>{row.name}</strong>: {row.reason}
                    </li>
                  ))}
                </ul>
              </details>
            ) : null}
            {m.benchmark?.runs?.length ? <Runs model={m} named={named(m)} /> : null}
          </Fragment>
        ))}
        {models.some((m) => m.source === 'hub') ? (
          <p className="hint">
            An imported model may have seen these public questions in its training. A model trained
            here has not.
          </p>
        ) : null}
        {(sameRefused ? [one] : models).map((m) =>
          refusedOf(m).length ? (
            <details key={m.id} className="disclosure" open={!allowedOf(m).length}>
              <summary>
                Not run on this size{sameRefused ? '' : named(m)}{' '}
                <span className="muted">({refusedOf(m).length})</span>
              </summary>
              <ul>
                {refusedOf(m).map((row) => (
                  <li key={row.task}>
                    <strong>{row.name}</strong>: {row.reason}
                  </li>
                ))}
              </ul>
            </details>
          ) : null,
        )}
      </div>
    </Card>
  );
}

// every run of one model, so a test run can be taken out again
function Runs({ model, named }: { model: CompareModel; named: string }) {
  const queryClient = useQueryClient();
  const remove = useMutation({
    mutationFn: (jobId: string) => api.deleteBenchmarkRun(jobId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['compare'] });
      void queryClient.invalidateQueries({ queryKey: ['benchmarkPlan'] });
      void queryClient.invalidateQueries({ queryKey: ['evalResults'] });
    },
  });
  const runs = model.benchmark?.runs ?? [];
  return (
    <details className="disclosure">
      <summary>
        Runs{named} <span className="muted">({runs.length})</span>
      </summary>
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              <th>When</th>
              <th className="num">Benchmarks</th>
              <th>Questions</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run) => (
              <tr key={run.job_id}>
                <td>{run.finished_at ? relativeDate(run.finished_at) : 'Not known'}</td>
                <td className="num">{run.benchmarks}</td>
                <td>{run.limit ? `First ${run.limit.toLocaleString()}` : 'All'}</td>
                <td>
                  <ConfirmButton
                    label="Delete"
                    confirmLabel="Delete run"
                    disabled={remove.isPending}
                    onConfirm={() => remove.mutate(run.job_id)}
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {remove.error ? <Notice tone="bad">{remove.error.message}</Notice> : null}
    </details>
  );
}

const sized = (score: BenchmarkScore) =>
  `${score.questions?.toLocaleString() ?? 'Not known'}${score.limit ? ' (quick look)' : ''}`;

// one row for each benchmark, one column for each model
function Scores({ models }: { models: CompareModel[] }) {
  const two = models.length > 1;
  const [looking, setLooking] = useState<string | null>(null);
  const rows: BenchmarkScore[] = [];
  for (const m of models)
    for (const score of m.benchmark?.scores ?? [])
      if (!rows.some((row) => row.task === score.task)) rows.push(score);
  const scoreOf = (m: CompareModel, task: string) =>
    m.benchmark?.scores.find((score) => score.task === task);
  const key = (m: CompareModel, task: string) => `${m.id} ${task}`;
  const open = models.flatMap((m) =>
    (m.benchmark?.scores ?? [])
      .filter(hasAnswers)
      .filter((score) => key(m, score.task) === looking)
      .map((score) => ({ m, score })),
  )[0] as { m: CompareModel; score: BenchmarkScore & { job_id: string } } | undefined;
  const when = two ? null : models[0].benchmark?.finished_at;
  return (
    <>
      <div className="scroll-x">
        <table className="table">
          <thead>
            <tr>
              <th>Benchmark</th>
              {models.map((m) => (
                <th key={m.id}>{two ? m.name : 'Score'}</th>
              ))}
              <th className="num">Chance</th>
              <th className="num">Questions</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const found = models.map((m) => scoreOf(m, row.task));
              const sizes = [...new Set(found.flatMap((score) => (score ? [sized(score)] : [])))];
              return (
                <tr key={row.task}>
                  <td>
                    {row.name}
                    {row.note ? <span className="muted"> ({row.note})</span> : null}
                  </td>
                  {models.map((m, at) => {
                    const score = found[at];
                    if (!score)
                      return (
                        <td key={m.id}>
                          <span className="muted">Not run yet</span>
                        </td>
                      );
                    const spot = key(m, score.task);
                    return (
                      <td key={m.id}>
                        <strong>
                          {score.metric === 'bits_per_byte'
                            ? `${score.score.toFixed(3)} bits per byte`
                            : percent(score.score)}
                        </strong>
                        {score.low !== null && score.high !== null ? (
                          <span className="muted">
                            {' '}
                            {percent(score.low)} to {percent(score.high)}
                          </span>
                        ) : null}
                        {hasAnswers(score) ? (
                          <>
                            {' '}
                            <button
                              type="button"
                              className="btn-link"
                              aria-label={`Answers for ${score.name}${two ? `, ${m.name}` : ''}`}
                              aria-expanded={looking === spot}
                              onClick={() => setLooking(looking === spot ? null : spot)}
                            >
                              Answers
                            </button>
                          </>
                        ) : null}
                      </td>
                    );
                  })}
                  <td className="num">{row.chance !== null ? percent(row.chance, 0) : 'None'}</td>
                  <td className="num">{sizes.join(' / ')}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="hint" style={{ margin: 0 }}>
        A score whose interval reaches down to chance is not better than guessing.
        {rows.some((row) => row.metric === 'bits_per_byte')
          ? ' For bits per byte, lower is better.'
          : ''}
        {when ? ` Measured ${relativeDate(when)}.` : ''}
      </p>
      <div>
        {models.map((m) =>
          m.benchmark ? (
            <Fragment key={m.id}>
              <a className="btn btn-sm" href={api.benchmarkExportUrl(m.id)} download>
                {two ? `Scores of ${m.name} (CSV)` : 'Download scores (CSV)'}
              </a>{' '}
            </Fragment>
          ) : null,
        )}
      </div>
      {open ? (
        <>
          {two ? <span className="label">{open.m.name}</span> : null}
          <AnswersPanel key={`${open.score.job_id} ${open.score.task}`} score={open.score} />
        </>
      ) : null}
    </>
  );
}

// the server takes this many prompts in one go
const MOST_PROMPTS = 20;

function PromptsCard({ models, runs }: { models: CompareModel[]; runs: PromptRun[] }) {
  const queryClient = useQueryClient();
  const [prompts, setPrompts] = useState('');
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(40);
  const [length, setLength] = useState(64);
  const [seed, setSeed] = useState(0);
  const [started, setStarted] = useState<string | null>(null);
  const two = models.length === 2;
  // one that was started before you left
  const going = useBusyJobs('prompt_compare').find((job) => {
    const asked = (job.payload as { model_ids?: string[] }).model_ids ?? [];
    return two && models.every((m) => asked.includes(m.id));
  });
  const job = useJob(started ?? going?.id ?? null, () => {
    void queryClient.invalidateQueries({ queryKey: ['compare'] });
  });
  const lines = prompts
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  const saved = useQuery({ queryKey: ['promptSets'], queryFn: api.listPromptSets });
  const sets = saved.data ?? [];
  const [setId, setSetId] = useState('');
  const [name, setName] = useState('');
  const current = sets.find((one) => one.id === setId);
  const refreshSets = () => void queryClient.invalidateQueries({ queryKey: ['promptSets'] });
  const pickSet = (id: string) => {
    setSetId(id);
    const picked = sets.find((one) => one.id === id);
    // one prompt per line here, so a prompt's own line breaks become spaces
    if (picked)
      setPrompts(
        picked.prompts
          .slice(0, MOST_PROMPTS)
          .map((prompt) => prompt.replace(/\s*\n\s*/g, ' '))
          .join('\n'),
      );
  };
  // with no new name, saving writes over the set you picked
  const fresh = name.trim() && name.trim() !== current?.name;
  const save = useMutation({
    mutationFn: () =>
      current && !fresh
        ? api.updatePromptSet(current.id, { prompts: lines })
        : api.createPromptSet({ name: name.trim(), description: '', prompts: lines }),
    onSuccess: (made) => {
      setSetId(made.id);
      setName('');
      refreshSets();
    },
  });
  const remove = useMutation({
    mutationFn: () => api.deletePromptSet(setId),
    onSuccess: () => {
      setSetId('');
      refreshSets();
    },
  });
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
    onSuccess: (made) => setStarted(made.id),
  });
  const busy = start.isPending || jobBusy(job.data);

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
            {sets.length ? (
              <label className="field">
                <span className="label">Saved prompts</span>
                <select
                  className="input"
                  aria-label="Saved prompts"
                  value={setId}
                  onChange={(event) => pickSet(event.target.value)}
                >
                  <option value="">Type your own</option>
                  {sets.map((one) => (
                    <option key={one.id} value={one.id}>
                      {one.name} ({plural(one.prompt_count, 'prompt')})
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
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
            <details className="disclosure">
              <summary>Save these prompts</summary>
              <div className="dataset-form">
                <label className="field">
                  <span className="label">Name</span>
                  <input
                    className="input"
                    aria-label="Name for these prompts"
                    maxLength={64}
                    placeholder={current?.name}
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                  />
                </label>
                <div>
                  <button
                    type="button"
                    className="btn"
                    disabled={!lines.length || !(current || fresh) || save.isPending}
                    onClick={() => save.mutate()}
                  >
                    {current && !fresh ? `Save over ${current.name}` : 'Save'}
                  </button>{' '}
                  {current ? (
                    <button
                      type="button"
                      className="btn"
                      disabled={remove.isPending}
                      onClick={() => remove.mutate()}
                    >
                      Delete {current.name}
                    </button>
                  ) : null}
                </div>
              </div>
              {save.error ? <Notice tone="bad">{save.error.message}</Notice> : null}
              {remove.error ? <Notice tone="bad">{remove.error.message}</Notice> : null}
            </details>
            {lines.length > MOST_PROMPTS ? (
              <Notice tone="warn">Keep it to {MOST_PROMPTS} prompts at a time.</Notice>
            ) : null}
            {start.error ? <Notice tone="bad">{start.error.message}</Notice> : null}
            <JobStatus job={job.data} />
            <div>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={!lines.length || lines.length > MOST_PROMPTS || busy}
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

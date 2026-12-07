// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

import {
  api,
  ApiError,
  type BenchmarkAnswers,
  type BenchmarkPlan,
  type BenchmarkResult,
  type BenchmarkScore,
  type BpbEvaluation,
  type CompareModel,
  type Dataset,
  type Job,
  type Model,
  type PromptSet,
} from '../api/client';
import { open } from '../test-utils';
import ComparePage from './ComparePage';

const model = (id: string, source = 'forge'): Model => ({
  id,
  name: `${id} model`,
  description: '',
  preset: null,
  n_layer: 12,
  d_model: 768,
  n_head: 12,
  ctx_len: 1024,
  vocab_size: 50257,
  dropout: 0,
  param_count: 150_000_000,
  config: {},
  tokenizer_id: null,
  source,
  chat: false,
  ready: true,
  created_at: '2026-10-22T00:00:00Z',
});

const side = (id: string, change: Partial<CompareModel> = {}): CompareModel => ({
  id,
  name: `${id} model`,
  source: 'forge',
  parameters: 150_000_000,
  vocab_size: 50257,
  ctx_len: 1024,
  license: null,
  tokens_seen: 2_000_000,
  tokens_before: null,
  base_name: null,
  best_val_loss: 3.21,
  loss_on: null,
  text_id: null,
  bits_per_byte: null,
  bits_on: null,
  benchmark: null,
  ...change,
});

beforeEach(() => {
  vi.spyOn(api, 'listAllModels').mockResolvedValue({
    items: [model('ours'), model('theirs', 'hub')],
    total: 2,
  });
  vi.spyOn(api, 'listDatasets').mockResolvedValue({ items: [], total: 0 });
  vi.spyOn(api, 'benchmarkPlan').mockResolvedValue(plan());
  vi.spyOn(api, 'jobsOfType').mockResolvedValue({ items: [], total: 0 });
  vi.spyOn(api, 'listPromptSets').mockResolvedValue([]);
});

const plan = (seconds: number | null = null, chat = false): BenchmarkPlan => ({
  parameters: 150_000_000,
  allowed: [
    {
      task: 'hellaswag',
      name: 'HellaSwag',
      chance: 0.25,
      group: 'Common sense',
      questions: 10_042,
      parts: 1,
      quick: true,
      locked: false,
      cost: 4,
      judged: false,
    },
    {
      task: 'piqa',
      name: 'PIQA',
      chance: 0.5,
      group: 'Common sense',
      questions: 1_838,
      parts: 1,
      quick: false,
      locked: true,
      cost: 2,
      judged: false,
    },
    {
      task: 'arc_easy',
      name: 'ARC Easy',
      chance: 0.25,
      group: 'Reading and logic',
      questions: 2_376,
      parts: 1,
      quick: true,
      locked: false,
      cost: 4,
      judged: false,
    },
  ],
  refused: [
    {
      task: 'mmlu',
      name: 'MMLU',
      reason: 'MMLU needs a model of at least about 1 billion parameters.',
    },
  ],
  seconds_per_pass: seconds,
  chat,
});

const job = (status: string): Job => ({
  id: 'job-5',
  job_type: 'benchmark',
  status,
  payload: {},
  progress: {},
  error: null,
  attempts: 0,
  cancel_requested: false,
  result: {},
  started_at: null,
  completed_at: null,
  created_at: '2026-11-01T00:00:00Z',
});

function showOne(change: Partial<CompareModel> = {}) {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [side('ours', change)],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/benchmarks?model=ours');
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it('shows each score with its interval and the chance level', async () => {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', {
        benchmark: {
          job_id: 'job-1',
          finished_at: null,
          checkpoint_id: null,
          limit: 200,
          harness_version: 'lm-eval 0.4.13',
          scores: [
            {
              task: 'hellaswag',
              name: 'HellaSwag',
              metric: 'acc_norm',
              score: 0.31,
              low: 0.29,
              high: 0.33,
              chance: 0.25,
              questions: 200,
              limit: 200,
            },
          ],
          refused: [],
          failed: [],
          stopped: false,
          runs: [],
        },
      }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/benchmarks');
  fireEvent.change(await screen.findByLabelText('First model'), { target: { value: 'ours' } });
  const row = (await screen.findByRole('cell', { name: 'HellaSwag' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('31.0%')).toBeTruthy();
  expect(cells.getByText('29.0% to 33.0%')).toBeTruthy();
  expect(cells.getByText('25%')).toBeTruthy();
  expect(cells.getByText('200 (quick look)')).toBeTruthy();
  expect(await screen.findByText(/MMLU needs a model of at least about 1 billion/)).toBeTruthy();
  cleanup();
  open(<ComparePage />, '/compare?model=ours');
  expect(await screen.findByText('Not measured yet')).toBeTruthy();
  expect(screen.getByText('3.210')).toBeTruthy();
  expect(screen.queryByRole('cell', { name: 'HellaSwag' })).toBeNull();
});

it('shows two models answering the same prompts side by side', async () => {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [side('ours'), side('theirs', { source: 'hub', license: 'mit', tokens_seen: null })],
    prompt_runs: [
      {
        job_id: 'job-2',
        finished_at: null,
        settings: { temperature: 0.8, top_k: 40, max_new_tokens: 16, seed: 3 },
        model_names: ['ours model', 'theirs model'],
        rows: [{ prompt: 'The river', answers: ['runs past the mill', 'is very wide'] }],
      },
    ],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />);
  fireEvent.change(await screen.findByLabelText('First model'), { target: { value: 'ours' } });
  fireEvent.change(screen.getByLabelText('Second model'), { target: { value: 'theirs' } });
  expect(await screen.findByRole('cell', { name: 'mit' })).toBeTruthy();
  expect(screen.queryByRole('cell', { name: 'The river' })).toBeNull();
  cleanup();
  open(<ComparePage />, '/compare/answers?model=ours&with=theirs');
  const row = (await screen.findByRole('cell', { name: 'The river' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('runs past the mill')).toBeTruthy();
  expect(cells.getByText('is very wide')).toBeTruthy();
  expect(screen.getByText(/Temperature 0.8, top-k 40, up to 16 word pieces, seed 3/)).toBeTruthy();

  const ask = vi.spyOn(api, 'comparePrompts').mockResolvedValue({
    id: 'job-3',
    job_type: 'prompt_compare',
    status: 'pending',
    payload: {},
    progress: {},
    error: null,
    attempts: 0,
    cancel_requested: false,
    result: {},
    started_at: null,
    completed_at: null,
    created_at: '2026-11-01T00:00:00Z',
  });
  vi.spyOn(api, 'getJob').mockResolvedValue({
    id: 'job-3',
    job_type: 'prompt_compare',
    status: 'running',
    payload: {},
    progress: { completed: 1, total: 4, message: 'ours model: prompt 1 of 2' },
    error: null,
    attempts: 1,
    cancel_requested: false,
    result: {},
    started_at: null,
    completed_at: null,
    created_at: '2026-11-01T00:00:00Z',
  });
  fireEvent.change(screen.getByLabelText('Prompts, one per line'), {
    target: { value: 'Hello\n\nOnce upon a time' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Compare answers' }));
  expect(await screen.findByText('ours model: prompt 1 of 2')).toBeTruthy();
  expect(ask).toHaveBeenCalledWith(
    expect.objectContaining({
      model_ids: ['ours', 'theirs'],
      prompts: ['Hello', 'Once upon a time'],
      seed: 0,
    }),
  );
});

it('counts what a fine-tune read through its base, and measures both on one text', async () => {
  const text = {
    id: 'text-1',
    name: 'Talks text',
    status: 'ready',
    config: { bucket_name: 'Talks' },
  };
  vi.spyOn(api, 'listDatasets').mockResolvedValue({
    items: [{ ...text, created_at: '2026-11-01T00:00:00Z' } as unknown as Dataset],
    total: 1,
  });
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', {
        tokens_seen: 1_400_000_000,
        tokens_before: 17_300_000_000,
        base_name: 'theirs model',
        best_val_loss: 1.241,
        loss_on: 'Talks, answers only',
        text_id: 'text-1',
      }),
      side('theirs', { tokens_seen: 17_300_000_000, best_val_loss: 2.773, loss_on: 'Books' }),
    ],
    prompt_runs: [],
    loss_same_text: false,
    bits_same_text: null,
  });
  const measure = vi
    .spyOn(api, 'createBpbEvaluation')
    .mockResolvedValue({ job_id: 'job-9' } as BpbEvaluation);
  vi.spyOn(api, 'getJob').mockResolvedValue({
    id: 'job-9',
    job_type: 'eval',
    status: 'running',
    payload: {},
    progress: { completed: 1, total: 4, message: 'Scored document 1/4' },
    error: null,
    attempts: 1,
    cancel_requested: false,
    result: {},
    started_at: null,
    completed_at: null,
    created_at: '2026-11-01T00:00:00Z',
  } as Job);
  open(<ComparePage />, '/compare?model=ours&with=theirs');
  expect(await screen.findByText('18.7B (17.3B by theirs model, then 1.4B here)')).toBeTruthy();
  expect(screen.getByText('1.241 on Talks, answers only')).toBeTruthy();
  expect(screen.getByText('2.773 on Books')).toBeTruthy();
  expect(screen.getByText(/losses were measured on different text/)).toBeTruthy();
  fireEvent.click(await screen.findByRole('button', { name: 'Measure both' }));
  await waitFor(() => expect(measure).toHaveBeenCalledTimes(2));
  expect(measure).toHaveBeenLastCalledWith({
    model_id: 'theirs',
    model_source: 'native',
    dataset_id: 'text-1',
    sample_bytes: 1_000_000,
    device: 'auto',
  });
  expect((await screen.findAllByText('Scored document 1/4')).length).toBeGreaterThan(0);
});

it('keeps the picked models as you move between its tabs', async () => {
  vi.spyOn(api, 'listAllModels').mockResolvedValue({ items: [model('ours')], total: 1 });
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [side('ours')],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare?model=ours');
  expect(screen.getAllByRole('heading', { level: 1 }).map((h) => h.textContent)).toEqual([
    'Compare',
  ]);
  expect(screen.getAllByRole('link').map((link) => link.textContent)).toEqual([
    'Overview',
    'Benchmarks',
    'Answers',
  ]);
  expect(screen.getByRole('link', { name: 'Overview' }).getAttribute('aria-current')).toBe('page');
  expect(((await screen.findByLabelText('First model')) as HTMLSelectElement).value).toBe('ours');
  expect(screen.getByRole('link', { name: 'Benchmarks' }).getAttribute('href')).toBe(
    '/compare/benchmarks?model=ours',
  );
  expect(screen.getByRole('link', { name: 'Answers' }).getAttribute('href')).toBe(
    '/compare/answers?model=ours',
  );
});

it('ticks the quick look by default and runs only those, 200 questions each', async () => {
  const run = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('running'));
  showOne();
  const go = await screen.findByRole('button', { name: 'Run 2 benchmarks' });
  expect(screen.getByRole('button', { name: 'Quick look' }).getAttribute('aria-pressed')).toBe(
    'true',
  );
  expect((screen.getByLabelText('Questions per benchmark') as HTMLInputElement).value).toBe('200');
  expect((screen.getByRole('checkbox', { name: /PIQA/ }) as HTMLInputElement).checked).toBe(false);
  expect(screen.getByText('10,042 questions')).toBeTruthy();
  fireEvent.click(go);
  await waitFor(() =>
    expect(run).toHaveBeenCalledWith({
      model_id: 'ours',
      tasks: ['hellaswag', 'arc_easy'],
      limit: 200,
      device: 'auto',
      fewshot: null,
      chat: false,
      fetch_only: false,
      marker_id: null,
    }),
  );
});

it('sends the examples, the chat layout, and can only get the questions', async () => {
  vi.spyOn(api, 'benchmarkPlan').mockResolvedValue(plan(null, true));
  const run = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('running'));
  showOne();
  const get = await screen.findByRole('button', { name: 'Only get the questions' });
  expect(screen.getByText(/needs a Hugging Face sign-in/)).toBeTruthy();
  fireEvent.change(screen.getByLabelText('Solved examples shown first'), {
    target: { value: '5' },
  });
  fireEvent.click(screen.getByRole('checkbox', { name: 'Lay the questions out as a chat' }));
  fireEvent.click(get);
  await waitFor(() =>
    expect(run).toHaveBeenCalledWith(
      expect.objectContaining({ fewshot: 5, chat: true, fetch_only: true }),
    ),
  );
});

it('has no chat layout to offer a model that does not answer in turns', async () => {
  showOne();
  await screen.findByRole('button', { name: 'Only get the questions' });
  expect(screen.queryByRole('checkbox', { name: 'Lay the questions out as a chat' })).toBeNull();
});

it('a set button ticks its whole set, and again unticks it', async () => {
  showOne();
  const set = await screen.findByRole('button', { name: 'Common sense' });
  expect(set.getAttribute('aria-pressed')).toBe('false');
  fireEvent.click(set);
  expect(set.getAttribute('aria-pressed')).toBe('true');
  expect(screen.getByRole('button', { name: 'Run 3 benchmarks' })).toBeTruthy();
  expect(screen.getByText('(3 of 3)')).toBeTruthy();
  fireEvent.click(set);
  expect(screen.getByRole('button', { name: 'Run 1 benchmark' })).toBeTruthy();
  fireEvent.click(screen.getByRole('checkbox', { name: /ARC Easy/ }));
  expect(
    (screen.getByRole('button', { name: 'Run 0 benchmarks' }) as HTMLButtonElement).disabled,
  ).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Everything' }));
  expect(screen.getByRole('button', { name: 'Run 3 benchmarks' })).toBeTruthy();
});

it('says how long a run takes once one has been timed', async () => {
  showOne();
  expect(
    await screen.findByText('About 400 questions. Run once to see how long it takes.'),
  ).toBeTruthy();
  cleanup();
  // 200 questions of 4 choices each, twice, at half a second per choice
  vi.spyOn(api, 'benchmarkPlan').mockResolvedValue(plan(0.5));
  showOne();
  expect(await screen.findByText('About 400 questions. It takes about 13 min.')).toBeTruthy();
});

it('shows bits per byte as a plain number, not a percent', async () => {
  showOne({
    benchmark: {
      job_id: 'job-1',
      finished_at: null,
      checkpoint_id: null,
      limit: null,
      harness_version: 'lm-eval 0.4.13',
      scores: [
        {
          task: 'wikitext',
          name: 'WikiText',
          metric: 'bits_per_byte',
          score: 1.25,
          low: null,
          high: null,
          chance: null,
          questions: 62,
          limit: null,
        },
      ],
      refused: [],
      failed: [],
      stopped: false,
      runs: [],
    },
  });
  const row = (await screen.findByRole('cell', { name: 'WikiText' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('1.250 bits per byte')).toBeTruthy();
  expect(cells.getByText('None')).toBeTruthy();
  expect(cells.getByText('62')).toBeTruthy();
  expect((row as HTMLElement).textContent).not.toContain('%');
  // no right or wrong to look at for bits per byte
  expect(screen.queryByRole('button', { name: 'Answers for WikiText' })).toBeNull();
});

const score = (change: Partial<BenchmarkScore> = {}): BenchmarkScore => ({
  task: 'hellaswag',
  name: 'HellaSwag',
  metric: 'acc_norm',
  score: 0.31,
  low: 0.29,
  high: 0.33,
  chance: 0.25,
  questions: 200,
  limit: 200,
  job_id: 'job-1',
  ...change,
});

const result = (change: Partial<BenchmarkResult> = {}): BenchmarkResult => ({
  job_id: 'job-1',
  finished_at: null,
  checkpoint_id: null,
  limit: 200,
  harness_version: 'lm-eval 0.4.13',
  scores: [score()],
  refused: [],
  failed: [],
  stopped: false,
  runs: [],
  ...change,
});

const answer = (change: Partial<BenchmarkAnswers['rows'][number]> = {}) => ({
  part: 'hellaswag',
  id: 1,
  question: 'the man then',
  choices: ['sits down', 'runs off', 'jumps up'],
  picked: 0,
  written: null,
  target: '2',
  right: false,
  ...change,
});

const exam = {
  task: 'own_my_quiz',
  name: 'My quiz',
  kind: 'choices' as const,
  questions: 3,
  chance: 0.5,
  created_at: '2026-11-01T00:00:00Z',
};

it('adds your own exam, ticks it, and can delete it again', async () => {
  const withOwn = plan();
  withOwn.allowed.push({
    task: exam.task,
    name: exam.name,
    chance: 0.5,
    group: 'Your own',
    questions: 3,
    parts: 1,
    quick: false,
    locked: false,
    cost: 2,
    judged: false,
  });
  const plans = vi
    .spyOn(api, 'benchmarkPlan')
    .mockResolvedValueOnce(plan())
    .mockResolvedValue(withOwn);
  const add = vi.spyOn(api, 'addExam').mockResolvedValue(exam);
  const remove = vi.spyOn(api, 'deleteExam').mockResolvedValue(undefined);
  showOne();
  const file = new File(
    ['{"question": "Sky?", "choices": ["blue", "red"], "answer": 0}'],
    'q.jsonl',
  );
  fireEvent.change(await screen.findByLabelText('Exam name'), { target: { value: 'My quiz' } });
  fireEvent.change(screen.getByLabelText('Exam file'), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: 'Add' }));
  await waitFor(() => expect(add).toHaveBeenCalledWith('My quiz', file));
  const box = (await screen.findByRole('checkbox', { name: /My quiz/ })) as HTMLInputElement;
  expect(box.checked).toBe(true);
  expect(plans).toHaveBeenCalledTimes(2);
  expect(screen.getByRole('button', { name: 'Run 3 benchmarks' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Delete My quiz' }));
  await waitFor(() => expect(remove).toHaveBeenCalledWith('own_my_quiz'));
  await waitFor(() => expect(plans).toHaveBeenCalledTimes(3));
});

it('shows what is wrong with an exam file', async () => {
  vi.spyOn(api, 'addExam').mockRejectedValue(
    new ApiError(422, 'bad_exam', 'Line 2 has no answer.'),
  );
  showOne();
  fireEvent.change(await screen.findByLabelText('Exam name'), { target: { value: 'Quiz' } });
  fireEvent.change(screen.getByLabelText('Exam file'), {
    target: { files: [new File(['{}'], 'q.jsonl')] },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Add' }));
  expect(await screen.findByText('Line 2 has no answer.')).toBeTruthy();
});

it('offers to make the full list when it is not on this computer', async () => {
  const search = vi.spyOn(api, 'searchBenchmarks').mockResolvedValue({ ready: false, results: [] });
  const make = vi.spyOn(api, 'indexBenchmarks').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('completed'));
  showOne();
  fireEvent.change(await screen.findByLabelText('Find another benchmark'), {
    target: { value: 'gsm' },
  });
  expect(await screen.findByText('The full list is not on this computer yet.')).toBeTruthy();
  expect(search).toHaveBeenCalledWith('gsm');
  fireEvent.click(screen.getByRole('button', { name: 'Make the list (a few minutes, once)' }));
  await waitFor(() => expect(make).toHaveBeenCalled());
  await waitFor(() => expect(search).toHaveBeenCalledTimes(2));
});

it('adds a benchmark found in the full list and sends it with the rest', async () => {
  vi.spyOn(api, 'searchBenchmarks').mockResolvedValue({
    ready: true,
    results: [
      { task: 'gsm8k_cot', marking: 'written answer', runnable: true },
      { task: 'gsm_all', marking: null, runnable: false },
    ],
  });
  const run = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('running'));
  showOne();
  fireEvent.change(await screen.findByLabelText('Find another benchmark'), {
    target: { value: 'gsm' },
  });
  expect(await screen.findByText('gsm_all, made of several, pick one of them')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Add gsm8k_cot' }));
  const box = screen.getByRole('checkbox', { name: /gsm8k_cot/ }) as HTMLInputElement;
  expect(box.checked).toBe(true);
  expect(
    screen.getByText(
      'About 400 questions, plus 1 of unknown size. Run once to see how long it takes.',
    ),
  ).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Run 3 benchmarks' }));
  await waitFor(() =>
    expect(run).toHaveBeenCalledWith(
      expect.objectContaining({ tasks: ['hellaswag', 'arc_easy', 'gsm8k_cot'] }),
    ),
  );
});

it('ticks only the benchmarks with no score yet', async () => {
  showOne();
  await screen.findByRole('button', { name: 'Everything' });
  expect(screen.queryByRole('button', { name: 'Not scored yet' })).toBeNull();
  cleanup();
  showOne({ benchmark: result() });
  fireEvent.click(await screen.findByRole('button', { name: 'Not scored yet' }));
  const ticked = (name: RegExp) =>
    (screen.getByRole('checkbox', { name }) as HTMLInputElement).checked;
  expect(ticked(/HellaSwag/)).toBe(false);
  expect(ticked(/PIQA/)).toBe(true);
  expect(ticked(/ARC Easy/)).toBe(true);
  expect(screen.getByRole('button', { name: 'Run 2 benchmarks' })).toBeTruthy();
});

it('stops a running benchmark', async () => {
  vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('running'));
  const stop = vi
    .spyOn(api, 'changeJob')
    .mockResolvedValue({ ...job('running'), cancel_requested: true });
  showOne();
  fireEvent.click(await screen.findByRole('button', { name: 'Run 2 benchmarks' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Stop' }));
  await waitFor(() => expect(stop).toHaveBeenCalledWith('job-5', 'cancel'));
  expect(await screen.findByRole('button', { name: 'Stopping…' })).toBeTruthy();
});

it('says when a run stopped early and which benchmarks gave no score', async () => {
  showOne({
    benchmark: result({
      stopped: true,
      failed: [{ task: 'piqa', name: 'PIQA', reason: 'Its questions could not be downloaded.' }],
    }),
  });
  expect(await screen.findByText('Stopped early. The scores so far are kept.')).toBeTruthy();
  expect(screen.getByText('No score')).toBeTruthy();
  expect(screen.getByText(/Its questions could not be downloaded/)).toBeTruthy();
  expect(screen.getByRole('link', { name: 'Download scores (CSV)' }).getAttribute('href')).toBe(
    '/api/benchmarks/export?model_id=ours',
  );
});

const runs = [
  { job_id: 'job-2', finished_at: '2026-11-02T00:00:00Z', benchmarks: 1, limit: 40 },
  { job_id: 'job-1', finished_at: '2026-11-01T00:00:00Z', benchmarks: 2, limit: null },
];

it('lists the runs of a model and deletes one after you confirm', async () => {
  const remove = vi.spyOn(api, 'deleteBenchmarkRun').mockResolvedValue(undefined);
  showOne({ benchmark: result({ runs }) });
  expect(await screen.findByText('Runs')).toBeTruthy();
  const quick = (await screen.findByRole('cell', { name: 'First 40' })).closest('tr');
  const row = within(quick as HTMLElement);
  fireEvent.click(row.getByRole('button', { name: 'Delete' }));
  expect(remove).not.toHaveBeenCalled();
  const compared = vi.mocked(api.compare).mock.calls.length;
  fireEvent.click(row.getByRole('button', { name: 'Delete run' }));
  await waitFor(() => expect(remove).toHaveBeenCalledWith('job-2'));
  await waitFor(() => expect(vi.mocked(api.compare).mock.calls.length).toBeGreaterThan(compared));
});

it('says why a run could not be deleted', async () => {
  vi.spyOn(api, 'deleteBenchmarkRun').mockRejectedValue(
    new ApiError(409, 'busy', 'This run is still going. Stop it first.'),
  );
  showOne({ benchmark: result({ runs: runs.slice(0, 1) }) });
  fireEvent.click(await screen.findByRole('button', { name: 'Delete' }));
  fireEvent.click(screen.getByRole('button', { name: 'Delete run' }));
  expect(await screen.findByText('This run is still going. Stop it first.')).toBeTruthy();
});

it('shows the wrong answers to a choices question, and the right ones', async () => {
  const look = vi
    .spyOn(api, 'benchmarkAnswers')
    .mockResolvedValue({ total: 1, right: 150, rows: [answer()] });
  showOne({ benchmark: result() });
  fireEvent.click(await screen.findByRole('button', { name: 'Answers for HellaSwag' }));
  const panel = await screen.findByRole('region', { name: 'Answers: HellaSwag' });
  expect(await within(panel).findByText('50 wrong of 200')).toBeTruthy();
  expect(within(panel).getByText('the man then')).toBeTruthy();
  expect(panel.textContent).toContain('sits down (picked)');
  expect(panel.textContent).toContain('jumps up (right answer)');
  expect(look).toHaveBeenCalledWith({
    jobId: 'job-1',
    task: 'hellaswag',
    show: 'wrong',
    offset: 0,
    limit: 10,
  });
  fireEvent.click(within(panel).getByRole('button', { name: 'Right' }));
  await waitFor(() =>
    expect(look).toHaveBeenLastCalledWith(expect.objectContaining({ show: 'right' })),
  );
});

it('shows what the model wrote for a written question, and loads more', async () => {
  const written = (id: number) =>
    answer({
      id,
      question: `Question ${id}`,
      choices: null,
      picked: null,
      written: '5',
      target: '7',
    });
  const look = vi
    .spyOn(api, 'benchmarkAnswers')
    .mockResolvedValueOnce({
      total: 11,
      right: 189,
      rows: Array.from({ length: 10 }, (_, at) => written(at)),
    })
    .mockResolvedValueOnce({ total: 11, right: 189, rows: [written(10)] });
  showOne({ benchmark: result({ scores: [score({ task: 'gsm8k', name: 'GSM8K' })] }) });
  fireEvent.click(await screen.findByRole('button', { name: 'Answers for GSM8K' }));
  const panel = await screen.findByRole('region', { name: 'Answers: GSM8K' });
  expect(await within(panel).findByText('Question 0')).toBeTruthy();
  expect(within(panel).getAllByText('Wrote: 5')).toHaveLength(10);
  expect(within(panel).getAllByText('Expected: 7')).toHaveLength(10);
  fireEvent.click(within(panel).getByRole('button', { name: 'Show more' }));
  expect(await within(panel).findByText('Question 10')).toBeTruthy();
  expect(look).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 10, limit: 10 }));
  expect(within(panel).queryByRole('button', { name: 'Show more' })).toBeNull();
});

it('says when the answers of a run were not kept', async () => {
  vi.spyOn(api, 'benchmarkAnswers').mockRejectedValue(
    new ApiError(404, 'not_found', 'No answers.'),
  );
  showOne({ benchmark: result() });
  fireEvent.click(await screen.findByRole('button', { name: 'Answers for HellaSwag' }));
  expect(await screen.findByText('The answers of this run were not kept.')).toBeTruthy();
});

function showTwo() {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', { benchmark: result({ scores: [score({ job_id: 'job-a' })] }) }),
      side('theirs', { benchmark: result({ scores: [score({ job_id: 'job-b' })] }) }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/benchmarks?model=ours&with=theirs');
}

it('names the runs of each model when two are compared', async () => {
  vi.spyOn(api, 'benchmarkPairs').mockResolvedValue({
    both: 1,
    only_first: 0,
    only_second: 0,
    neither: 0,
    clear: false,
  });
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', { benchmark: result({ runs: runs.slice(0, 1) }) }),
      side('theirs', { benchmark: result({ runs }) }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/benchmarks?model=ours&with=theirs');
  expect(await screen.findByText('Runs: ours model')).toBeTruthy();
  expect(screen.getByText('Runs: theirs model')).toBeTruthy();
});

it('compares two models question by question', async () => {
  const pairs = vi
    .spyOn(api, 'benchmarkPairs')
    .mockResolvedValue({ both: 100, only_first: 40, only_second: 10, neither: 50, clear: true });
  showTwo();
  expect(await screen.findByText('ours model is ahead by more than luck.')).toBeTruthy();
  expect(pairs).toHaveBeenCalledWith('hellaswag', 'job-a', 'job-b');
  expect(screen.getByRole('columnheader', { name: 'Only theirs model' })).toBeTruthy();
  expect(screen.getByRole('cell', { name: '40' })).toBeTruthy();
  cleanup();
  vi.spyOn(api, 'benchmarkPairs').mockResolvedValue({
    both: 100,
    only_first: 12,
    only_second: 10,
    neither: 50,
    clear: false,
  });
  showTwo();
  expect(
    await screen.findByText('No clear difference between the two on this benchmark.'),
  ).toBeTruthy();
});

it('asks for a new run when two older runs cannot be compared question by question', async () => {
  vi.spyOn(api, 'benchmarkPairs').mockRejectedValue(new ApiError(404, 'not_found', 'No answers.'));
  showTwo();
  expect(
    await screen.findByText(
      'Run this benchmark again on both models to compare question by question.',
    ),
  ).toBeTruthy();
});

it('warns that an imported model may have seen the questions', async () => {
  showOne({ source: 'hub' });
  expect(
    await screen.findByText(/An imported model may have seen these public questions/),
  ).toBeTruthy();
  cleanup();
  showOne();
  await screen.findByRole('button', { name: 'Everything' });
  expect(screen.queryByText(/An imported model may have seen/)).toBeNull();
});

it('asks for a marker model when an exam is marked with a guide', async () => {
  const judged = plan();
  judged.allowed.push({
    task: 'exam_open',
    name: 'open answers',
    chance: 0,
    group: 'Your own',
    questions: 4,
    parts: 1,
    quick: false,
    locked: false,
    cost: 30,
    judged: true,
  });
  vi.spyOn(api, 'benchmarkPlan').mockResolvedValue(judged);
  vi.spyOn(api, 'listAllModels').mockResolvedValue({
    items: [model('ours'), { ...model('big', 'hub'), param_count: 1_500_000_000 }],
    total: 2,
  });
  const run = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('pending'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('running'));
  showOne();
  await screen.findByRole('button', { name: 'Run 2 benchmarks' });
  expect(screen.queryByLabelText('Marker model')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Your own' }));
  const pick = (await screen.findByLabelText('Marker model')) as HTMLSelectElement;
  // only a model big enough to mark is offered
  expect(within(pick).queryByText(/ours model/)).toBeNull();
  fireEvent.change(pick, { target: { value: 'big' } });
  fireEvent.click(screen.getByRole('button', { name: 'Run 3 benchmarks' }));
  await waitFor(() =>
    expect(run).toHaveBeenCalledWith(expect.objectContaining({ marker_id: 'big' })),
  );
});

it('runs the same benchmarks on both models, or on one of them', async () => {
  vi.spyOn(api, 'benchmarkPairs').mockResolvedValue({
    both: 1,
    only_first: 0,
    only_second: 0,
    neither: 0,
    clear: false,
  });
  const run = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job('completed'));
  vi.spyOn(api, 'getJob').mockResolvedValue(job('completed'));
  showTwo();
  fireEvent.click(await screen.findByRole('button', { name: 'Run 2 benchmarks on both' }));
  await waitFor(() => expect(run).toHaveBeenCalledTimes(2));
  expect(run.mock.calls.map(([sent]) => sent.model_id)).toEqual(['ours', 'theirs']);
  expect(run.mock.calls[0][0].tasks).toEqual(run.mock.calls[1][0].tasks);
  fireEvent.click(
    within(screen.getByRole('group', { name: 'Run on' })).getByRole('button', {
      name: 'theirs model',
    }),
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Run 2 benchmarks on theirs model' }));
  await waitFor(() => expect(run).toHaveBeenCalledTimes(3));
  expect(run.mock.calls[2][0].model_id).toBe('theirs');
});

it('puts the scores of both models in one table', async () => {
  vi.spyOn(api, 'benchmarkPairs').mockResolvedValue({
    both: 1,
    only_first: 0,
    only_second: 0,
    neither: 0,
    clear: false,
  });
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', { benchmark: result({ scores: [score({ job_id: 'job-a' })] }) }),
      side('theirs', {
        benchmark: result({
          scores: [
            score({
              job_id: 'job-b',
              score: 0.45,
              low: 0.4,
              high: 0.5,
              questions: 1000,
              limit: null,
            }),
            score({ job_id: 'job-b', task: 'piqa', name: 'PIQA', chance: 0.5 }),
          ],
        }),
      }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/benchmarks?model=ours&with=theirs');
  const both = within((await screen.findByRole('cell', { name: 'HellaSwag' })).closest('tr')!);
  expect(both.getByText('31.0%')).toBeTruthy();
  expect(both.getByText('45.0%')).toBeTruthy();
  // the two were not asked the same number of questions, and the row says so
  expect(both.getByText('200 (quick look) / 1,000')).toBeTruthy();
  const one = within(screen.getByRole('cell', { name: 'PIQA' }).closest('tr')!);
  expect(one.getByText('Not run yet')).toBeTruthy();
  expect(screen.getByRole('columnheader', { name: 'theirs model' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Answers for PIQA, theirs model' })).toBeTruthy();
  expect(screen.getByRole('link', { name: 'Scores of ours model (CSV)' })).toBeTruthy();
});

it('shows bits per byte in the card that measures it', async () => {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [
      side('ours', { bits_per_byte: 0.922, bits_on: 'Bear Chat' }),
      side('theirs', { bits_per_byte: 1.247, bits_on: 'Bear Chat' }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: true,
  });
  open(<ComparePage />, '/compare?model=ours&with=theirs');
  const card = (await screen.findByText('0.922')).closest('.card') as HTMLElement;
  expect(within(card).getByText('Bits per byte')).toBeTruthy();
  expect(within(card).getByText('1.247')).toBeTruthy();
  expect(within(card).getAllByText('on Bear Chat')).toHaveLength(2);
});

const promptSet = (id: string, prompts: string[]): PromptSet => ({
  id,
  name: `${id} set`,
  description: '',
  prompts,
  prompt_count: prompts.length,
  created_at: '2026-11-01T00:00:00Z',
  updated_at: '2026-11-01T00:00:00Z',
});

it('picks saved prompts on the Answers tab, saves new ones and deletes a set', async () => {
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [side('ours'), side('theirs')],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  vi.spyOn(api, 'listPromptSets').mockResolvedValue([
    promptSet('campus', ['Where is the library?', 'When does\nfall start?']),
  ]);
  const make = vi.spyOn(api, 'createPromptSet').mockResolvedValue(promptSet('new', ['Hi']));
  const change = vi.spyOn(api, 'updatePromptSet').mockResolvedValue(promptSet('campus', ['Hi']));
  const remove = vi.spyOn(api, 'deletePromptSet').mockResolvedValue(undefined);
  open(<ComparePage />, '/compare/answers?model=ours&with=theirs');
  const box = (await screen.findByLabelText('Prompts, one per line')) as HTMLTextAreaElement;
  fireEvent.change(await screen.findByLabelText('Saved prompts'), { target: { value: 'campus' } });
  expect(box.value).toBe('Where is the library?\nWhen does fall start?');
  fireEvent.change(box, { target: { value: 'Hi' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save over campus set' }));
  await waitFor(() => expect(change).toHaveBeenCalledWith('campus', { prompts: ['Hi'] }));
  fireEvent.change(screen.getByLabelText('Name for these prompts'), { target: { value: 'Short' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() =>
    expect(make).toHaveBeenCalledWith({ name: 'Short', description: '', prompts: ['Hi'] }),
  );
  fireEvent.change(screen.getByLabelText('Saved prompts'), { target: { value: 'campus' } });
  fireEvent.click(screen.getByRole('button', { name: 'Delete campus set' }));
  await waitFor(() => expect(remove).toHaveBeenCalledWith('campus'));
});

it('still shows a benchmark that was started before you left the page', async () => {
  vi.spyOn(api, 'jobsOfType').mockImplementation((type) =>
    Promise.resolve({
      items:
        type === 'benchmark'
          ? [{ ...job('running'), id: 'job-7', payload: { model_id: 'ours' } }]
          : [],
      total: 0,
    }),
  );
  const read = vi.spyOn(api, 'getJob').mockResolvedValue({
    ...job('running'),
    id: 'job-7',
    progress: { completed: 2, total: 9, message: 'Answering HellaSwag' },
  });
  showOne();
  expect(await screen.findByText('Answering HellaSwag')).toBeTruthy();
  expect(read).toHaveBeenCalledWith('job-7');
  expect((screen.getByRole('button', { name: 'Answering…' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
});

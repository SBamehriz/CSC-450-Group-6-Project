// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

import {
  api,
  type BenchmarkPlan,
  type BpbEvaluation,
  type CompareModel,
  type Dataset,
  type Job,
  type Model,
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
  open(<ComparePage />, '/compare?model=ours');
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
        },
      }),
    ],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />);
  fireEvent.change(await screen.findByLabelText('First model'), { target: { value: 'ours' } });
  const row = (await screen.findByRole('cell', { name: 'HellaSwag' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('31.0%')).toBeTruthy();
  expect(cells.getByText('29.0% to 33.0%')).toBeTruthy();
  expect(cells.getByText('25%')).toBeTruthy();
  expect(cells.getByText('200 (quick look)')).toBeTruthy();
  expect(await screen.findByText(/MMLU needs a model of at least about 1 billion/)).toBeTruthy();
  expect(screen.getByText('Not measured yet')).toBeTruthy();
  expect(screen.getByText('3.210')).toBeTruthy();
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
  const row = (await screen.findByRole('cell', { name: 'The river' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('runs past the mill')).toBeTruthy();
  expect(cells.getByText('is very wide')).toBeTruthy();
  expect(screen.getByText(/Temperature 0.8, top-k 40, up to 16 word pieces, seed 3/)).toBeTruthy();
  expect(screen.getByRole('cell', { name: 'mit' })).toBeTruthy();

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

it('holds side by side and measuring as two tabs of one page', async () => {
  vi.spyOn(api, 'listAllModels').mockResolvedValue({ items: [model('ours')], total: 1 });
  vi.spyOn(api, 'listPromptSets').mockResolvedValue([]);
  vi.spyOn(api, 'listEvaluations').mockResolvedValue([]);
  vi.spyOn(api, 'listDatasets').mockResolvedValue({ items: [], total: 0 });
  vi.spyOn(api, 'listBpbEvaluations').mockResolvedValue([]);
  vi.spyOn(api, 'compare').mockResolvedValue({
    models: [side('ours')],
    prompt_runs: [],
    loss_same_text: null,
    bits_same_text: null,
  });
  open(<ComparePage />, '/compare/measure?model=ours');
  expect(screen.getAllByRole('heading', { level: 1 }).map((h) => h.textContent)).toEqual([
    'Compare',
  ]);
  expect(screen.getByRole('link', { name: 'Measure' }).getAttribute('aria-current')).toBe('page');
  expect(await screen.findByText(/Evaluate small language models/)).toBeTruthy();
  cleanup();
  open(<ComparePage />, '/compare?model=ours');
  expect(screen.getByRole('link', { name: 'Side by side' }).getAttribute('aria-current')).toBe(
    'page',
  );
  expect(await screen.findByText(/Put two models side by side/)).toBeTruthy();
  expect(((await screen.findByLabelText('First model')) as HTMLSelectElement).value).toBe('ours');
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
    },
  });
  const row = (await screen.findByRole('cell', { name: 'WikiText' })).closest('tr');
  const cells = within(row as HTMLElement);
  expect(cells.getByText('1.250 bits per byte')).toBeTruthy();
  expect(cells.getByText('Not known')).toBeTruthy();
  expect(cells.getByText('None')).toBeTruthy();
  expect(cells.getByText('62')).toBeTruthy();
  expect((row as HTMLElement).textContent).not.toContain('%');
});

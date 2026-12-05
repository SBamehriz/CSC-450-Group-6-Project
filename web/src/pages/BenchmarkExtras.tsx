import {
  keepPreviousData,
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from '@tanstack/react-query';
import { useRef, useState, type KeyboardEvent } from 'react';

import {
  api,
  ApiError,
  type BenchmarkScore,
  type CompareModel,
  type Exam,
  type Job,
} from '../api/client';
import JobStatus, { useJob } from '../components/JobStatus';
import { Card, CardHead, Notice } from '../components/ui';
import { jobBusy } from '../lib/measure';

export const OWN = 'Your own';
export const UNCHECKED = 'Not checked by Forge';

// these boxes sit inside the run form, where enter would start a run
function noEnter(event: KeyboardEvent<HTMLInputElement>) {
  if (event.key === 'Enter') event.preventDefault();
}

const notFound = (error: Error | null) => error instanceof ApiError && error.status === 404;

// bits per byte has no right or wrong answer to show
export const hasAnswers = (score: BenchmarkScore): score is BenchmarkScore & { job_id: string } =>
  Boolean(score.job_id) && score.metric !== 'bits_per_byte';

export function AddExam({ onAdded }: { onAdded: (exam: Exam) => void }) {
  const [name, setName] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const picker = useRef<HTMLInputElement>(null);
  const add = useMutation({
    mutationFn: () => api.addExam(name.trim(), file as File),
    onSuccess: (exam) => {
      setName('');
      setFile(null);
      if (picker.current) picker.current.value = '';
      onAdded(exam);
    },
  });
  return (
    <div className="stack" role="group" aria-label="Add your own exam">
      <span className="label">Add your own exam</span>
      <div className="dataset-form">
        <label className="field">
          <span className="label">Exam name</span>
          <input
            className="input"
            aria-label="Exam name"
            maxLength={64}
            value={name}
            onChange={(event) => setName(event.target.value)}
            onKeyDown={noEnter}
          />
        </label>
        <label className="field">
          <span className="label">Exam file</span>
          <input
            ref={picker}
            type="file"
            className="input"
            aria-label="Exam file"
            accept=".jsonl,.json"
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          />
        </label>
        <div>
          <button
            type="button"
            className="btn"
            disabled={!name.trim() || !file || add.isPending}
            onClick={() => add.mutate()}
          >
            {add.isPending ? 'Adding…' : 'Add'}
          </button>
        </div>
      </div>
      <span className="hint">
        One question on each line: {'{"question": "...", "choices": ["...", "..."], "answer": 0}'}.
        Leave out the choices for a written answer. Write "guide" in place of "answer" to have
        another model mark it.
      </span>
      {add.error ? <Notice tone="bad">{add.error.message}</Notice> : null}
    </div>
  );
}

export function FindBenchmark({
  added,
  onAdd,
}: {
  added: string[];
  onAdd: (task: string) => void;
}) {
  const queryClient = useQueryClient();
  const [text, setText] = useState('');
  const q = text.trim();
  const search = useQuery({
    queryKey: ['benchmarkSearch', q],
    queryFn: () => api.searchBenchmarks(q),
    enabled: q.length >= 2,
    placeholderData: keepPreviousData,
  });
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useJob(jobId, () => {
    void queryClient.invalidateQueries({ queryKey: ['benchmarkSearch'] });
  });
  const make = useMutation({
    mutationFn: () => api.indexBenchmarks(),
    onSuccess: (started) => setJobId(started.id),
  });
  const busy = make.isPending || jobBusy(job.data);
  const found = q.length >= 2 ? search.data : undefined;
  return (
    <div className="stack">
      <label className="field">
        <span className="label">Find another benchmark</span>
        <input
          type="search"
          className="input"
          aria-label="Find another benchmark"
          placeholder="Two letters or more"
          maxLength={60}
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={noEnter}
        />
      </label>
      {search.error ? <Notice tone="bad">{search.error.message}</Notice> : null}
      {found && !found.ready ? (
        <>
          <p className="muted">The full list is not on this computer yet.</p>
          <div>
            <button
              type="button"
              className="btn btn-sm"
              disabled={busy}
              onClick={() => make.mutate()}
            >
              Make the list (a few minutes, once)
            </button>
          </div>
          {make.error ? <Notice tone="bad">{make.error.message}</Notice> : null}
          <JobStatus job={job.data} />
        </>
      ) : null}
      {found?.ready ? (
        found.results.length ? (
          <ul>
            {found.results.map((row) => {
              const done = added.includes(row.task);
              return (
                <li key={row.task}>
                  {row.runnable ? (
                    <>
                      {row.task}
                      {row.marking ? <span className="muted"> ({row.marking})</span> : null}{' '}
                      <button
                        type="button"
                        className="btn-link"
                        aria-label={done ? undefined : `Add ${row.task}`}
                        disabled={done}
                        onClick={() => onAdd(row.task)}
                      >
                        {done ? 'Added' : 'Add'}
                      </button>
                    </>
                  ) : (
                    <span className="muted">{row.task}, made of several, pick one of them</span>
                  )}
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="muted">Nothing found.</p>
        )
      ) : null}
    </div>
  );
}

export function StopJob({ job }: { job: Job | undefined }) {
  const queryClient = useQueryClient();
  const stop = useMutation({
    mutationFn: (id: string) => api.changeJob(id, 'cancel'),
    onSuccess: (changed) => queryClient.setQueryData(['job', changed.id], changed),
  });
  if (!job || !jobBusy(job)) return null;
  const asked = job.cancel_requested || stop.isPending;
  return (
    <div className="stack">
      <div>
        <button
          type="button"
          className="btn btn-sm"
          disabled={asked}
          onClick={() => stop.mutate(job.id)}
        >
          {asked ? 'Stopping…' : 'Stop'}
        </button>
      </div>
      {job.cancel_requested ? (
        <p className="hint">It stops after the benchmark it is on. The scores so far are kept.</p>
      ) : null}
      {stop.error ? <Notice tone="bad">{stop.error.message}</Notice> : null}
    </div>
  );
}

const PAGE = 10;

export function AnswersPanel({ score }: { score: BenchmarkScore & { job_id: string } }) {
  const [show, setShow] = useState<'wrong' | 'right'>('wrong');
  const answers = useInfiniteQuery({
    queryKey: ['benchmarkAnswers', score.job_id, score.task, show],
    queryFn: ({ pageParam }) =>
      api.benchmarkAnswers({
        jobId: score.job_id,
        task: score.task,
        show,
        offset: pageParam,
        limit: PAGE,
      }),
    initialPageParam: 0,
    placeholderData: keepPreviousData,
    getNextPageParam: (last, pages) =>
      pages.length * PAGE < last.total ? pages.length * PAGE : undefined,
  });
  const first = answers.data?.pages[0];
  const rows = answers.data?.pages.flatMap((page) => page.rows) ?? [];

  return (
    <div className="stack" role="region" aria-label={`Answers: ${score.name}`}>
      <span className="label">Answers: {score.name}</span>
      {notFound(answers.error) ? (
        <p className="muted">The answers of this run were not kept.</p>
      ) : answers.error ? (
        <Notice tone="bad">{answers.error.message}</Notice>
      ) : !first ? (
        <p className="muted" role="status">
          Loading the answers…
        </p>
      ) : (
        <>
          {score.questions ? (
            <p>
              {(score.questions - first.right).toLocaleString()} wrong of{' '}
              {score.questions.toLocaleString()}
            </p>
          ) : null}
          <div className="seg" role="group" aria-label="Which answers">
            {(['wrong', 'right'] as const).map((which) => (
              <button
                key={which}
                type="button"
                className={show === which ? 'on' : undefined}
                aria-pressed={show === which}
                onClick={() => setShow(which)}
              >
                {which === 'wrong' ? 'Wrong' : 'Right'}
              </button>
            ))}
          </div>
          {rows.length ? (
            <ol className="stack">
              {rows.map((row, index) => (
                <li key={`${row.part} ${row.id ?? index}`}>
                  <p style={{ whiteSpace: 'pre-wrap' }}>{row.question}</p>
                  {row.choices ? (
                    <ul>
                      {row.choices.map((choice, place) => {
                        const marks = [
                          place === row.picked ? 'picked' : null,
                          String(place) === row.target ? 'right answer' : null,
                        ].filter(Boolean);
                        return (
                          <li key={place}>
                            {choice}
                            {marks.length ? <strong> ({marks.join(', ')})</strong> : null}
                          </li>
                        );
                      })}
                    </ul>
                  ) : (
                    <>
                      <p style={{ whiteSpace: 'pre-wrap' }}>Wrote: {row.written ?? ''}</p>
                      <p style={{ whiteSpace: 'pre-wrap' }}>Expected: {row.target}</p>
                    </>
                  )}
                </li>
              ))}
            </ol>
          ) : (
            <p className="muted">None.</p>
          )}
          {answers.hasNextPage ? (
            <div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={answers.isFetchingNextPage}
                onClick={() => void answers.fetchNextPage()}
              >
                Show more
              </button>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}

export function QuestionPairs({ models }: { models: CompareModel[] }) {
  const [one, two] = models;
  const theirs = new Map(
    (two.benchmark?.scores ?? []).filter(hasAnswers).map((score) => [score.task, score]),
  );
  const shared = (one.benchmark?.scores ?? []).filter(hasAnswers).flatMap((score) => {
    const other = theirs.get(score.task);
    return other
      ? [{ task: score.task, name: score.name, first: score.job_id, second: other.job_id }]
      : [];
  });
  const [picked, setPicked] = useState('');
  const pick = shared.find((row) => row.task === picked) ?? shared[0];
  const pairs = useQuery({
    queryKey: ['benchmarkPairs', pick?.task, pick?.first, pick?.second],
    queryFn: () => api.benchmarkPairs(pick.task, pick.first, pick.second),
    enabled: Boolean(pick),
  });
  if (!pick) return null;
  const out = pairs.data;
  const ahead = out && out.only_first > out.only_second ? one.name : two.name;

  return (
    <Card>
      <CardHead title="Question by question" />
      <div className="card-body stack">
        <label className="field">
          <span className="label">Benchmark</span>
          <select
            className="input"
            aria-label="Benchmark"
            value={pick.task}
            onChange={(event) => setPicked(event.target.value)}
          >
            {shared.map((row) => (
              <option key={row.task} value={row.task}>
                {row.name}
              </option>
            ))}
          </select>
          <span className="hint">The same questions, marked for both models.</span>
        </label>
        {notFound(pairs.error) ? (
          <p className="muted">
            Run this benchmark again on both models to compare question by question.
          </p>
        ) : pairs.error ? (
          <Notice tone="bad">{pairs.error.message}</Notice>
        ) : !out ? (
          <p className="muted" role="status">
            Loading…
          </p>
        ) : (
          <>
            <div className="scroll-x">
              <table className="table">
                <thead>
                  <tr>
                    <th className="num">Both right</th>
                    <th className="num">Only {one.name}</th>
                    <th className="num">Only {two.name}</th>
                    <th className="num">Neither</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="num">{out.both.toLocaleString()}</td>
                    <td className="num">{out.only_first.toLocaleString()}</td>
                    <td className="num">{out.only_second.toLocaleString()}</td>
                    <td className="num">{out.neither.toLocaleString()}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p>
              {out.clear
                ? `${ahead} is ahead by more than luck.`
                : 'No clear difference between the two on this benchmark.'}
            </p>
          </>
        )}
      </div>
    </Card>
  );
}

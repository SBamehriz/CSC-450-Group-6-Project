import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';

import { api, type HfConfigInfo, type HfInspectResponse, type Job } from '../api/client';
import { duration } from '../lib/training';
import { Card, CardHead, Chip, Notice, type Tone } from './ui';

const tones: Record<string, Tone> = {
  completed: 'ok',
  failed: 'bad',
  cancelled: 'warn',
  pending: 'idle',
  running: 'idle',
};

// text first, then conversations
function firstColumn(cfg: HfConfigInfo): string {
  return cfg.text_columns[0] ?? cfg.chat_columns?.[0] ?? cfg.columns[0] ?? '';
}

interface ImportDatasetPanelProps {
  bucketId: string;
  onImportQueued?: (jobId: string) => void;
}

function progress(job: Job): {
  phase?: string;
  eta_seconds?: number | null;
  completed: number;
  total: number;
  message: string;
  processed?: number;
  imported?: number;
  skipped?: number;
  failed?: number;
} {
  const value = job.progress as {
    phase?: string;
    eta_seconds?: number | null;
    completed?: number;
    total?: number;
    message?: string;
    processed?: number;
    imported?: number;
    skipped?: number;
    failed?: number;
  };
  return {
    phase: value.phase,
    eta_seconds: value.eta_seconds,
    completed: value.completed ?? 0,
    total: value.total ?? 0,
    message: value.message ?? '',
    processed: value.processed,
    imported: value.imported,
    skipped: value.skipped,
    failed: value.failed,
  };
}

const MOST_FILES = 2_000;
const MAX_ROWS = 100_000_000;

export default function ImportDatasetPanel({ bucketId, onImportQueued }: ImportDatasetPanelProps) {
  const queryClient = useQueryClient();
  const [datasetInput, setDatasetInput] = useState('');
  const [inspected, setInspected] = useState<HfInspectResponse | null>(null);
  const [selectedConfig, setSelectedConfig] = useState('');
  const [selectedSplit, setSelectedSplit] = useState('');
  const [selectedTextColumn, setSelectedTextColumn] = useState('');
  const [importLimit, setImportLimit] = useState(500);
  const [wholeSplit, setWholeSplit] = useState(true);
  const [startRow, setStartRow] = useState(0);
  const importKey = ['jobs', 'dataset_import', bucketId];
  const jobsQuery = useQuery({
    queryKey: importKey,
    queryFn: () => api.collectionImport(bucketId),
    refetchInterval: (query) => {
      const status = query.state.data?.items[0]?.status;
      return status === 'pending' || status === 'running' ? 3000 : false;
    },
  });
  const latestImportJob = jobsQuery.data?.items[0];

  // When job status changes or finishes, invalidate collection documents and stats
  useEffect(() => {
    if (latestImportJob?.status === 'completed' || latestImportJob?.status === 'running') {
      void queryClient.invalidateQueries({ queryKey: ['bucket', bucketId] });
      void queryClient.invalidateQueries({ queryKey: ['buckets'] });
      void queryClient.invalidateQueries({ queryKey: ['documents', bucketId] });
      void queryClient.invalidateQueries({ queryKey: ['overview'] });
    }
  }, [latestImportJob?.status, latestImportJob?.progress, bucketId, queryClient]);

  // Inspection mutation
  const inspectMutation = useMutation({
    mutationFn: (name: string) => api.inspectHfDataset(name),
    onSuccess: (data) => {
      setInspected(data);
      if (data.configs.length > 0) {
        const firstConfig = data.configs[0];
        setSelectedConfig(firstConfig.name);
        if (firstConfig.splits.length > 0) {
          setSelectedSplit(firstConfig.splits[0].name);
        }
        setSelectedTextColumn(firstColumn(firstConfig));
      }
    },
  });

  // Start import mutation
  const importMutation = useMutation({
    mutationFn: (params: {
      dataset: string;
      config: string;
      split: string;
      text_column: string;
      limit?: number;
      start_row: number;
    }) => api.importDataset(bucketId, params),
    onSuccess: (job) => {
      queryClient.setQueryData(importKey, { items: [job], total: 1 });
      onImportQueued?.(job.id);
      void queryClient.invalidateQueries({ queryKey: ['jobs'] });
      void queryClient.invalidateQueries({ queryKey: ['bucket', bucketId] });
    },
  });

  // Job cancel/retry mutation
  const changeJobMutation = useMutation({
    mutationFn: ({ id, action }: { id: string; action: 'cancel' | 'retry' }) =>
      api.changeJob(id, action),
    onSuccess: (job) => {
      queryClient.setQueryData(importKey, { items: [job], total: 1 });
      void queryClient.invalidateQueries({ queryKey: ['jobs'] });
      void queryClient.invalidateQueries({ queryKey: ['bucket', bucketId] });
      void queryClient.invalidateQueries({ queryKey: ['documents', bucketId] });
    },
  });

  const handleInspect = (event: React.FormEvent) => {
    event.preventDefault();
    if (!datasetInput.trim()) return;
    setInspected(null);
    inspectMutation.mutate(datasetInput.trim());
  };

  const currentConfigObj = inspected?.configs.find((c) => c.name === selectedConfig);
  const splitRows =
    currentConfigObj?.splits.find((sp) => sp.name === selectedSplit)?.num_examples ?? null;

  const handleConfigChange = (cfgName: string) => {
    setSelectedConfig(cfgName);
    const cfg = inspected?.configs.find((c) => c.name === cfgName);
    if (cfg) {
      if (cfg.splits.length > 0) setSelectedSplit(cfg.splits[0].name);
      setSelectedTextColumn(firstColumn(cfg));
    }
  };

  const handleStartImport = (event: React.FormEvent) => {
    event.preventDefault();
    if (!inspected || !selectedConfig || !selectedSplit || !selectedTextColumn) return;
    importMutation.mutate({
      dataset: inspected.canonical_id,
      config: selectedConfig,
      split: selectedSplit,
      text_column: selectedTextColumn,
      // no limit is the whole split
      ...(wholeSplit ? {} : { limit: importLimit }),
      start_row: startRow,
    });
  };
  const rows = wholeSplit ? Math.max(0, (splitRows ?? 0) - startRow) : importLimit;
  const textColumns = currentConfigObj?.text_columns ?? [];
  const chatColumns = currentConfigObj?.chat_columns ?? [];
  const columnChoices =
    textColumns.length || chatColumns.length
      ? [...textColumns, ...chatColumns]
      : (currentConfigObj?.columns ?? []);

  const isImportRunning =
    latestImportJob && ['pending', 'running'].includes(latestImportJob.status);

  return (
    <Card>
      <CardHead title="Import from Hugging Face" />
      <div className="card-body stack">
        <p className="muted" style={{ margin: 0 }}>
          Stream public dataset records directly into this collection in bounded batches. The
          dataset will be pinned to an immutable commit revision.
        </p>

        {/* Dataset identifier lookup */}
        <form onSubmit={handleInspect} className="stack">
          <label className="field">
            <span className="label">Hugging Face dataset name or URL</span>
            <div style={{ display: 'flex', gap: 8 }}>
              <input
                className="input"
                style={{ flex: 1 }}
                placeholder="e.g. imdb, Salesforce/wikitext, or https://huggingface.co/datasets/imdb"
                value={datasetInput}
                disabled={inspectMutation.isPending || isImportRunning}
                onChange={(event) => setDatasetInput(event.target.value)}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={inspectMutation.isPending || !datasetInput.trim() || isImportRunning}
              >
                {inspectMutation.isPending ? 'Inspecting…' : 'Inspect dataset'}
              </button>
            </div>
          </label>
        </form>

        {inspectMutation.error ? <Notice tone="bad">{inspectMutation.error.message}</Notice> : null}

        {/* Inspected schema & import configuration */}
        {inspected ? (
          <form onSubmit={handleStartImport} className="stack">
            <div
              style={{
                background: 'var(--color-surface-soft, rgba(128, 0, 32, 0.04))',
                padding: '12px 16px',
                borderRadius: 'var(--radius, 6px)',
                border: '1px solid var(--color-border, #e5e5e5)',
              }}
            >
              <div
                style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
              >
                <div>
                  <strong>{inspected.canonical_id}</strong>{' '}
                  <span className="muted" title={inspected.sha}>
                    @ {inspected.sha.slice(0, 7)}
                  </span>
                </div>
                <Chip tone="ok">Pinned revision</Chip>
              </div>
            </div>

            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
                gap: 12,
              }}
            >
              <label className="field">
                <span className="label">Configuration</span>
                <select
                  className="input"
                  value={selectedConfig}
                  disabled={importMutation.isPending || isImportRunning}
                  onChange={(event) => handleConfigChange(event.target.value)}
                >
                  {inspected.configs.map((cfg) => (
                    <option key={cfg.name} value={cfg.name}>
                      {cfg.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field">
                <span className="label">Split</span>
                <select
                  className="input"
                  value={selectedSplit}
                  disabled={importMutation.isPending || isImportRunning}
                  onChange={(event) => setSelectedSplit(event.target.value)}
                >
                  {currentConfigObj?.splits.map((s) => (
                    <option key={s.name} value={s.name}>
                      {s.name}
                      {s.num_examples != null ? ` (${s.num_examples} rows)` : ''}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field">
                <span className="label">Text column</span>
                <select
                  className="input"
                  value={selectedTextColumn}
                  disabled={importMutation.isPending || isImportRunning}
                  onChange={(event) => setSelectedTextColumn(event.target.value)}
                >
                  {columnChoices.map((col) => (
                    <option key={col} value={col}>
                      {col}
                      {chatColumns.includes(col) ? ' (conversations)' : ''}
                    </option>
                  ))}
                </select>
              </label>

              <fieldset className="field" style={{ border: 0, margin: 0, padding: 0 }}>
                <legend className="label">Rows to import</legend>
                <label className="help-toggle">
                  <input
                    type="radio"
                    name="rows"
                    checked={wholeSplit}
                    disabled={importMutation.isPending || isImportRunning}
                    onChange={() => setWholeSplit(true)}
                  />
                  The whole split{splitRows ? ` (${splitRows.toLocaleString()} rows)` : ''}
                </label>
                <label className="help-toggle">
                  <input
                    type="radio"
                    name="rows"
                    checked={!wholeSplit}
                    disabled={importMutation.isPending || isImportRunning}
                    onChange={() => setWholeSplit(false)}
                  />
                  Only the first N rows
                </label>
                {wholeSplit ? null : (
                  <input
                    type="number"
                    className="input"
                    aria-label="How many rows"
                    min={1}
                    max={MAX_ROWS}
                    value={importLimit}
                    disabled={importMutation.isPending || isImportRunning}
                    onChange={(event) => {
                      const val = Number.parseInt(event.target.value, 10);
                      setImportLimit(Number.isNaN(val) ? 1 : Math.max(1, Math.min(MAX_ROWS, val)));
                    }}
                  />
                )}
              </fieldset>

              <label className="field">
                <span className="label">Start at row</span>
                <input
                  type="number"
                  className="input"
                  aria-label="Start at row"
                  min={0}
                  value={startRow}
                  disabled={importMutation.isPending || isImportRunning}
                  onChange={(event) => {
                    const val = Number.parseInt(event.target.value, 10);
                    setStartRow(Number.isNaN(val) ? 0 : Math.max(0, val));
                  }}
                />
                <span className="hint">
                  0 starts at the beginning. To add the next part of a dataset, type how many rows
                  you already imported.
                </span>
              </label>
              {rows > MOST_FILES ? (
                <p className="muted" style={{ margin: 0 }}>
                  About {Math.ceil(rows / MOST_FILES).toLocaleString()} rows go in each file, so the
                  collection gets at most about {MOST_FILES.toLocaleString()} files instead of one
                  per row.
                </p>
              ) : null}
            </div>

            <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={
                  importMutation.isPending ||
                  isImportRunning ||
                  !selectedConfig ||
                  !selectedSplit ||
                  !selectedTextColumn ||
                  importLimit < 1
                }
              >
                {importMutation.isPending ? 'Starting import…' : 'Start import'}
              </button>
              {isImportRunning ? (
                <span className="muted">
                  An import job is currently running for this collection.
                </span>
              ) : null}
            </div>
          </form>
        ) : null}

        {importMutation.error ? <Notice tone="bad">{importMutation.error.message}</Notice> : null}

        {/* Live import job status & progress */}
        {latestImportJob ? (
          <div
            style={{
              marginTop: 8,
              padding: '12px 16px',
              borderRadius: 'var(--radius, 6px)',
              border: '1px solid var(--color-border, #e5e5e5)',
              background: 'var(--color-surface, #fff)',
            }}
          >
            {(() => {
              const step = progress(latestImportJob);
              return (
                <div className="stack" style={{ gap: 8 }}>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                    }}
                  >
                    <div>
                      <strong>Import job</strong>{' '}
                      <span className="muted" style={{ fontSize: '0.85em' }}>
                        ID: {latestImportJob.id.slice(0, 8)}
                      </span>
                    </div>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                      <Chip tone={tones[latestImportJob.status] ?? 'idle'}>
                        {latestImportJob.cancel_requested && latestImportJob.status === 'running'
                          ? 'canceling'
                          : latestImportJob.status}
                      </Chip>
                      {['pending', 'running', 'failed', 'cancelled'].includes(
                        latestImportJob.status,
                      ) ? (
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={
                            (latestImportJob.cancel_requested &&
                              latestImportJob.status === 'running') ||
                            changeJobMutation.isPending
                          }
                          onClick={() =>
                            changeJobMutation.mutate({
                              id: latestImportJob.id,
                              action: ['failed', 'cancelled'].includes(latestImportJob.status)
                                ? 'retry'
                                : 'cancel',
                            })
                          }
                        >
                          {['failed', 'cancelled'].includes(latestImportJob.status)
                            ? 'Try again'
                            : 'Cancel'}
                        </button>
                      ) : null}
                    </div>
                  </div>

                  <div>
                    {latestImportJob.error ? (
                      <span className="job-error">{latestImportJob.error}</span>
                    ) : (
                      <span>
                        {latestImportJob.status === 'running' && step.phase === 'finalizing'
                          ? 'Finishing import'
                          : step.message || 'Waiting to start'}
                      </span>
                    )}
                  </div>
                  {['failed', 'cancelled'].includes(latestImportJob.status) ? (
                    <p className="muted" style={{ margin: 0 }}>
                      Try again carries on where it stopped.
                    </p>
                  ) : null}

                  <div className="muted" style={{ fontSize: '0.875rem' }}>
                    {step.completed.toLocaleString()}
                    {step.total > 0 ? ` of ${step.total.toLocaleString()}` : ''} rows processed
                    {step.total > 0
                      ? ` (${Math.floor((100 * Math.min(step.completed, step.total)) / step.total)}%)`
                      : ''}
                    {step.total > 0 ||
                    latestImportJob.status === 'pending' ||
                    latestImportJob.status === 'running' ? (
                      <progress
                        aria-label="Import rows processed"
                        max={step.total || 1}
                        value={step.total > 0 ? step.completed : undefined}
                        style={{ width: '100%', accentColor: 'var(--accent)' }}
                      />
                    ) : null}
                    <div>
                      {(step.imported ?? 0).toLocaleString()} imported,{' '}
                      {(step.skipped ?? 0).toLocaleString()} skipped,{' '}
                      {(step.failed ?? 0).toLocaleString()} failed
                    </div>
                    {latestImportJob.status === 'running' &&
                    !latestImportJob.cancel_requested &&
                    step.phase === 'scan' ? (
                      <div>
                        {step.total > 0 && step.completed >= step.total
                          ? 'Finishing import'
                          : typeof step.eta_seconds === 'number' &&
                              Number.isFinite(step.eta_seconds) &&
                              step.eta_seconds > 0
                            ? `Time left to process rows: about ${duration(step.eta_seconds)}`
                            : step.total > 0
                              ? 'Estimating time left...'
                              : 'Time estimate unavailable'}
                      </div>
                    ) : null}
                  </div>
                </div>
              );
            })()}
          </div>
        ) : null}
      </div>
    </Card>
  );
}

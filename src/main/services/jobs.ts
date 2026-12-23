import crypto from 'crypto'
import path from 'path'
import type { JobRecord, JobStatus } from '../../shared/types'
import { readJson, writeJsonAtomic } from './atomic'

export interface JobContext {
  signal: AbortSignal
  log: (line: string) => void
  progress: (percent: number, message?: string) => void
  setStatus: (status: JobStatus) => void
}

type JobRunner = (ctx: JobContext) => Promise<unknown>

export class JobManager {
  private jobs: JobRecord[] = []
  private queue: { id: string; runner: JobRunner }[] = []
  private activeControllers = new Map<string, AbortController>()
  private runningCount = 0
  private maxConcurrency = 2
  private storePath = ''
  private onUpdate?: (job: JobRecord) => void

  async init(userDataDir: string, maxConcurrency: number, onUpdate: (job: JobRecord) => void): Promise<void> {
    this.storePath = path.join(userDataDir, 'jobs.json')
    this.maxConcurrency = Math.max(1, maxConcurrency)
    this.onUpdate = onUpdate
    const loaded = await readJson<JobRecord[]>(this.storePath, [])
    // Recovery: any job left running/queued before crash becomes failed
    this.jobs = loaded.map((j) =>
      j.status === 'running' || j.status === 'queued' || j.status === 'validating'
        ? {
            ...j,
            status: 'failed',
            error: 'Interrumpido al cerrar la aplicación',
            finishedAt: new Date().toISOString()
          }
        : j
    )
    await this.persist()
  }

  setMaxConcurrency(n: number): void {
    this.maxConcurrency = Math.max(1, n)
    this.pump()
  }

  list(): JobRecord[] {
    return [...this.jobs].sort((a, b) => b.createdAt.localeCompare(a.createdAt))
  }

  async enqueue(type: string, title: string, runner: JobRunner): Promise<JobRecord> {
    const job: JobRecord = {
      id: crypto.randomUUID(),
      type,
      title,
      status: 'queued',
      progress: 0,
      logs: [`[${new Date().toLocaleTimeString()}] Trabajo en cola: ${title}`],
      createdAt: new Date().toISOString()
    }
    this.jobs.unshift(job)
    if (this.jobs.length > 200) this.jobs.length = 200
    this.queue.push({ id: job.id, runner })
    await this.persist()
    this.emit(job)
    this.pump()
    return job
  }

  cancel(jobId: string): boolean {
    const qIdx = this.queue.findIndex((q) => q.id === jobId)
    if (qIdx >= 0) {
      this.queue.splice(qIdx, 1)
      const job = this.jobs.find((j) => j.id === jobId)
      if (job) {
        job.status = 'cancelled'
        job.finishedAt = new Date().toISOString()
        job.logs.push('Cancelado antes de iniciar')
        void this.persist()
        this.emit(job)
      }
      return true
    }
    const ctrl = this.activeControllers.get(jobId)
    if (ctrl) {
      ctrl.abort()
      return true
    }
    return false
  }

  /** Trabajos en marcha y en cola, en ese orden. */
  activeTitles(): string[] {
    const ids = [...this.activeControllers.keys(), ...this.queue.map((q) => q.id)]
    return ids.map((id) => this.jobs.find((j) => j.id === id)?.title ?? id)
  }

  /** Al salir: primero la cola, para que no arranque nada al liberar un hueco. */
  cancelAll(): void {
    for (const id of [...this.queue.map((q) => q.id), ...this.activeControllers.keys()]) this.cancel(id)
  }

  private pump(): void {
    while (this.runningCount < this.maxConcurrency && this.queue.length > 0) {
      const next = this.queue.shift()!
      void this.execute(next.id, next.runner)
    }
  }

  private async execute(id: string, runner: JobRunner): Promise<void> {
    const job = this.jobs.find((j) => j.id === id)
    if (!job) return
    this.runningCount++
    const ctrl = new AbortController()
    this.activeControllers.set(id, ctrl)
    job.status = 'running'
    job.startedAt = new Date().toISOString()
    this.emit(job)

    const ctx: JobContext = {
      signal: ctrl.signal,
      log: (line: string) => {
        job.logs.push(line)
        if (job.logs.length > 400) job.logs.shift()
        this.emit(job)
      },
      progress: (percent: number, message?: string) => {
        job.progress = Math.max(0, Math.min(100, percent))
        if (message !== undefined) job.message = message
        this.emit(job)
      },
      setStatus: (status: JobStatus) => {
        job.status = status
        this.emit(job)
      }
    }

    try {
      const result = await runner(ctx)
      if (ctrl.signal.aborted) {
        job.status = 'cancelled'
        job.message = 'Cancelado'
      } else {
        job.status = 'committed'
        job.progress = 100
        job.result = result
      }
    } catch (err) {
      if (ctrl.signal.aborted) {
        job.status = 'cancelled'
        job.message = 'Cancelado por el usuario'
      } else {
        job.status = 'failed'
        job.error = (err as Error).message
        job.logs.push(`ERROR: ${job.error}`)
      }
    } finally {
      job.finishedAt = new Date().toISOString()
      this.activeControllers.delete(id)
      this.runningCount--
      await this.persist()
      this.emit(job)
      this.pump()
    }
  }

  private emit(job: JobRecord): void {
    this.onUpdate?.({ ...job, logs: [...job.logs] })
  }

  private async persist(): Promise<void> {
    if (!this.storePath) return
    // El historial es secundario: si no se puede guardar, los trabajos deben seguir y avisar a la interfaz.
    await writeJsonAtomic(this.storePath, this.jobs).catch((err: Error) =>
      console.error(`No se pudo guardar jobs.json: ${err.message}`)
    )
  }
}

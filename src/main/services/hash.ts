import fs from 'fs'
import crypto from 'crypto'

export interface HashProgress {
  bytesRead: number
  totalBytes: number
  percent: number
}

export async function sha256FileStream(
  filePath: string,
  options?: {
    signal?: AbortSignal
    onProgress?: (p: HashProgress) => void
  }
): Promise<string> {
  const stat = await fs.promises.stat(filePath)
  const totalBytes = stat.size
  const hash = crypto.createHash('sha256')
  let bytesRead = 0
  let lastReport = 0

  return await new Promise<string>((resolve, reject) => {
    const stream = fs.createReadStream(filePath, { highWaterMark: 4 * 1024 * 1024 })
    const onAbort = (): void => {
      stream.destroy(new Error('Operación cancelada por el usuario'))
    }
    if (options?.signal) {
      if (options.signal.aborted) {
        onAbort()
        return
      }
      options.signal.addEventListener('abort', onAbort, { once: true })
    }

    stream.on('data', (chunk: Buffer | string) => {
      const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk
      hash.update(buf)
      bytesRead += buf.length
      const now = Date.now()
      if (options?.onProgress && (now - lastReport > 150 || bytesRead === totalBytes)) {
        lastReport = now
        options.onProgress({
          bytesRead,
          totalBytes,
          percent: totalBytes > 0 ? Math.min(100, Math.round((bytesRead / totalBytes) * 100)) : 100
        })
      }
    })

    stream.on('error', (err) => {
      options?.signal?.removeEventListener('abort', onAbort)
      reject(err)
    })

    stream.on('end', () => {
      options?.signal?.removeEventListener('abort', onAbort)
      resolve(hash.digest('hex'))
    })
  })
}

export function sha256String(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf-8').digest('hex')
}

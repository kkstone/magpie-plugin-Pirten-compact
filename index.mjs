import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { fileURLToPath } from 'node:url'

const PROVIDER = 'pirten-compact'
const MODEL = 'gpt-6.3-astra'
const DECLARED_UPSTREAM = 'https://free.pirten.com/v1'
const WINDOW = 872_000
const OUTPUT = 128_000
const MAX_BODY = 128 * 1024 * 1024
const script = fileURLToPath(new URL('./runtime/bridge.py', import.meta.url))
const cleanHeaders = new Set([
  'accept', 'content-type', 'content-encoding', 'user-agent', 'openai-beta', 'originator',
  'session-id', 'session_id', 'thread-id', 'thread_id', 'conversation_id', 'x-session-id',
  'x-conversation-id', 'x-openai-session-id', 'x-client-request-id', 'x-openai-subagent',
  'x-codex-window-id', 'x-codex-turn-metadata', 'x-codex-turn-state', 'x-openai-client-metadata',
  'x-magpie-session', 'x-magpie-subagent', 'x-magpie-parent-subagent',
])

export const _internal = { cleanHeaders }
let worker

function getWorker(python) {
  if (worker) return worker
  const ipc = randomBytes(32).toString('hex')
  const env = {}
  for (const [k, v] of Object.entries(process.env)) {
    if (/^(path|systemroot|windir|systemdrive|comspec|pathext|temp|tmp|tmpdir|home|userprofile|appdata|localappdata|lang|lc_all|ssl_cert_file|ssl_cert_dir|pirten_compact_keyruo_key|pirten_compact_encoding_dir)$/i.test(k)) env[k] = v
  }
  env.PIRTEN_COMPACT_IPC = ipc
  const ready = new Promise((resolve, reject) => {
    const child = spawn(python, ['-B', script, '--worker'], {
      env, stdio: ['pipe', 'pipe', 'ignore'], windowsHide: true,
    })
    const stop = () => {
      if (worker === ready) worker = undefined
      clearTimeout(timer)
    }
    const fail = () => {
      stop()
      child.kill()
      reject(new Error('Pirten compact worker could not start. Configure a Python 3.7+ executable.'))
    }
    const timer = setTimeout(fail, 15_000)
    child.once('error', fail)
    child.once('exit', (code) => {
      stop()
      reject(new Error(`Pirten compact worker exited (${code ?? 'signal'})`))
    })
    child.stdin.on('error', () => {})
    let data = ''
    child.stdout.setEncoding('utf8')
    child.stdout.on('data', chunk => {
      data += chunk
      if (data.length > 1024) return fail()
      const end = data.indexOf('\n')
      if (end < 0) return
      child.stdout.removeAllListeners('data')
      child.stdout.resume()
      try {
        const { port } = JSON.parse(data.slice(0, end))
        if (!Number.isInteger(port) || port < 1 || port > 65535) return fail()
        clearTimeout(timer)
        resolve({ url: `http://127.0.0.1:${port}/v1/responses`, ipc })
      } catch {
        fail()
      }
    })
    // The open stdin pipe ties the worker to the plugin host. Do not retain an
    // otherwise exiting host just because the lazily started worker is idle.
    child.unref()
    child.stdin.unref?.()
    child.stdout.unref?.()
  })
  worker = ready
  return ready
}

function fault(status, message) {
  return Response.json({ error: { message, type: 'pirten_compact_error' } }, { status })
}

async function collect(request) {
  if (!request.body) return new Uint8Array()
  const reader = request.body.getReader()
  let length = 0
  const chunks = []
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      length += value.byteLength
      if (length > MAX_BODY) {
        await reader.cancel()
        return null
      }
      chunks.push(value)
    }
  } finally {
    reader.releaseLock()
  }
  const body = new Uint8Array(length)
  let offset = 0
  for (const chunk of chunks) {
    body.set(chunk, offset)
    offset += chunk.byteLength
  }
  return body
}

export const PirtenCompact = async (_input, options) => {
  const python = typeof options?.python === 'string' && options.python.trim()
    ? options.python.trim() : process.platform === 'win32' ? 'python' : 'python3'
  return {
    config: async cfg => {
      cfg.provider ??= {}
      cfg.provider[PROVIDER] = {
        ...cfg.provider[PROVIDER],
        name: 'Pirten Astra Compact', npm: '@ai-sdk/openai', api: DECLARED_UPSTREAM,
        passthrough: true,
        models: {
          [MODEL]: {
            name: 'GPT-6.3 Astra (Pirten Compact)',
            id: MODEL, limit: { context: WINDOW, output: OUTPUT },
            tool_call: true, reasoning: true, attachment: true,
            modalities: { input: ['text', 'image'], output: ['text'] },
            variants: { low: {}, medium: {}, high: {}, xhigh: {} },
          },
        },
      }
    },
    'chat.headers': async (input, output) => {
      const provider = input?.model?.providerID ?? input?.provider?.info?.id
      if (provider !== PROVIDER || !input?.sessionID) return
      // OpenCode asks this hook directly; Magpie also supplies its own stable
      // X-Magpie-Session. Keep the client-visible session unchanged either way.
      output.headers['x-session-id'] = String(input.sessionID)
    },
    auth: {
      provider: PROVIDER,
      methods: [{ type: 'api', label: 'Pirten API key' }],
      async loader(getAuth) {
        const auth = await getAuth()
        if (auth?.type !== 'api' || !auth.key) return {}
        return {
          baseURL: DECLARED_UPSTREAM,
          apiKey: auth.key,
          async fetch(input, init) {
            const request = new Request(input, init)
            const url = new URL(request.url)
            if (request.method !== 'POST' || !['/v1/responses', '/responses'].includes(url.pathname)) {
              return fault(405, 'Pirten Compact accepts only POST /v1/responses')
            }
            const body = await collect(request)
            if (!body) return fault(413, 'Request exceeds 128 MiB')
            const { url: local, ipc } = await getWorker(python)
            const headers = new Headers()
            for (const [k, v] of request.headers) if (cleanHeaders.has(k)) headers.set(k, v)
            headers.set('authorization', `Bearer ${auth.key}`)
            headers.set('x-pirten-compact-ipc', ipc)
            return fetch(local, { method: 'POST', headers, body, signal: request.signal, redirect: 'error' })
          },
        }
      },
    },
  }
}

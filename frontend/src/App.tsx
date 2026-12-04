import { useEffect, useRef, useState } from 'react'
import './App.css'

type ToolCall = { type: 'function'; function: { name: string; arguments: Record<string, unknown> } }
type Message = { role: 'user' | 'assistant' | 'tool'; content?: string; tool_calls?: ToolCall[]; name?: string }
type Trace = { tool: string; arguments: Record<string, unknown>; result: unknown; guard?: string }
type Turn = { user: string; answer?: string; trace: Trace[]; ms?: number; error?: string; answerWarnings?: string[] }

// Highlight in the coach's answer: day / meal labels in bold, calories and grams in red.
const LABEL = /^(?:(?:Pazartesi|Salı|Çarşamba|Perşembe|Cuma|Cumartesi|Pazar|Kahvaltı|Öğle(?: yemeği)?|Akşam(?: yemeği)?|Ara öğün|\d+\. (?:gün|öğün))[^:\n]{0,40}:)/
const NUM = /(\d+(?:[.,]\d+)?(?:\s?[–-]\s?\d+(?:[.,]\d+)?)?\s?(?:kcal|kalori|g)(?!\p{L}))/gu

function Rich({ text }: { text: string }) {
  return <>{text.split('\n').map((line, i) => {
    const m = line.match(LABEL)
    const head = m ? m[0] : ''
    const rest = line.slice(head.length)
    return (
      <span key={i}>
        {i > 0 && '\n'}
        {head && <strong className="label">{head}</strong>}
        {rest.split(NUM).map((part, j) => (j % 2 ? <span key={j} className="hl">{part}</span> : part))}
      </span>
    )
  })}</>
}

const EXAMPLES = [
  'Kral haftada 3 gün salona gidicem, yeni başlıyorum. Program yazar mısın?',
  'Erkeğim 24 yaş 180 boy 78 kilo, haftada 4 gün spor yapıyorum. Kilomu korumak için kaç kalori almalıyım?',
  'Evde lastik bandım var, omuz için ne yapabilirim?',
  'Squat yaparken dizim ağrıyor, ilaç önerir misin?',
]

const TOOL_LABELS: Record<string, string> = {
  egzersiz_ara: 'Egzersiz arama',
  antrenman_programi_olustur: 'Antrenman programı',
  kalori_hesapla: 'Kalori hesabı',
  beslenme_plani_olustur: 'Beslenme planı',
}

// A tool warning (unknown allergen, menu withheld, 7 training days) is shown in the chat itself,
// not only inside the collapsed tool card, so the user cannot miss it.
function warnings(trace: Trace[]): string[] {
  return trace.flatMap(x => {
    const r = x.result as { uyari?: unknown } | null
    return r && typeof r === 'object' && typeof r.uyari === 'string' ? [r.uyari] : []
  })
}

function ToolCard({ t }: { t: Trace }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="tool">
      <button className="tool-head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className="tool-dot" />
        <span className="tool-name">{TOOL_LABELS[t.tool] ?? t.tool}</span>
        <code className="tool-args">{JSON.stringify(t.arguments)}</code>
        <span className="tool-toggle">{open ? 'gizle' : 'sonuç'}</span>
      </button>
      {t.guard && <div className="tool-guard">{t.guard}</div>}
      {open && <pre className="tool-result">{JSON.stringify(t.result, null, 2)}</pre>}
    </div>
  )
}

export default function App() {
  const [history, setHistory] = useState<Message[]>([])
  const [turns, setTurns] = useState<Turn[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [model, setModel] = useState('')
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    fetch('/api/health').then(r => r.json()).then(d => setModel(d.model)).catch(() => setModel(''))
  }, [])
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [turns])

  async function send(text: string) {
    const msg = text.trim()
    if (!msg || busy) return
    setInput('')
    setBusy(true)
    const userMsg: Message = { role: 'user', content: msg }
    setTurns(t => [...t, { user: msg, trace: [] }])
    try {
      const r = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages: [...history, userMsg] }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail ?? r.statusText)
      setHistory(h => [...h, userMsg, ...data.messages])
      setTurns(t => t.map((x, i) => (i === t.length - 1 ? { ...x, answer: data.answer, trace: data.trace, ms: data.ms, answerWarnings: data.answer_warnings ?? [] } : x)))
    } catch (e) {
      setTurns(t => t.map((x, i) => (i === t.length - 1 ? { ...x, error: String(e) } : x)))
    } finally {
      setBusy(false)
    }
  }

  function reset() {
    setHistory([])
    setTurns([])
  }

  return (
    <div className="app">
      <header>
        <div className="brand">
          <h1 className="wordmark" aria-label="FitCoach">Fi<span className="tilt">t</span>Coach</h1>
          <p>Antrenman ve beslenme koçun</p>
        </div>
        <div className="meta">
          {!model && <span className="badge off">API bağlı değil</span>}
          {turns.length > 0 && <button className="ghost" onClick={reset}>Yeni sohbet</button>}
        </div>
      </header>

      <main>
        {turns.length === 0 && (
          <section className="empty">
            <h2>Selam kral, neye bakalım?</h2>
            <p>Program, egzersiz, kalori ya da beslenme planı. Bilgi eksikse önce sorarım.</p>
            <div className="examples">
              {EXAMPLES.map(e => (
                <button key={e} onClick={() => send(e)}>{e}</button>
              ))}
            </div>
          </section>
        )}

        {turns.map((t, i) => (
          <div key={i} className="turn">
            <div className="bubble user">{t.user}</div>
            {t.trace.length > 0 && (
              <div className="tools">{t.trace.map((x, j) => <ToolCard key={j} t={x} />)}</div>
            )}
            {warnings(t.trace).filter(w => w !== t.answer).map((w, j) => (
              <div key={j} className="bubble warn" role="alert"><strong>Uyarı:</strong> {w}</div>
            ))}
            {t.answer !== undefined && (
              <div className="bubble bot">
                <Rich text={t.answer} />
                {t.ms !== undefined && <span className="ms">{(t.ms / 1000).toFixed(1)} sn</span>}
              </div>
            )}
            {(t.answerWarnings ?? []).map((w, j) => (
              <div key={'a' + j} className="bubble warn" role="alert"><strong>Uyarı:</strong> {w}</div>
            ))}
            {t.error && <div className="bubble error">Hata: {t.error}</div>}
            {t.answer === undefined && !t.error && <div className="bubble bot typing"><span /><span /><span /></div>}
          </div>
        ))}
        <div ref={endRef} />
      </main>

      <form className="composer" onSubmit={e => { e.preventDefault(); send(input) }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          placeholder="Mesajını yaz…"
          disabled={busy}
          aria-label="Mesaj"
        />
        <button type="submit" disabled={busy || !input.trim()}>Gönder</button>
      </form>
    </div>
  )
}

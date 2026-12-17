import { ChangeEvent, DragEvent, useEffect, useRef, useState } from 'react'

type Person = {
  personId: string
  name: string
  occupation: string
  score: number
  portraitUrl: string
  explanation: string
  sources: [{ title: string; url: string; checkedAt: string }]
}

type SearchResult = { gallerySize: number; results: Person[] }
type SavedPerson = { id: string; name: string; score: number }

const collectionKey = 'lookalike-collection'
const maxSize = 10 * 1024 * 1024
const allowed = ['image/jpeg', 'image/png', 'image/webp']
const tones = ['amber', 'blue', 'violet']
const formatScore = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 })

function readCollection(): SavedPerson[] {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(collectionKey) ?? '[]')
    if (!Array.isArray(stored)) return []
    return stored.filter((person): person is SavedPerson =>
      person && typeof person.id === 'string' && typeof person.name === 'string'
      && typeof person.score === 'number' && Number.isFinite(person.score),
    )
  } catch {
    return []
  }
}

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [error, setError] = useState('')
  const [status, setStatus] = useState<'idle' | 'ready' | 'loading' | 'done'>('idle')
  const [result, setResult] = useState<SearchResult | null>(null)
  const [source, setSource] = useState<Person | null>(null)
  const [saved, setSaved] = useState(false)
  const [collection, setCollection] = useState(readCollection)
  const [saveError, setSaveError] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const requestRef = useRef<AbortController | null>(null)
  const sourceDialog = useRef<HTMLDialogElement>(null)

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])
  useEffect(() => () => requestRef.current?.abort(), [])
  useEffect(() => {
    const dialog = sourceDialog.current
    if (!source || !dialog) return
    dialog.showModal()
    return () => dialog.close()
  }, [source])

  const validate = (next: File) => {
    if (!allowed.includes(next.type)) return 'Поддерживаются только JPG, PNG и WebP.'
    if (next.size > maxSize) return 'Файл больше 10 МБ. Выберите изображение меньшего размера.'
    return ''
  }

  const chooseFile = (next?: File) => {
    if (!next) return
    const message = validate(next)
    if (message) {
      setError(message)
      return
    }
    requestRef.current?.abort()
    requestRef.current = null
    setFile(next)
    setPreview(URL.createObjectURL(next))
    setError('')
    setSaved(false)
    setSaveError('')
    setResult(null)
    setSource(null)
    setStatus('ready')
  }

  const onFile = (event: ChangeEvent<HTMLInputElement>) => chooseFile(event.target.files?.[0])
  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    chooseFile(event.dataTransfer.files?.[0])
  }

  const clear = () => {
    requestRef.current?.abort()
    requestRef.current = null
    setFile(null)
    setPreview('')
    setError('')
    setSaved(false)
    setSaveError('')
    setResult(null)
    setSource(null)
    setStatus('idle')
    if (inputRef.current) inputRef.current.value = ''
  }

  const search = async () => {
    if (!file || requestRef.current) return
    const controller = new AbortController()
    requestRef.current = controller
    const body = new FormData()
    body.append('image', file)
    setError('')
    setResult(null)
    setSaved(false)
    setSaveError('')
    setStatus('loading')
    try {
      const response = await fetch('/api/v1/search', { method: 'POST', body, signal: controller.signal })
      const data: SearchResult | { message: string } | null = await response.json().catch(() => null)
      if (requestRef.current !== controller) return
      if (!response.ok || !data || !('results' in data)) {
        setError(data && 'message' in data ? data.message : 'Сервис поиска недоступен. Попробуйте ещё раз.')
        setStatus('ready')
        return
      }
      setResult(data)
      setStatus('done')
    } catch {
      if (requestRef.current !== controller || controller.signal.aborted) return
      setError('Не удалось подключиться к сервису поиска. Попробуйте ещё раз.')
      setStatus('ready')
    } finally {
      if (requestRef.current === controller) requestRef.current = null
    }
  }

  const saveCollection = () => {
    if (!result?.results.length) return
    const next = result.results.map(({ personId, name, score }) => ({ id: personId, name, score }))
    try {
      localStorage.setItem(collectionKey, JSON.stringify(next))
      setCollection(next)
      setSaveError('')
      setSaved(true)
    } catch {
      setSaveError('Браузер не смог сохранить подборку. Проверьте настройки хранения данных.')
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="LookAlike — на главную">
          <span className="brand-mark" aria-hidden="true">L</span>
          <span>LookAlike</span>
        </a>
        <nav aria-label="Основная навигация">
          <a href="#how">Как это работает</a>
          <a href="#safety">Ограничения</a>
          <span className="prototype-badge">Прототип</span>
        </nav>
      </header>

      <main id="top">
        <section className="hero">
          <div className="hero-copy">
            <p className="eyebrow">Визуальные референсы для кастинга</p>
            <h1>Найдите публичных людей с похожим <em>типажом</em></h1>
            <p className="lead">Загрузите портрет — получите подборку визуальных референсов со ссылками на источники.</p>
            <div className="trust-row">
              <span><b>01</b> Только публичные персоны</span>
              <span><b>02</b> Поиск по фотографии</span>
              <span><b>03</b> Фото не сохраняется</span>
            </div>
          </div>
          <div className="hero-orbit" aria-hidden="true">
            <div className="orbit-ring ring-one" />
            <div className="orbit-ring ring-two" />
            <div className="orbit-face">?</div>
            <span className="orbit-chip chip-one">форма лица</span>
            <span className="orbit-chip chip-two">причёска</span>
            <span className="orbit-chip chip-three">черты</span>
          </div>
        </section>

        <section className="workspace" aria-labelledby="upload-title">
          <div className="section-heading">
            <span className="section-number">01</span>
            <div><p className="eyebrow">Начните поиск</p><h2 id="upload-title">Загрузите портрет</h2></div>
            <p>Лучше всего работает фото анфас, с одним лицом и хорошим освещением.</p>
          </div>

          <div className="upload-layout">
            <label className={`dropzone ${preview ? 'has-preview' : ''}`} onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
              <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp" onChange={onFile} />
              {preview ? (
                <img src={preview} alt="Предпросмотр выбранного портрета" />
              ) : (
                <div className="drop-content">
                  <span className="upload-icon" aria-hidden="true">↥</span>
                  <strong>Перетащите фото сюда</strong>
                  <span>или нажмите, чтобы выбрать файл</span>
                  <small>JPG, PNG или WebP · до 10 МБ</small>
                </div>
              )}
            </label>

            <div className="upload-panel">
              {file ? (
                <>
                  <p className="panel-label">Выбранный файл</p>
                  <div className="file-row"><span className="file-icon">IMG</span><div><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} МБ · готово к анализу</small></div></div>
                  <div className="privacy-note"><span>◈</span><p><strong>Локальное превью</strong><br />Фото отправится на анализ после нажатия кнопки.</p></div>
                  <button className="primary-button" onClick={search} disabled={status === 'loading'}>{status === 'loading' ? 'Анализируем…' : 'Найти похожих'}<span>→</span></button>
                  <button className="text-button" onClick={clear}>Удалить и выбрать другое фото</button>
                </>
              ) : (
                <>
                  <p className="panel-label">Что вы получите</p>
                  <ol className="benefits">
                    <li><span>1</span><div><strong>Короткую подборку</strong><p>До пяти релевантных публичных персон.</p></div></li>
                    <li><span>2</span><div><strong>Визуальное сходство</strong><p>Карточки упорядочены по близости портретов.</p></div></li>
                    <li><span>3</span><div><strong>Проверяемые источники</strong><p>Ссылка и дата проверки для каждой карточки.</p></div></li>
                  </ol>
                </>
              )}
            </div>
          </div>
          {error && <p className="error-message" role="alert">{error}</p>}
        </section>

        {status === 'loading' && (
          <section className="analysis" aria-live="polite">
            <div className="spinner"><span /></div>
            <p className="eyebrow">Анализ изображения</p>
            <h2>Ищем похожие типажи</h2>
            <div className="progress is-loading" aria-hidden="true"><span /></div>
          </section>
        )}

        {status === 'done' && result && (
          <section className="results" aria-live="polite">
            <div className="section-heading result-heading">
              <span className="section-number">02</span>
              <div><p className="eyebrow">Результат поиска</p><h2>Ближайшие портреты</h2></div>
              <p>Результаты из текущего корпуса по убыванию балла сходства.</p>
            </div>
            <div className="summary-card"><span>✦</span><p><strong>Портретов в корпусе:</strong> {result.gallerySize}</p></div>
            <div className="result-grid">
              {result.results.map((person, index) => (
                <article className="person-card" key={person.personId}>
                  <div className={`portrait ${tones[index % tones.length]}`}>
                    <span>{person.name.split(' ').slice(0, 2).map((word) => word[0]).join('')}</span>
                    <img src={person.portraitUrl} alt={person.name} loading="lazy" onError={(event) => { event.currentTarget.hidden = true }} />
                    <small>#{index + 1}</small>
                  </div>
                  <div className="person-content">
                    <div className="person-title"><div><h3>{person.name}</h3><p>{person.occupation}</p></div><strong>{formatScore.format(person.score)}<small>сходство</small></strong></div>
                    <div className="score-track" aria-hidden="true"><span style={{ width: `${100 * Math.max(0, person.score)}%` }} /></div>
                    <p className="explanation"><strong>Описание архивного портрета</strong><br />{person.explanation}</p>
                    <button className="card-button" onClick={() => setSource(person)}>Источник и детали <span>↗</span></button>
                  </div>
                </article>
              ))}
            </div>
            <div className="result-actions">
              {result.results.length > 0 && <button className="primary-button" onClick={saveCollection}>{saved ? 'Подборка сохранена ✓' : 'Сохранить подборку'}</button>}
              <button className="secondary-button" onClick={clear}>Попробовать другое фото</button>
            </div>
            {saveError && <p className="error-message" role="alert">{saveError}</p>}
          </section>
        )}

        {collection.length > 0 && (
          <details className="saved-collection">
            <summary>Сохранённая подборка</summary>
            <ol>
              {collection.map((person) => (
                <li key={person.id}>{person.name} <strong>{formatScore.format(person.score)}</strong></li>
              ))}
            </ol>
          </details>
        )}

        <section className="how" id="how">
          <div><p className="eyebrow">Под капотом</p><h2>От портрета к подборке</h2></div>
          <div className="how-grid">
            <article><span>01</span><h3>Обработка фото</h3><p>Детектор находит лицо и выделяет область портрета.</p></article>
            <article><span>02</span><h3>Векторный поиск</h3><p>Модель DINOv2 превращает портрет в вектор. Поиск сравнивает его с векторами корпуса.</p></article>
            <article><span>03</span><h3>Источник</h3><p>Каждая карточка ведёт к архиву, где опубликован исходный портрет.</p></article>
          </div>
        </section>

        <section className="safety" id="safety">
          <span className="safety-icon">◎</span>
          <div><p className="eyebrow">Ответственное использование</p><h2>Ищем визуальный референс, а не личность</h2><p>LookAlike не распознаёт людей, не ищет частных лиц и не делает выводов о происхождении, здоровье или характере. Загружайте только фотографии, которые вправе использовать.</p></div>
        </section>
      </main>

      <footer><span>LookAlike · НИРС · ИУ5-53б</span><span>Интерактивный прототип · 2026</span></footer>

      <dialog ref={sourceDialog} className="source-modal" aria-labelledby="source-title"
        onCancel={(event) => {
          event.preventDefault()
          setSource(null)
        }}
        onClick={(event) => {
          if (event.target === event.currentTarget) {
            const bounds = event.currentTarget.getBoundingClientRect()
            if (event.clientX < bounds.left || event.clientX > bounds.right
                || event.clientY < bounds.top || event.clientY > bounds.bottom) setSource(null)
          }
        }}
      >
        {source && (
          <>
            <button className="close-button" onClick={() => setSource(null)} aria-label="Закрыть" autoFocus>×</button>
            <p className="eyebrow">Источник результата</p>
            <h2 id="source-title">{source.name}</h2>
            <p>{source.explanation}</p>
            <dl><div><dt>Документ</dt><dd>{source.sources[0].title}</dd></div><div><dt>Проверен</dt><dd>{source.sources[0].checkedAt}</dd></div></dl>
            <a className="primary-button link-button" href={source.sources[0].url} target="_blank" rel="noreferrer">Открыть источник <span>↗</span></a>
          </>
        )}
      </dialog>
    </div>
  )
}

export default App

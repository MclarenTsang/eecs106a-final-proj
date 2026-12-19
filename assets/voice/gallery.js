(() => {
  'use strict'

  const examples = window.voiceExamples
  const gallery = document.querySelector('.voice-gallery')
  if (!gallery) return

  const clips = window.voiceClips || []
  const items = [...clips, ...examples.filter(ex => !clips.some(clip => clip.id === ex.id))]
  const asset = 'assets/voice/'
  const number = n => String(n).padStart(2, '0')
  const hash = item => '#voice-' + item.id
  function element(tag, className, text) {
    const node = document.createElement(tag)
    if (className) node.className = className
    if (text) node.textContent = text
    return node
  }

  const stage = element('div', 'vc-stage')
  const panel = element('div', 'vc-panel')
  panel.setAttribute('aria-live', 'polite')
  panel.setAttribute('aria-atomic', 'true')
  const list = element('div', 'vc-list')
  const heading = element('div', 'vc-heading')
  const count = element('span', 'vc-count')
  const select = element('select', 'vc-select')
  select.setAttribute('aria-label', 'Choose a voice command')
  const previous = element('a', 'vc-arrow', '←')
  const next = element('a', 'vc-arrow', '→')
  previous.setAttribute('aria-label', 'Previous voice command')
  next.setAttribute('aria-label', 'Next voice command')
  const label = element('span', 'vc-label')
  heading.append(label, count, previous, next)
  const menu = element('div', 'vc-menu')
  menu.append(heading, select, list)
  const memoryLink = element('a', 'vc-memory', 'How EVE remembers a conversation →')
  memoryLink.href = gallery.id === 'voice' ? '#memory' : 'voice.html#memory'
  menu.append(memoryLink)
  const links = items.map((item, i) => {
    const marker = element('span', 'vc-anchor')
    marker.id = hash(item).slice(1)
    gallery.append(marker)
    const link = element('a', 'vc-link')
    link.href = hash(item)
    const icon = element('span', item.file ? 'vc-play' : 'vc-wave')
    icon.setAttribute('aria-label', item.file ? 'Video' : 'Example')
    icon.setAttribute('role', 'img')
    link.append(element('span', 'vc-num', number(i + 1)), element('span', '', item.title), icon)
    list.append(link)
    select.add(new Option(number(i + 1) + '   ' + item.title + (item.file ? '  ·  Video' : ''), hash(item)))
    return link
  })
  gallery.querySelector('p')?.remove()
  stage.append(panel)
  gallery.append(menu, stage)
  select.addEventListener('change', () => { location.hash = select.value })

  function line(speaker, text) {
    const block = element('div', speaker === 'You' ? 'vc-line vc-you' : 'vc-line')
    block.append(element('span', 'vc-speaker', speaker), element('div', '', '“' + text + '”'))
    return block
  }

  function example(item) {
    const card = element('div', 'vc-card')
    const portrait = element('img', 'vc-portrait')
    portrait.src = 'assets/reachy.png'
    portrait.alt = ''
    const dialogue = element('div', 'vc-dialogue')
    dialogue.append(line('You', item.command), line('EVE', item.reply))
    if (item.follow) dialogue.append(line('You', item.follow), line('EVE', item.answer))
    if (item.update) dialogue.append(line('EVE · During the drive', item.update))
    card.append(portrait, dialogue)
    return card
  }

  function recording(item) {
    const video = element('video', 'vc-video')
    video.controls = true
    video.playsInline = true
    video.preload = 'metadata'
    video.setAttribute('aria-label', item.title)
    if (item.poster) video.poster = asset + encodeURIComponent(item.poster)
    if (item.captions) {
      const track = element('track')
      track.kind = 'captions'
      track.label = 'English'
      track.srclang = 'en'
      track.src = asset + encodeURIComponent(item.captions)
      track.default = true
      video.append(track)
    }
    video.addEventListener('error', () => {
      const message = element('p', 'vc-error', 'This video could not play here. ')
      const link = element('a', '', 'Open the recording')
      link.href = video.src
      message.append(link)
      video.replaceWith(message)
    })
    video.src = asset + encodeURIComponent(item.file)
    return video
  }

  let current = -1
  function show(index) {
    if (index === current) return
    current = index
    const item = items[index]
    const video = panel.querySelector('video')
    if (video) video.pause()
    const caption = element('div', 'vc-caption')
    caption.append(element(gallery.id === 'voice' ? 'h2' : 'h3', '', item.title))
    if (item.file && item.command) caption.append(element('p', 'vc-spoken', '“' + item.command + '”'))
    caption.append(element('p', '', item.note))
    if (item.file && item.transcript) {
      const details = element('details', 'vc-transcript')
      details.append(element('summary', '', 'Read transcript'), element('p', '', item.transcript))
      caption.append(details)
    }
    panel.replaceChildren(item.file ? recording(item) : example(item), caption)
    label.textContent = item.file ? 'Video demo' : 'Command example'
    count.textContent = number(index + 1) + ' / ' + number(items.length)
    previous.href = hash(items[(index + items.length - 1) % items.length])
    next.href = hash(items[(index + 1) % items.length])
    select.value = hash(item)
    links.forEach((link, i) => {
      if (index === i) link.setAttribute('aria-current', 'true')
      else link.removeAttribute('aria-current')
    })
    const link = links[index]
    if (link.offsetTop < list.scrollTop || link.offsetTop + link.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = link.offsetTop - (list.clientHeight - link.offsetHeight) / 2
  }

  function sync() {
    const index = items.findIndex(item => hash(item) === location.hash)
    if (index >= 0 || current < 0 || location.hash === '#voice') show(Math.max(0, index))
  }
  window.addEventListener('hashchange', sync)
  sync()
})()

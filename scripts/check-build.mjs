import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { load } from 'cheerio'
import { getLectures } from '../docs/lecture-catalog.mjs'
import { readLectureSource } from './lecture-source.mjs'

const dist = fileURLToPath(new URL('../docs/.vitepress/dist/', import.meta.url))
const root = new URL(process.env.SITE_BASE || '/', 'https://kb.invalid')
const entries = await readdir(dist, { recursive: true, withFileTypes: true })
const files = new Set(entries.filter(file => file.isFile())
  .map(file => relative(dist, join(file.parentPath, file.name)).replaceAll('\\', '/')))
const documents = new Map()
for (const file of files) {
  if (!file.endsWith('.html')) continue
  documents.set(file, load(await readFile(join(dist, file), 'utf8')))
}
assert(documents.has('index.html'), 'Missing built home page')

let checks = 0
for (const [file, $] of documents) {
  const page = new URL(file, root)
  assert(!$('merror, mjx-merror, [data-mml-node="merror"]').length, 'Math render error: ' + file)
  for (const element of $('a[href], img[src], script[src], link[href]').toArray()) {
    const href = $(element).attr('href') ?? $(element).attr('src')
    const url = new URL(href, page)
    if (url.origin !== root.origin) continue
    assert(url.pathname.startsWith(root.pathname), 'URL outside configured base: ' + href)
    const path = decodeURIComponent(url.pathname.slice(root.pathname.length))
    const target = !path || path.endsWith('/') ? path + 'index.html' : path
    assert(files.has(target), 'Broken link in ' + file + ': ' + href)
    if (url.hash && documents.has(target)) {
      const targetDoc = documents.get(target)
      assert(targetDoc('[id]').toArray().some(node => targetDoc(node).attr('id') === decodeURIComponent(url.hash.slice(1))),
        'Missing anchor in ' + file + ': ' + href)
    }
    checks++
  }
}
const catalog = JSON.parse(await readFile(new URL('../docs/catalog.json', import.meta.url), 'utf8'))
const lectures = getLectures(catalog)
const lecturePage = lecture => lecture.link.slice(1) + '.html'
const expectedPages = lectures.map(lecturePage)
const hrefs = expectedPages.map(file => root.pathname + file)
const home = documents.get('index.html')
assert.deepEqual(home('main ul a').map((_, node) => home(node).attr('href')).get(),
  hrefs, 'Incorrect lecture order on home page')

for (const [index, lecture] of lectures.entries()) {
  const file = expectedPages[index]
  const $ = documents.get(file)
  assert($, 'Missing lecture: ' + file)
  const { headings } = await readLectureSource(lecture.file)
  assert.deepEqual($('main h2, main h3, main h4, main h5, main h6').toArray().map(node => Number(node.name[1])),
    headings.map(heading => heading.depth + 1), 'Source heading structure changed: ' + file)
  assert.deepEqual($('.VPSidebar a[href]').map((_, node) => $(node).attr('href')).get(),
    hrefs, 'Incorrect lecture order in sidebar: ' + file)
  assert.equal($('.pager-link.prev').attr('href'), hrefs[index - 1], 'Incorrect previous lecture: ' + file)
  assert.equal($('.pager-link.next').attr('href'), hrefs[index + 1], 'Incorrect next lecture: ' + file)
}
assert(![...files].some(file => file.startsWith('sources/') && file.endsWith('.pdf')), 'Obsolete PDF was published')
assert.deepEqual([...documents.keys()].sort(),
  ['404.html', 'index.html', 'review/sources.html', ...expectedPages].sort(),
  'Unexpected pages were published')
console.log('Verified ' + lectures.length + ' lecture pages, source sections, lecture pagination, and ' +
  checks + ' internal links and resources.')

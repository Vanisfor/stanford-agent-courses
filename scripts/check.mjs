import assert from 'node:assert/strict'
import { readFile, readdir } from 'node:fs/promises'
import { readLectureSource } from './lecture-source.mjs'

const { sources } = JSON.parse(await readFile(new URL('../docs/catalog.json', import.meta.url), 'utf8'))
const files = new Set()
const lectureNumbers = new Set()
let headings = 0

for (const [id, source] of Object.entries(sources)) {
  assert(/^l\d+$/.test(id) && Number(id.slice(1)) === source.lecture, 'Invalid lecture ID: ' + id)
  assert(Number.isSafeInteger(source.lecture) && source.lecture > 0, 'Invalid lecture number: ' + id)
  assert(!lectureNumbers.has(source.lecture), 'Duplicate lecture number: ' + source.lecture)
  assert(!files.has(source.file), 'Source assigned to multiple lectures: ' + source.file)
  assert(source.title?.trim(), 'Missing lecture title: ' + id)
  lectureNumbers.add(source.lecture)
  files.add(source.file)
  headings += (await readLectureSource(source.file)).headings.length
}

const originals = await readdir(new URL('../课程精讲/', import.meta.url), { withFileTypes: true })
for (const file of originals) {
  if (file.isFile() && file.name.toLowerCase().endsWith('.md')) {
    assert(files.has(file.name), 'Markdown lecture missing from catalog: ' + file.name)
  }
}
console.log('Verified ' + files.size + ' Markdown lectures and ' + headings + ' source headings.')

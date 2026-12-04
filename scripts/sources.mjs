import assert from 'node:assert/strict'
import { mkdir, readFile, readdir, unlink, writeFile } from 'node:fs/promises'
import { readLectureSource } from './lecture-source.mjs'

const { sources } = JSON.parse(await readFile(new URL('../docs/catalog.json', import.meta.url), 'utf8'))
const output = new URL('../docs/lectures/', import.meta.url)
await mkdir(output, { recursive: true })

for (const [id, source] of Object.entries(sources)) {
  assert(/^l\d+$/.test(id), 'Invalid lecture ID: ' + id)
  const { markdown } = await readLectureSource(source.file)
  const page = '# ' + source.title + '\n\n原稿为 `课程精讲/' + source.file + '`。\n\n' + markdown + '\n'
  await writeFile(new URL(id + '.md', output), page)
}

for (const filename of await readdir(output)) {
  if (/^l\d+\.md$/.test(filename) && !Object.hasOwn(sources, filename.slice(0, -3))) {
    await unlink(new URL(filename, output))
  }
}

import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'

const sourceRoot = new URL('../课程精讲/', import.meta.url)
const figures = {
  'activation_functions.png': 'activation-curves.png',
  'cross_entropy_curve.png': 'cross-entropy.png'
}

export async function readLectureSource(file) {
  assert(/^[^/\\:]+\.md$/i.test(file), 'Invalid lecture Markdown filename: ' + file)
  const raw = await readFile(new URL(encodeURIComponent(file), sourceRoot), 'utf8')
  const content = raw.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n')
    .replace(/^---\n[\s\S]*?\n---\n/, '')
  const headings = []
  const lines = []
  let fence = ''
  let displayMath = false

  for (const line of content.split('\n')) {
    const marker = line.match(/^ {0,3}([`~]{3,})/)?.[1]
    if (marker) {
      if (!fence) fence = marker
      else if (marker[0] === fence[0] && marker.length >= fence.length && line.trim() === marker) fence = ''
      lines.push(line)
      continue
    }
    if (fence) {
      lines.push(line)
      continue
    }

    const trimmed = line.trimEnd()
    if (trimmed.startsWith('$$') && !displayMath) {
      const formula = trimmed.slice(2)
      lines.push('$$')
      if (formula.endsWith('$$')) {
        lines.push(formula.slice(0, -2), '$$')
      } else {
        if (formula) lines.push(formula)
        displayMath = true
      }
      continue
    }
    if (displayMath) {
      if (trimmed.endsWith('$$')) {
        if (trimmed !== '$$') lines.push(trimmed.slice(0, -2))
        lines.push('$$')
        displayMath = false
      } else {
        lines.push(line)
      }
      continue
    }
    if (trimmed === '\\newpage') continue

    const heading = line.match(/^(#{1,5}) (.+)$/)
    if (heading) headings.push({ depth: heading[1].length, text: heading[2] })

    const image = line.match(/^(!\[[^\]]+\])\(cs224n_assets\/([^)/]+)\)(?:\{[^}]+\})?$/)
    if (image && figures[image[2]]) {
      lines.push(image[1] + '(/assets/lecture03/' + figures[image[2]] + ')')
    } else {
      lines.push(heading ? '#' + line : line)
    }
  }

  assert(!fence && !displayMath, 'Unclosed code or math block in ' + file)
  assert(headings.length, 'No sections in lecture Markdown: ' + file)
  return { markdown: lines.join('\n').trim(), headings }
}

export function getLectures({ sources }) {
  return Object.entries(sources)
    .map(([id, source]) => ({ ...source, link: '/lectures/' + id }))
    .sort((a, b) => a.lecture - b.lecture)
}

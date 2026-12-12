import { describe, expect, it } from 'vitest'
import { formatBytes, formatLocation, splitAnswer } from './format'

describe('splitAnswer', () => {
  it('splits text and citation markers', () => {
    expect(splitAnswer('Chlorine was low [1][2]. Done.')).toEqual([
      { kind: 'text', text: 'Chlorine was low ' },
      { kind: 'cite', source: 1 },
      { kind: 'cite', source: 2 },
      { kind: 'text', text: '. Done.' },
    ])
  })

  it('handles Bangla text and answers without citations', () => {
    expect(splitAnswer('ঢাকা রাজধানী [1]।')).toEqual([
      { kind: 'text', text: 'ঢাকা রাজধানী ' },
      { kind: 'cite', source: 1 },
      { kind: 'text', text: '।' },
    ])
    expect(splitAnswer('No sources.')).toEqual([{ kind: 'text', text: 'No sources.' }])
  })
})

describe('formatLocation', () => {
  const base = { document_name: 'report.pdf', page_start: 3, page_end: 3, page_numbering: 'exact' }

  it('formats exact, approximate, ranged and page-less locations', () => {
    expect(formatLocation(base)).toBe('report.pdf · p. 3')
    expect(formatLocation({ ...base, page_end: 4 })).toBe('report.pdf · pp. 3–4')
    expect(formatLocation({ ...base, page_numbering: 'approximate' })).toBe('report.pdf · ~p. 3')
    expect(formatLocation({ ...base, document_name: 'a.txt', page_numbering: 'none' })).toBe('a.txt')
  })
})

describe('formatBytes', () => {
  it('uses human units', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(2048)).toBe('2 KB')
    expect(formatBytes(3 * 1024 * 1024)).toBe('3.0 MB')
  })
})

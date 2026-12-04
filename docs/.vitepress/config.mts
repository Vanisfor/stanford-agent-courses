import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'
import catalog from '../catalog.json'
import { getLectures } from '../lecture-catalog.mjs'

const lectures = getLectures(catalog)
const lectureLink = (lecture: { title: string; link: string }) => '[' + lecture.title + '](' + lecture.link + '.md)'
const lectureContents = lectures.map(lecture => '- ' + lectureLink(lecture)).join('\n')
const lectureSources = lectures.map(lecture =>
  '- ' + lectureLink(lecture) + ' · ' + String.fromCharCode(96) + lecture.file + String.fromCharCode(96)
).join('\n')

function tokenize(text: string) {
  const segmenter = new Intl.Segmenter('zh-CN', { granularity: 'word' })
  return Array.from(segmenter.segment(text))
    .filter(token => token.isWordLike)
    .map(token => token.segment)
}

export default withMermaid(defineConfig({
  lang: 'zh-CN',
  title: 'CS224N 知识库',
  description: '从神经网络、反向传播到语言模型与 Transformer 的学习笔记',
  base: process.env.SITE_BASE || '/',
  cleanUrls: false,
  srcExclude: [
    '{attention,gradients,language-models,networks,sequence-models,transformer}/**',
    'review/practice.md'
  ],
  vite: { publicDir: false },
  markdown: {
    math: true,
    config(md) {
      md.core.ruler.before('normalize', 'lecture-catalog', state => {
        state.src = state.src
          .replace('<!-- lecture-contents -->', () => lectureContents)
          .replace('<!-- lecture-sources -->', () => lectureSources)
      })
    }
  },
  mermaid: { securityLevel: 'strict' },
  themeConfig: {
    nav: [
      { text: '讲次目录', link: '/' },
      { text: '原始资料', link: '/review/sources' }
    ],
    sidebar: [{
      text: 'Stanford CS224N',
      items: lectures.map(lecture => ({ text: lecture.title, link: lecture.link }))
    }],
    outline: { level: [2, 3], label: '本页目录' },
    sidebarMenuLabel: '知识目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '切换主题',
    lightModeSwitchTitle: '切换到浅色主题',
    darkModeSwitchTitle: '切换到深色主题',
    docFooter: { prev: '上一篇', next: '下一篇' },
    search: {
      provider: 'local',
      options: {
        miniSearch: { options: { tokenize } },
        translations: {
          button: { buttonText: '搜索知识库', buttonAriaLabel: '搜索知识库' },
          modal: {
            displayDetails: '显示匹配内容',
            resetButtonTitle: '清除搜索',
            backButtonTitle: '关闭搜索',
            noResultsText: '没有匹配内容',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    }
  }
}))

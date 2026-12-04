# CS224N 知识库

https://vanisfor.github.io/stanford-agent-courses/

按 Lecture 编排的中文精讲学习网站。站点源码在 `docs/`，完整结构见[知识目录与信息架构](./知识目录与信息架构.md)。从 `docs/index.md` 进入讲次目录。

## 本地运行

需要 Node.js 22.12 或更新版本。本项目使用 Node.js 24 验证。

```powershell
npm ci
npm run dev
```

打开终端显示的本地地址，默认是 `http://127.0.0.1:5173/`。

```powershell
npm run build
npm run check:build
npm run preview
```

构建结果在 `docs/.vitepress/dist/`。默认预览地址是 `http://127.0.0.1:4173/`。用 `npm run check` 检查讲次登记、Markdown 章节及公式和代码块边界。

## 新增或修订讲义

1. 将讲义 Markdown 放入 `课程精讲/`，在 `docs/catalog.json` 登记讲次 ID（如 `l06`）、编号 `lecture`、显示标题 `title` 和原稿文件名 `file`。
2. 执行 `npm run build` 和 `npm run check:build`，或重新运行 `npm run dev` 预览。首页和侧栏按讲次编号排序，正文标题与章节沿用原稿顺序。
3. 修订已有讲义时，直接编辑 `课程精讲/` 下的文件。重启开发服务器或重新构建后即可看到更新。`docs/lectures/` 是生成目录。

站内原始资料索引标出每讲对应的 Markdown 文件名。讲义中提及的课件页码按原文理解。
讲义插图按讲次放在 `docs/assets/`，在 Markdown 里用 `/assets/讲次/文件名` 引用。

## 部署

静态服务器可直接托管构建目录的内容。部署在 `/notes/` 等子目录时，构建与验证共用同一个路径。

```powershell
$env:SITE_BASE = '/notes/'
npm run build
npm run check:build
npm run preview
```

GitHub Pages 可选 GitHub Actions 作为部署来源，仓库根目录的 [Pages 工作流](./.github/workflows/pages.yml)会在 `main` 推送后构建与部署，也支持手动运行。该工作流需要仓库包含已登记的源 Markdown。每讲以静态网页随站点部署。

## 教学代码

站点构建只需要 Node.js。正文里的 NumPy、PyTorch 代码可在相应 Python 环境执行。MultiHeadAttention 和 MiniGPT 的独立源码位于 `docs/snippets/`，后者需要与前者处于同一目录。Lecture 05 中的 MiniGPT 练习以一次随机数据训练步骤为例。

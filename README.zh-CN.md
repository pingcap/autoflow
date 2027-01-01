<!-- markdownlint-disable MD033 MD041 -->

[English](README.md) | 简体中文

<div align="center">
<h1>AutoFlow</h1>
  <a href='https://www.pingcap.com/tidb-cloud-serverless/?utm_source=tidb.ai&utm_medium=community'>
    <img src="https://raw.githubusercontent.com/pingcap/autoflow/refs/heads/main/docs/public/icon-dark.svg" alt="AutoFlow" width =100 height=100></img>
  </a>

  <a href="https://trendshift.io/repositories/12294" target="_blank"><img src="https://trendshift.io/api/badge/repositories/12294" alt="pingcap%2Fautoflow | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>

  [![Backend Docker Image Version](https://img.shields.io/docker/v/tidbai/backend?sort=semver&arch=amd64&label=tidbai%2Fbackend&color=blue&logo=fastapi)](https://hub.docker.com/r/tidbai/backend)
  [![Frontend Docker Image Version](https://img.shields.io/docker/v/tidbai/frontend?sort=semver&arch=amd64&label=tidbai%2Ffrontend&&color=blue&logo=next.js)](https://hub.docker.com/r/tidbai/frontend)
  [![E2E Status](https://img.shields.io/github/check-runs/pingcap/tidb.ai/main?nameFilter=E2E%20Test&label=e2e)](https://tidb-ai-playwright.vercel.app/)
</div>

> [!WARNING]
> Autoflow 仍处于早期开发阶段。我们正在积极推进它，下一步是将其做成 Python 包，并使其成为 RAG 解决方案，例如 `pip install autoflow-ai`。如果你有任何问题或建议，欢迎在 [Discussion](https://github.com/pingcap/autoflow/discussions) 上联系我们。

## 简介

AutoFlow 是一个开源的图谱 RAG（graph rag，即 graphrag：知识图谱 RAG）知识库工具，构建在 [TiDB Vector](https://www.pingcap.com/ai?utm_source=tidb.ai&utm_medium=community)、[LlamaIndex](https://github.com/run-llama/llama_index) 和 [DSPy](https://github.com/stanfordnlp/dspy) 之上。

- **在线演示**：[https://tidb.ai](https://tidb.ai?utm_source=tidb.ai&utm_medium=community)
- **部署文档**：[部署文档](https://autoflow.tidb.ai/?utm_source=github&utm_medium=tidb.ai)

## 功能特性

1. **Perplexity 风格的对话式搜索页面**：我们的平台内置了先进的网站爬虫，旨在提升你的浏览体验。该爬虫可以轻松遍历官网和文档站点，通过抓取 sitemap URL 确保覆盖全面、搜索流程顺畅。

![Image](https://github.com/user-attachments/assets/50a4e5ce-8b93-446a-8ce7-11ed7844bd1e)

2. **可嵌入的 JavaScript 代码片段**：只需复制并嵌入一段简单的 JavaScript 代码，即可将我们的对话式搜索窗口轻松集成到你的网站中。该小组件通常放置在网站右下角，能够即时回应与产品相关的提问。

![Image](https://github.com/user-attachments/assets/f0dc82db-c14d-4863-a242-c7da3a719568)

## 部署

- [使用 Docker Compose 部署](https://autoflow.tidb.ai/deploy-with-docker)（配置：4 核 CPU、8GB 内存）

  借助可选的本地模型 profile，后端与后台 worker 可以在私有的 Compose 网络上访问 `local-embedding-reranker:5001`。在启用该 profile 之前，请在部署环境的私有 `.env` 中单独设置一个随机的 `SIDECAR_AUTH_TOKEN`。对于基于宿主机的开发，`docker-compose.dev.yml` 会将模型服务发布到 `127.0.0.1:5002`。

## 技术栈

- [TiDB](https://www.pingcap.com/ai?utm_source=tidb.ai&utm_medium=community) – 用于存储对话历史、向量、JSON 和分析数据的数据库
- [LlamaIndex](https://www.llamaindex.ai/) - RAG 框架
- [DSPy](https://github.com/stanfordnlp/dspy) - 用于对基础模型进行编程（而非提示）的框架
- [Next.js](https://nextjs.org/) – 框架
- [Tailwind CSS](https://tailwindcss.com/) – CSS 框架
- [shadcn/ui](https://ui.shadcn.com/) - 设计

## 参与贡献

我们欢迎来自社区的贡献。如果你有兴趣为本项目做贡献，请阅读[贡献指南](/CONTRIBUTING.md)。

## 许可证

AutoFlow 基于 Apache License 2.0 开源。你可以在[这里](https://github.com/pingcap/autoflow/blob/main/LICENSE.txt)找到它。

## 联系方式

你可以通过 [Discord](https://discord.gg/XzSW23Jg9p) 与我们联系。

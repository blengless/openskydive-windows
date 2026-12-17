# OpenSkydive Windows

[中文使用、权限与构建指南](WINDOWS.md) · **v0.1.0 Preview**

OpenSkydive Windows 是一个非官方的 Windows 语音桌面助手。你可以自行填写模型服务地址和 API Key，选择授权窗口或完整桌面，再用语音或文字交代任务。它按轮观察和执行，语音识别在本机完成。此版本发布源码和构建说明。

## 项目来源

- **[OpenSkydive](https://github.com/wr-web/openskydive/tree/5820e04e5dce27c7a410a1370e3ed4cff1e3ea77)**，`wr-web` 的 Apache-2.0 项目，是这个版本的代码底座。本仓库保留 Windows 客户端依赖的上游运行时代码，并区分 Windows 鼠标移动和点击接管，并给 Realtime 添加代理设置。通用模型接入和 Realtime 协议实现已有上游基础。
- **[Vercel agent-desktop](https://github.com/vercel-labs/agent-desktop)**，Windows 客户端使用其 MCP 接口读取、操作和回读窗口控件。它作为独立进程运行，需在本机另行准备。
- **[CC Switch](https://github.com/farion1231/cc-switch) 和 [Codex++](https://github.com/BigPizzaV3/CodexPlusPlus)**，编辑供应商、填写模型服务地址和管理常用模型的交互参考。
- **[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)**、**[Silero VAD](https://github.com/snakers4/silero-vad)** 和 **[Vosk](https://alphacephei.com/vosk/)** 用于本地语音识别及语音活动检测，使用方式见 [Windows 指南](WINDOWS.md#本地语音)。

桌面语音协作的体验目标参考 [OpenAI Skydive](https://openai.com/index/meet-skydive/)。本项目由社区独立开发。

## Windows 版新增功能

- **悬浮控制条与托盘菜单**。用麦克风或快捷键开始连续听写。识别出完整指令后自动交给任务，也可用文字输入。支持暂停、接管和紧急停止。
- **供应商与模型管理**。自填服务地址和 API Key，获取模型列表或手动填写模型 ID。在同一客户端切换多个供应商。根据服务地址和接口响应选用 Chat Completions、Responses 或 Realtime，也可以手动指定。API Key 使用当前 Windows 账户的 DPAPI 加密保存。
- **选择授权范围**。支持观察与教学、指定窗口、自定义和完整桌面。完整桌面可设置逐步确认及鼠标接管行为，运行中可双击 `Esc` 停止。
- **按任务选择执行方式**。已匹配的本机应用可直接启动。检测到 `agent-desktop` 且授权窗口提供可用控件时，通过 MCP 点击、输入、选择或勾选，并回读窗口。需要看画布、定位图像或标注时，可以使用截图和键鼠操作。
- **本地中文听写与日志**。使用 CPU 运行 SenseVoice，可切换 Vosk。可试音、选择麦克风。诊断日志记录听写与任务耗时，也能手写反馈并导出。

## 与 Preview 8 的对比

| 对比项 | Preview 8 | 公开预览版 | 实测差异 |
| --- | --- | --- | --- |
| 解包后的 Windows 应用目录 | 524.123 MiB | 523.550 MiB | 减少 0.573 MiB（0.11%） |
| 额外的 Dexter 动作模型及 CUDA 运行环境 | 可选安装。在测试机占用 13.72 GiB | 已移除，Dexter 占用为 0 | 选择过该组件的测试环境可省去 13.72 GiB |
| 授权窗口的控件点击 | 截图规划每轮发送一张图片 | 一次隔离窗口测试中，真实 MCP 完成点击并回读标题，两个规划回合共使用 0 张截图 | 该测试路径可用控件信息替代截图 |

目录体积按更名前的公开预览构建及 Preview 8 解包目录中的文件字节数求和，和 GitHub 源码压缩包体积无关。Dexter 的数字来自一台测试机的额外安装，独立于应用目录。控件测试使用模拟规划器，可在 [Windows 测试](tests/test_windows_edition.py) 中运行。实际中转站的端到端响应速度、内存占用和中文识别准确率，尚缺同任务、同环境的对照数据。

## 运行与反馈

从源码构建需要 Windows、Python 3.12 和 `uv`。请按 [Windows 构建指南](WINDOWS.md#从源码构建) 准备依赖和听写模型。使用 MCP 控件操作时，确保 `agent-desktop` 在 `PATH` 中，或者设置 `AGENT_DESKTOP_EXE`。配置的模型需要支持相应接口，使用截图功能时需要支持图片输入。

模型服务会收到任务文字及所需的窗口画面或控件信息。此版本支持连续聆听和按句触发，仍采用按轮规划，尚未实现连续音视频全双工或按帧游戏控制。提交问题时请描述授权范围、模型接口和复现步骤，分享日志前先检查并移除敏感内容。

代码采用 [Apache License 2.0](LICENSE)。独立安装的第三方工具及模型适用其各自许可证。

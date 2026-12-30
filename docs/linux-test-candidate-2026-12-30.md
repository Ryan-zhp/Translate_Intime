# Linux 测试候选包记录（2026-12-30）

本文件记录基于当前工作树构建的本机 Linux x86_64 候选包。它用于下一步实机试用，不代表正式发布或全平台验收。

## 构建与检查

- 格式：PyInstaller one-file binary，外层 AppImage type 2。
- AppImage：`dist/SoundFerry-linux-test-x86_64.AppImage`（该目录受 `.gitignore` 保护，不随源码推送）。
- SHA-256：`7d55ed130a1ee310954f703562cf1591983828b17fb84b4a572fa30fc90ec5cc`。
- 自动化：临时 HOME/XDG、Qt offscreen 下 `1702 passed`。
- 静态检查：Ruff check/format、mypy、`uv lock --check`、`git diff --check` 均通过。
- 启动：隔离用户目录的 AppImage offscreen 启动后稳定运行 20 秒；退出码 124 是预期的超时终止。
- 界面：在本机 X11 会话显示主窗口，标题为“声渡 SoundFerry”，窗口 1290×867。截图位于被忽略的 `dist/SoundFerry-linux-test-x86_64-main-window.png`。
- VAD：本构建包含 `silero_vad.onnx`，SHA-256 为 `9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6`；ONNX Runtime CPU 会话加载成功。模型文件留在本机忽略路径，不提交到仓库。

## 未验收范围

构建机没有可用系统声音设备；本次未验证真实麦克风、系统回采、云端服务、TTS 播放、本地 ASR/MT 实际推理、双通道长时间负载，也未验证旧版 Linux/glibc 兼容性。故此包只能称为**本机 Linux 测试候选包**，不能称为正式发布版或完整功能验收通过。

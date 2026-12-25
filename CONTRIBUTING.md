# Contributing

感谢你愿意改进 Qwen3-TTS Voice Studio。这个仓库是一个面向中文长文配音的本地工作台，贡献时请优先保证任务可恢复性、旧任务兼容性和音频数据安全。

## 开发环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e ".[dev]"
python -m pytest tests -q
```

没有 CUDA 时，把 PyTorch 安装命令换成 `https://download.pytorch.org/whl/cpu`。测试主要使用 `tests/fake_worker.py`，不要求每次都加载真实模型。

## 改动原则

- 一次 PR 聚焦一个主题，避免顺手重构无关模块。
- 修改任务状态、续接、分段合并或重生成逻辑时，请补充或更新 `tests/` 中的回归测试。
- 不破坏旧任务：新增字段应有默认值，读取旧 `task.json` 时不能崩溃。
- 音频质量结论必须来自真实听检；自动检查只能作为辅助。
- 不在仓库中提交 `outputs/`、模型权重、日志、真实人物音频、`.pt` 音色文件、Token、Cookie 或本机绝对路径。
- 涉及 UI 的改动请附脱敏截图；演示文本和参考音频请使用虚拟内容。
- 新增第三方代码或素材时，确认其许可证与本仓库兼容，并更新 `NOTICE` 或 `LICENSING.md`。

## 提交信息与 PR

建议使用清晰的提交信息，例如：

```text
fix: preserve completed segments when a worker restarts
feat: show EOS status for repaired segments
docs: clarify CPU and GPU installation
```

PR 描述中请说明：

1. 要解决的问题和改动范围；
2. 对用户可见的行为变化；
3. 对旧任务或磁盘格式的兼容性；
4. 已运行的测试与人工听检结果；
5. 如涉及界面，附脱敏截图。

## 报告问题

使用 GitHub Issues 的模板，并移除日志和截图中的私人信息。安全漏洞不要公开提交 Issue，请阅读 [SECURITY.md](SECURITY.md)。

## 许可证

提交贡献即表示你同意按仓库适用的许可证发布你的贡献：上游衍生文件遵循 Apache-2.0；`LICENSING.md` 列出的原创独立文件遵循 0BSD。不要提交你无权按这些条款授权的代码、音频、图片或文档。

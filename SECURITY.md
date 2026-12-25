# Security Policy

## Supported versions

Security fixes are applied to the latest `main` branch. There is no long-term support branch.

## Reporting a vulnerability

请不要在公开 Issue 中披露漏洞细节、Token、Cookie、真实人物音频或私人文稿。

请使用 GitHub 的私密安全报告入口：

<https://github.com/xinmo114514/qwen3-tts-voice-studio/security/advisories/new>

报告中请尽量包含：

- 受影响的文件或流程；
- 复现步骤和影响范围；
- 你认为需要的修复方向；
- 已脱敏的最小证据。

## Security model and user responsibilities

- **本地单用户工具。** WebUI 没有内置登录和访问控制，默认只监听 `127.0.0.1`。不要把它直接暴露到公网；如需局域网或远程访问，请自行增加 HTTPS、认证和网络隔离。
- **音色文件。** 保存的音色是 PyTorch `.pt` 序列化文件。加载器使用 `weights_only=True` 并校验结构，但仍应只加载自己生成或可信来源的文件。
- **参考音频与文稿。** 任务目录和可选的参考音频记忆会保存到本机磁盘。请保护这些目录，并在删除任务前确认其中是否有需要保留的音频。
- **模型与依赖。** 模型权重、第三方 Python 包和浏览器组件有各自的供应链与许可证；请从官方或可信来源下载，并关注安全更新。
- **生成内容。** 不要利用本项目冒充真实人物、制作违法或侵权内容。声音克隆前请确认你拥有相应授权。

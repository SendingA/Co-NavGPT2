# 通过现有 API Key 调用导航 VLM

当前生效配置位于 [`configs/vlm.json`](../configs/vlm.json)：

```json
{
  "backend": "codex_api",
  "endpoint": "global",
  "base_url": null,
  "model": "gpt-5.6-terra",
  "key_env": "VLM_API_KEY",
  "api_mode": "responses",
  "response_format": "json_schema",
  "timeout": 120,
  "max_tokens": 4096,
  "reasoning_effort": "low"
}
```

继续使用本地 `configs/vlm.secrets.json` 中的 `VLM_API_KEY`，或同名非空环境变量。没有更换密钥，不需要 ChatGPT 登录。模型和 endpoint 以后直接修改上述配置文件，无需每次传命令行参数。

## 为什么使用这个后端

2026-09-21 实测：当前令牌列表没有 `gpt-5.6-luna`，Luna 请求返回 HTTP 400 `model_not_found`。列表中的 Terra 经普通 Python OpenAI SDK 调用返回 HTTP 403，错误要求标准 Codex 客户端。使用官方 Codex Python SDK 及其配套 CLI runtime、自定义服务地址和**同一个 API Key**后，文本 JSON、图像判断及生产 global planner 的示意地图调用均成功。

这是客户端接入兼容性修复，没有伪装 User-Agent 或绕过客户端校验。第三方服务返回的模型 ID 不等于独立验证了其底层模型来源。

[服务商 Codex 配置说明](https://docs.packyapi.com/docs/cli/)要求使用 Codex 分组令牌和 Responses；[官方配置参考](https://learn.chatgpt.com/docs/config-file/config-reference)支持自定义 provider、base_url 和环境变量密钥。代码使用 `env_key`，不覆盖用户全局 Codex 配置或登录文件。

- `codex_api`：官方 SDK/runtime + 当前第三方 API Key，当前默认。
- `compatible`：普通 OpenAI-compatible HTTP SDK，仍保留；当前令牌的 Codex 分组实测不接受该方式。
- `codex`：此前实现的 ChatGPT 登录后端，单独保留；当前没有选择它。
- `openai`：原有官方 API 后端。

## 使用与检查

导航环境保持 Python 3.9；SDK 使用独立 `.venv/codex-sdk`（Python ≥3.10）。已有安装为 `openai-codex==0.154.0`，新机器按 [SDK 安装说明](codex_vlm_sdk.md) 安装依赖；`codex_api` 不需要其中的 ChatGPT 登录步骤或旧 worker 的 `--doctor`。

```bash
# 只检查配置和密钥存在性，不联网、不输出密钥
python scripts/check_vlm_endpoint.py

# 真实文本结构化调用；按照配置选择 codex_api
python scripts/check_vlm_endpoint.py --test

# 3 次真实图像调用：只生成几何示意图，不读取数据集图像
# 每次使用新的输出目录
python scripts/smoke_codex_api_vision.py --output outputs/vlm_api_debug/vision_new

# 使用 VLM global planner；须先有正常的 CUDA/EGL/Habitat 环境
python main.py --nav_mode gpt --num_agents 2 --local_planner fmm --max_episodes 1 --dump_location outputs/navigation/vlm_new
```

默认 `nav_mode` 仍是 `co_ut`。只修改模型配置不会自动切换导航策略。

`reasoning_effort` 控制新后端的推理强度；`timeout` 控制整个 worker 生命周期。`max_tokens` 继续用于 `compatible`，**Codex SDK 后端不执行这一输出 token 硬上限**，结果显式记录 `max_tokens_enforced: false`。Codex runtime 自带上下文开销，本次成功调用也有约 11k 输入 token，不能把它等同于几百 token 的裸 HTTP 请求。

日志 `<dump_location>/logs/gpt/gpt_response_status.jsonl` 中应看到 `backend: codex_api`、`outcome: valid`、实际模型和 decision。失败仍触发已有 co_ut 后备逻辑，应将这种运行报告为混合策略。所有输出仍校验机器人编号、前沿集合及 JSON schema。

## 边界与验证

新 worker 在空临时工作目录中启动临时会话，禁用 shell、网页、apps、多 agent 和记忆；拒绝出现工具调用的结果。密钥只通过子进程环境传递，不写入请求 JSON、共享配置或结果；原始 SDK stderr 和服务端错误体不进入导航日志。

2026-09-21 两张交换图形位置的视觉测试均正确；生产 global planner 用两张生成的候选示意图完成实际 VLM 分配，没有 co_ut 回退。每次视觉/规划调用约 4 秒，仅为小样本连通性数据。测试没有上传真实场景图像，没有运行成功的 Habitat 闭环，不能证明导航质量。当前生产地图仍带 RGB 纹理，纯语义表示不是本次修改内容。

离线回归：

```bash
python -m unittest tests.test_codex_api tests.test_codex_vlm_client tests.test_compatible_api tests.test_gpt_response_handling tests.test_global_planners tests.test_semantic_navigation -v
```

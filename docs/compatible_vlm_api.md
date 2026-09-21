# 使用配置文件调用导航 VLM

导航程序与检查脚本自动读取 [`configs/vlm.json`](../configs/vlm.json)，不需要用命令行指定 endpoint 和模型。当前配置选择 `codex_api` 后端、全球入口和 `gpt-5.6-terra`，使用已有密钥及官方 Codex runtime；实测原因与当前运行说明见 [Codex API 后端](codex_api_vlm.md)。本文的低层 Python 示例说明保留的 `compatible` HTTP 后端。默认导航模式仍为 `co_ut`；只有选择 `--nav_mode gpt` 才会调用 VLM。原有 `openai`、`codex` 后端仍可显式选择。

## 修改配置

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

以后修改 `endpoint` 或 `model` 并重新启动程序即可。自定义地址写入 `base_url`；使用 endpoint 预设时将它保持为 `null`。配置路径以仓库位置为基准，不依赖启动目录。`backend` 控制导航程序，检查脚本的 `--test` 按配置选择 `compatible` 或 `codex_api`；`--list-models` 查询同一服务的模型列表。

| `endpoint` | API base URL |
| --- | --- |
| `main` | `https://www.packyapi.ai/v1` |
| `global`（当前） | `https://cf.api.fan/v1` |
| `optimized` | `https://slb-v1.api.fan/v1` |

三个地址来自用户提供的信息；这里不对其稳定性作实测保证。[服务商配置文档](https://docs.packyapi.com/docs/cli/)展示了全球入口及 Codex 分组的 Responses 协议。**配置模型名不代表令牌已获得该模型权限**；本次实测令牌不支持 Luna；Terra 须通过官方 Codex 客户端调用，普通 SDK 请求被服务端拒绝。

地址优先级为显式命令行 base URL、文件中的 `base_url`、选定 endpoint 预设。模型和协议使用显式命令行值或文件值；仅当文件把它们设为 `null` 时，才回退到 `VLM_MODEL` / `VLM_API_MODE`。文件配置流程不使用 `VLM_BASE_URL`，避免旧环境变量悄悄切换目标地址。输入根地址时自动补 `/v1`；不要填写 `/v1/responses` 或 `/v1/chat/completions` 等方法路径。

共享配置 `configs/vlm.json` 只保存密钥变量名；真实密钥放在下面的本地文件或环境变量。未知字段、非法类型或无效 JSON 会在启动时明确报错。

## 配置密钥

打开本机的 `configs/vlm.secrets.json`，把真实 API Key 填在空字符串中并保存：

```json
{
  "VLM_API_KEY": "在本机填写真实密钥"
}
```

本地文件权限应为 `0600`（仅当前用户可读写）；已填写密钥时请保留原值。该文件及其同名前缀备份被 `.gitignore` 排除，不会随普通 Git 提交上传。新克隆中需自行创建这个本地文件；不要强制加入 Git，也不要把密钥填到共享的 `configs/vlm.json` 或聊天里。

程序自动读取此文件，之后无需每次执行 export。读取优先级：**非空环境变量 > 本地文件中同名字段**。如果以前设置过 `VLM_API_KEY`，需先移除旧环境变量，才能使用文件中的新值。`key_env` 改成其他名字时，本地文件字段也应同名。密钥按明文保存在本机，Git 忽略不等于加密。

也继续支持临时环境变量方式：

```bash
read -rsp 'API Key: ' VLM_API_KEY
printf '\n'
export VLM_API_KEY
```

程序不会自动读取 `OPENAI_API_KEY`、Codex 登录凭据或 `.env`，不会打印密钥内容。

## 检查和测试

从仓库根目录查看生效配置，不联网、不显示密钥：

```bash
python scripts/check_vlm_endpoint.py
```

查询令牌可用模型 ID（服务商需支持 `/v1/models`）：

```bash
python scripts/check_vlm_endpoint.py --list-models
```

使用文件中指定的模型做一次通用文本 JSON 测试：

```bash
python scripts/check_vlm_endpoint.py --test
```

该测试只要求给一个机器人选择唯一的候选 F0，不读取项目场景。它验证鉴权和结构化响应，不能证明图像能力或导航质量。

若令牌只支持 Chat Completions，将文件中 `api_mode` 改为 `chat_completions`。默认使用严格 `json_schema`；服务商不支持时，可显式改为 `json_object` 或 `text`。所有模式仍要求纯 JSON 并在本地检查机器人和候选编号。不会自动切换协议、地址、密钥或降级输出格式。

## 导航调用

```bash
python main.py --nav_mode gpt \
  --num_agents 2 --local_planner fmm --max_episodes 1 \
  --dump_location outputs/navigation/compatible_vlm
```

不再需要 `--vlm_backend`、`--vlm_endpoint` 或 `--vlm_model`。`main_vec.py` 同样读取该文件。已有命令行参数仍可用于临时覆盖：

| 配置字段 | 临时覆盖参数 | 作用 |
| --- | --- | --- |
| `backend` | `--vlm_backend` | `codex_api` / `compatible` / `openai` / `codex` |
| `endpoint` | `--vlm_endpoint` | 三种地址预设 |
| `base_url` | `--vlm_base_url` | 自定义 API base URL |
| `model` | `--vlm_model` | 服务商提供的模型 ID |
| `key_env` | `--vlm_api_key_env` | 密钥环境变量名 |
| `api_mode` | `--vlm_api_mode` | `responses` / `chat_completions` |
| `response_format` | `--vlm_response_format` | `json_schema` / `json_object` / `text` |
| `timeout` | `--vlm_timeout` | 单次请求超时秒数 |
| `max_tokens` | `--vlm_max_tokens` | compatible HTTP 后端的输出 token 上限；codex_api 不执行此上限 |
| `reasoning_effort` | `--vlm_reasoning_effort` | codex_api 推理强度：low / medium / high |

检查脚本保留 `--endpoint`、`--base-url`、`--model` 等对应覆盖参数。使用自定义 `base_url` 时，若要切回 endpoint 预设，先将文件中的 `base_url` 设为 `null`。

图片沿用现有导航候选图，通过内联 PNG/JPEG data URL 发送到配置的服务商。该后端只改变调用方式，不自动更换纹理/语义表示。错误记录不保存服务商原始错误体或密钥。401/403 通常需检查密钥、权限和令牌分组；404 检查 URL、协议和模型；400 还可能是参数兼容问题。错误触发现有 `co_ut` 后备策略，有后备决策的运行应按混合策略报告。

## 从 Python 调用

```python
from src.vlm.compatible_api import APIConfig, request_assignment
from src.vlm.codex_client import image_data_url

result = request_assignment(
    [{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Find chair. Assign each robot to a shown frontier.'},
        {'type': 'image_url', 'image_url': {'url': image_data_url('candidate.png')}},
    ]}],
    config=APIConfig.from_file(),
    num_agents=2,
    frontier_ids=['F0', 'F1'],
)
print(result['decision'])
```

`candidate.png` 是输入图片占位路径，必须包含对应的候选编号。使用 `APIConfig.from_file()` 读取共享文件。低层 `APIConfig(...)` 构造函数保持原有行为，不自动加载文件，供显式编程配置使用。

## compatible HTTP 后端的原始验证范围

当前 codex_api 的真实调用结果见 [新后端说明](codex_api_vlm.md)。以下是此前 HTTP 后端的离线验证记录。

使用真实 Python SDK 的本地模拟 HTTP 传输测试，验证配置文件驱动的地址、模型、两种协议、图像字段、错误处理和导航后端选择；也检查了从其他工作目录启动及命令行覆盖。测试不发送外部请求。

本次验证仅使用虚拟密钥和本地模拟 HTTP，没有调用第三方服务。填入真实密钥后，先运行检查脚本确认 `key_present: true`，再用 `--test` 验证账户权限、额度和模型可用性。

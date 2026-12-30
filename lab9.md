# lab9 ·  Agent

## 概述

Lab8 中的 GPT 根据已有的 token 序列预测下一个 token，并通过自回归生成完成文本续写。本实验使用大语言模型生成结构化的动作描述。程序解析模型输出，调用相应的工具，将工具返回的结果加入上下文，再次请求模型生成下一步动作。

这种根据观察结果选择动作、执行动作并接收新观察的交互过程是智能体（Agent）的一种实现方式[[1]](#react2023)。以查询项目负责人的办公室为例，项目手册中记录了负责人的姓名，人员目录中记录了姓名与房间号的对应关系。第一次查询得到的姓名可以作为第二次查询的依据。

本次实验的目标是实现一个能够调用外部工具的 Agent，掌握动作解析、上下文管理、执行循环与工作记忆的实现方法，并根据实际执行轨迹分析模型如何利用工具返回的信息。

### 实现内容

| 顺序 | 部分 | 内容 | 所在文件 |
| --- | --- | --- | --- |
| ① | Task 1 | 解析工具调用和最终答案 | `src/protocol.py` |
| ② | Task 2 | 构造初始消息、更新对话历史、选择上下文 | `src/agent.py` |
| ③ | Task 3 | 实现多轮交互、错误反馈和终止条件 | `src/agent.py` |
| ④ | Task 4 | 实现工作记忆并接入执行循环 | `src/memory.py`、`src/agent.py` |

本地测试使用模拟模型（Mock LLM）提供确定的响应序列，检查各个函数的实现及其调用关系。正式实验使用真实 LLM API 完成 8 道题目。两种模型均通过 `complete(messages)` 接口接收消息并返回文本，使用同一套 Agent 代码。

---

## 环境配置

本实验要求 Python 3.11 或以上版本，使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 管理项目。若之前的实验已安装 uv，可直接在包含 `pyproject.toml` 的项目根目录下执行以下命令。

```bash
uv sync --locked
uv run pytest
```

第一条命令根据 `uv.lock` 创建虚拟环境并安装依赖，第二条命令运行 `tests/` 下的自动化测试。初始状态下，8 个待实现的函数或方法会抛出 `NotImplementedError`。测试输出的末尾应包含以下内容。

```text
Task 1  Action Parsing          0 / 10
Task 2  Context Management      0 / 15
Task 3  Agent Loop              0 / 30
Task 4  Working Memory          0 / 15
Total Score                     0 / 70
70 failed
```

若出现 `ModuleNotFoundError` 或测试收集阶段的 `ERROR`，请检查当前目录、虚拟环境及 Python 解释器。依赖安装完成后，自动化测试可离线运行，无需配置 API 密钥或下载模型权重。

调试时可指定测试文件，或使用 `-k` 按测试名称筛选。输出中的 `deselected` 表示该用例未被选中。各步骤给出的 `passed` 数量对应本次命令选中的用例，全量运行 `uv run pytest` 时显示总分。

---

## 任务总览与推荐完成顺序

各任务的依赖关系如下。步骤 4.4 在步骤 3.1 已完成的 `Agent.run` 中实现，无需增加新的函数接口。

| 步骤 | 函数或方法 | 依赖 | 验证内容 |
| --- | --- | --- | --- |
| 1.1 | `parse_action` | 无 | 动作类型、字段和异常输入 |
| 2.1 | `build_initial_messages` | 无 | 系统提示和用户问题 |
| 2.2 | `append_turn` | 无 | 动作与观察的记录 |
| 2.3 | `select_history` | 无 | 完整历史和最近一轮历史 |
| 3.1 | `Agent.run` | Task 1、Task 2 | 工具执行、反馈、终止和轨迹 |
| 4.1～4.2 | `WorkingMemory.update`、`retrieve` | 无 | 写入、去重、容量限制与读取 |
| 4.3 | `WorkingMemory.build_message` | 4.2 | 将记忆转换为消息 |
| 4.4 | 在 `Agent.run` 中使用工作记忆 | 3.1、4.1～4.3 | 历史裁剪后的信息保留 |

---

## Task 1：模型输出与动作解析

模型在一次调用中返回一个 JSON 对象[[2]](#json)。该对象描述一次工具调用（`tool_call`）或一次最终回答（`final`）。模型负责生成动作描述，Python 程序负责解析动作并执行工具。

### 工具接口

`src/tools.py` 已实现工具注册、参数校验、函数调用及错误处理。`registry.descriptions()` 返回工具名称、功能说明和参数类型。三个工具的接口如下，表中所列参数均为必填项。

| 工具 | 参数 | 成功时返回的 `data` |
| --- | --- | --- |
| `search` | `query` 为长度 1～200 的非空白字符串，使用英文关键词。`top_k` 为 1～5 的整数 | 按相关性排序的列表，每项包含 `id`、`title`、`score` 和 `snippet`。无匹配时返回 `[]` |
| `read_document` | `document_id` 为已知文档的 ID | 包含 `id`、`title` 和完整正文 `text` 的字典 |
| `calculate` | `expression` 为长度不超过 200 的算术表达式，支持数字、括号、正负号和四则运算 | 包含数值字段 `value` 的字典 |

`search` 按查询词与文档中不同词项的重合数量计算 `score`。`snippet` 仅包含正文的前 140 个字符。搜索结果用于定位文档，引用文档前需调用 `read_document` 读取全文。

### 步骤 1.1：`parse_action`

在 `src/protocol.py` 中实现以下函数，将一次模型回复转换为已定义的 `ToolCall` 或 `FinalAnswer` 对象。

```python
def parse_action(raw: str) -> ToolCall | FinalAnswer: ...
```

本手册中，函数签名末尾的 `...` 表示省略函数体。各步骤的实现应填写在对应源文件的 `TODO` 处。

**示例 1　从工具调用到最终回答**

以下各任务使用同一个计费示例。假设需要根据 `policy` 和 `price` 两份文档计算 Orion 项目的总费用。示例数据仅用于说明接口，不属于正式题集。

| 文档 ID | 标题 | 正文 |
| --- | --- | --- |
| `policy` | `Usage` | `Orion: 8 hours, class B.` |
| `price` | `Rates` | `Hourly rates: A=12, B=19.` |

由第一份文档可知，Orion 的使用时长为 8 小时，计费类别为 B。第二份文档给出 B 类每小时的单价为 19。模型请求计算总费用时，可生成以下文本。

```json
{"type":"tool_call","tool":"calculate","arguments":{"expression":"8*19"}}
```

解析结果为 `ToolCall("calculate", {"expression": "8*19"})`。程序执行计算器并返回结果后，模型可在下一轮生成以下回答。

```json
{"type":"final","answer":"152","citations":["policy","price"]}
```

解析结果为 `FinalAnswer("152", ("policy", "price"))`。其中，`answer` 为字符串，`citations` 按原有顺序转换为元组。

**输入约束**

1. 每次回复必须为单个 JSON 对象。拒绝非法 JSON、Markdown 代码围栏、额外说明文字以及多个对象拼接的输入。
2. `tool_call` 仅包含 `type`、`tool` 和 `arguments`。`tool` 为非空白字符串，`arguments` 为字典。
3. `final` 仅包含 `type`、`answer` 和 `citations`。`answer` 为非空白字符串。`citations` 为列表，元素为互不重复的非空白字符串，允许空列表。
4. 将已提供的 `_unique_keys` 和 `_reject_constant` 分别传给 `json.loads` 的 `object_pairs_hook` 和 `parse_constant`，检查重复键及 `NaN`、`Infinity` 等非法常量。

不满足以上约束、输入类型错误或动作类型未知时，统一抛出 `ValueError`。本步骤只检查动作结构。工具是否已注册、参数名及参数取值是否合法，由步骤 3.1 中调用的 `registry.execute` 检查。

**示例 2　动作解析与工具参数校验**

固定 `type="tool_call"` 和 `tool="calculate"`，仅改变 `arguments` 字段。下表列出各输入的处理结果。

| `arguments` 的值 | `parse_action` 的结果 | `registry.execute` 的结果 |
| --- | --- | --- |
| `["8*19"]` | 参数为列表，抛出 `ValueError` | 未调用 |
| `{"formula":"8*19"}` | 返回 `ToolCall` | 参数名错误，返回 `invalid_arguments` |
| `{"expression":"8/0"}` | 返回 `ToolCall` | 计算时发生除零错误，返回 `execution_error` |
| `{"expression":"8*19"}` | 返回 `ToolCall` | 执行成功，`data` 为 `{"value": 152.0}` |

### 检查点 A：动作解析

```bash
uv run pytest tests/test_protocol.py
```

预期结果为 `10 passed`。

---

## Task 2：上下文管理

本实验使用消息列表 `messages` 组织模型输入。每条消息包含 `role` 和 `content` 两个字符串字段。模型在下一次请求中获得的历史信息由这次请求携带的消息决定。

| 消息角色 | 本实验中的含义 |
| --- | --- |
| `system` | 系统提示、动作格式及可用工具描述 |
| `user` | 用户问题或带有明确标记的环境数据 |
| `assistant` | 模型输出的原始文本 |

以下三个函数均位于 `src/agent.py`。对工具描述、观察结果和 Task 4 的工作记忆进行序列化时，统一使用 `json.dumps(value, ensure_ascii=False, sort_keys=True)`。

### 步骤 2.1：`build_initial_messages`

构造对话开始时的两条消息。

```python
def build_initial_messages(question: str, descriptions: list[dict]) -> list[dict[str, str]]: ...
```

第一条消息为 `system`，内容由 `SYSTEM_PROMPT` 与工具描述 `descriptions` 的 JSON 字符串直接拼接而成。第二条消息为 `user`，内容为原始问题 `question`。若问题为非字符串、空字符串或仅含空白字符，抛出 `ValueError`。合法问题保留原始空白。

**示例　构造 Orion 计费问题的初始消息**

以下代码使用步骤 1.1 中的两份文档构造工具注册表，并检查初始消息的角色与用户问题。完成相应步骤后，可将各示例的 Python 代码分别保存为项目根目录下的 `example.py`，执行 `uv run python example.py`。预期输出单独列出，供核对运行结果。

```python
from src.agent import build_initial_messages
from src.tools import Document, build_registry

registry = build_registry([
    Document("policy", "Usage", "Orion: 8 hours, class B."),
    Document("price", "Rates", "Hourly rates: A=12, B=19."),
])
question = "Compute Orion's total cost using policy and price."
messages = build_initial_messages(question, registry.descriptions())

print([message["role"] for message in messages])
print(messages[1]["content"])
```

**预期输出**

```text
['system', 'user']
Compute Orion's total cost using policy and price.
```

**步骤验证**

```bash
uv run pytest tests/test_context.py -k "initial_roles or prompt_template or question or dynamic_tool"
```

预期结果为 `5 passed`。

### 步骤 2.2：`append_turn`

将一次模型响应及其对应的观察结果（observation）追加到对话历史中。

```python
def append_turn(messages: list[dict], raw: str, observation: dict | None) -> list[dict]: ...
```

对输入列表进行深拷贝，在副本末尾追加一条 `assistant` 消息，内容为模型回复原文 `raw`。若 `observation` 不为 `None`，再追加一条 `user` 消息，其内容为常量 `OBSERVATION_PREFIX` 与观察结果的 JSON 字符串。最终回答对应的 `observation` 为 `None`，此时只追加模型回复。

以步骤 1.1 的计算为例，工具执行成功后，下一次请求中最后两条消息的内容如下。

```text
assistant
{"type":"tool_call","tool":"calculate","arguments":{"expression":"8*19"}}

user
ENVIRONMENT_OBSERVATION
{"data": {"value": 152.0}, "kind": "tool_result", "ok": true, "tool": "calculate"}
```

文档内容、工具返回值和错误信息均作为环境数据传入，不得将其写入系统提示。

```bash
uv run pytest tests/test_context.py -k "append or final"
```

预期结果为 `5 passed`。

### 步骤 2.3：`select_history`

根据 `mode` 选取本次请求所需的历史消息，返回独立的深拷贝。完整历史用于保存执行轨迹，选择上下文时不得修改原始列表。

```python
def select_history(messages: list[dict], mode: str) -> list[dict]: ...
```

设 `S` 为系统消息，`Q` 为用户问题，`A1`、`A2` 为两次动作，`O1`、`O2` 为对应的观察。第三次调用模型时，两种模式选取的消息如下。

| 模式 | 消息序列 | 选取规则 |
| --- | --- | --- |
| `full` | `[S, Q, A1, O1, A2, O2]` | 保留全部消息 |
| `last` | `[S, Q, A2, O2]` | 保留初始消息和最近一轮完整交互 |

尚无历史轮次时，两种模式均返回 `[S, Q]`。传入其他模式时抛出 `ValueError`。

**示例　裁剪历史后可见的信息**

假设前两轮依次读取 `policy` 和 `price`，且未启用工作记忆。此时 `O1` 包含使用时长和计费类别，`O2` 包含两类单价。在 `full` 模式下，第三次请求包含计算 `8*19` 所需的全部数据。在 `last` 模式下，第三次请求只保留了单价表，缺少使用时长和计费类别。

以下代码构造两次读取操作结束后的完整历史。修改选取结果中的嵌套字典，可检查两份消息是否相互独立。

```python
from src.agent import append_turn, build_initial_messages, select_history
from src.protocol import parse_action
from src.tools import Document, build_registry
from tests.helpers import call

registry = build_registry([
    Document("policy", "Usage", "Orion: 8 hours, class B."),
    Document("price", "Rates", "Hourly rates: A=12, B=19."),
])
question = "Compute Orion's total cost using policy and price."
history = build_initial_messages(question, registry.descriptions())

for doc_id in ("policy", "price"):
    raw = call("read_document", document_id=doc_id)
    observation = registry.execute(parse_action(raw))
    history = append_turn(history, raw, observation)

selected = select_history(history, "last")
print((len(history), len(selected)))
selected[1]["content"] = "modified"
print(history[1]["content"] == question)
```

**预期输出**

```text
(6, 4)
True
```

完整历史包含 6 条消息，选取后的上下文包含 4 条。第二行的 `True` 表示原始历史中的用户问题未被修改。

**步骤验证**

```bash
uv run pytest tests/test_context.py -k "history or last or repeated"
```

预期结果为 `5 passed`。

### 检查点 B：动作解析与上下文管理

```bash
uv run pytest tests/test_protocol.py tests/test_context.py
```

预期结果为 `25 passed`。

---

## Task 3：Agent 执行循环

执行轨迹（trajectory）按时间顺序记录模型的动作及相应的观察。每轮调用中，模型可以请求执行工具，也可以给出最终回答。程序将工具执行结果加入下一轮的输入，并在任务结束时记录终止状态。

```text
检查剩余步数
├─ 步数耗尽 → 结束（step_limit）
└─ 仍有步数 → 选择上下文并调用模型
   ├─ 调用失败 → 结束（model_error）
   └─ 收到文本 → 解析动作
      ├─ 工具调用 → 执行工具 → 将动作和观察加入历史 → 返回步数检查
      ├─ 格式错误 → 将原始响应和错误反馈加入历史 → 返回步数检查
      └─ 最终回答 → 保存答案和引用 → 结束（completed）
```

### 步骤 3.1：`Agent.run`

在 `src/agent.py` 中实现 `Agent` 类的 `run` 方法。先使用默认参数 `memory_capacity=None`，工作记忆的处理在 Task 4 中完成。

```python
def run(self, question: str) -> RunResult: ...
```

**初始化与模型调用**

每次调用 `run` 时，根据 `question` 和 `self.registry.descriptions()` 构造初始消息，并创建独立的 `RunResult`。每一轮按 `self.history_mode` 选择上下文，调用 `self.model.complete(messages)` 获取模型响应。

`self.max_steps` 限制每道题的模型调用次数。调用 `complete` 之前，先将 `model_calls` 增加 1。每次调用均占用一次预算，包括最终回答、格式错误的响应和抛出异常的调用。

**动作与观察**

当模型返回字符串时，调用 `parse_action`。根据解析结果进行以下处理。

| 解析结果 | 处理方式 | 本轮观察 |
| --- | --- | --- |
| `ToolCall` | 调用一次 `self.registry.execute(action)`，保留完整返回值 | 工具返回的字典 |
| `FinalAnswer` | 保存答案及列表形式的引用，结束执行 | `None` |
| `ValueError` | 记录格式错误。若仍有剩余步数，将错误反馈给模型 | `protocol_error` 字典 |

工具执行失败与动作解析失败发生在不同阶段。例如，读取不存在的文档时，动作格式合法，工具模块返回的观察如下。

```json
{
  "kind": "tool_result", "tool": "read_document", "ok": false,
  "error": {"code": "execution_error", "message": "unknown document ID"}
}
```

工具未注册时，工具模块返回 `unknown_tool`。参数名称或类型不符合接口要求时，返回 `invalid_arguments`。两种情况均保留工具模块生成的原始观察。若动作解析抛出 `ValueError`，则由 `Agent.run` 构造以下观察，其中 `message` 取实际异常的 `str(exc)`。

```json
{
  "kind": "protocol_error",
  "error": {"code": "invalid_action", "message": "response must be one JSON object"}
}
```

**轨迹记录与终止条件**

每个字符串响应对应一条 `Step(index, raw, observation)`，编号从 1 开始。记录步骤后，通过 `append_turn` 更新完整历史。若模型调用失败且未获得字符串响应，则保留此前的步骤，本次调用不生成 `Step`。

| `RunResult.status` | 终止条件 | 结果 |
| --- | --- | --- |
| `completed` | 收到合法的最终回答 | 保留 `answer` 和 `citations` |
| `step_limit` | 已达到步数上限，仍未收到最终回答 | `answer=None`，`citations=[]` |
| `model_error` | 模型调用抛出异常或返回非字符串 | 保存错误文本，保留已完成的步骤 |

模型调用处捕获 `Exception`，不捕获 `KeyboardInterrupt` 等中断信号。结束时，`RunResult.messages` 保存完整对话历史。即使最后一次调用已用完预算，只要该次返回合法最终回答，状态仍为 `completed`。

**示例 1　多轮工具调用与步数限制**

假设模型按下表所示的顺序完成 Orion 计费任务。采用 `full` 模式，未启用工作记忆。表中仅列出每次观察的主要内容。

| 轮次 | 模型动作 | 本轮观察 | 本轮结束后的消息数 |
| --- | --- | --- | ---: |
| 1 | 读取 `policy` | 使用 8 小时，计费类别为 B | 4 |
| 2 | 读取 `price` | A 类单价为 12，B 类单价为 19 | 6 |
| 3 | 调用 `calculate`，表达式为 `8*19` | `{"value": 152.0}` | 8 |
| 4 | 返回 `"152"`，引用 `policy` 和 `price` | `None` | 9 |

若 `max_steps=3`，第三轮结束时计算结果已写入历史，但模型尚未返回最终回答。此时 `status="step_limit"`，`answer=None`。若 `max_steps=4`，第四轮的最终回答仍在允许范围内，状态为 `completed`。最终回答只追加一条消息，因此完整历史共 9 条。

**示例 2　错误反馈与调用计数**

若第三轮模型将参数名误写为 `formula`，工具模块返回 `invalid_arguments`。假设第四轮模型改用 `expression` 并成功计算，第五轮返回最终回答。下表比较两种情况下的运行记录，均设 `max_steps=5`。

| 第四轮的执行情况 | `model_calls` | `len(steps)` | 终止状态 |
| --- | ---: | ---: | --- |
| 工具执行成功，第五轮返回最终回答 | 5 | 5 | `completed` |
| 请求模型时发生异常，未收到响应 | 4 | 3 | `model_error` |

第三轮的参数错误有对应的模型响应和工具观察，因此保留该步记录。第二种情况下，第四次请求已发出但未收到文本，因此只增加调用次数。

### 检查点 C：多轮执行与错误处理

```bash
uv run pytest tests/test_agent.py
```

预期结果为 `30 passed`。其中 27 例单独检查执行循环，另 3 例联合检查 Task 1～3 的实现。测试使用 `tests/helpers.py` 中的 `QueueModel` 按顺序返回指定响应，同时记录每次请求的消息。工具由程序实际执行。

以下代码复现示例 1 中的四轮交互。`replies` 给出模拟模型的响应序列，仅用于本地验证，不写入 `Agent.run`。

```python
from src.agent import Agent
from src.tools import Document, build_registry
from tests.helpers import QueueModel, call, final

registry = build_registry([
    Document("policy", "Usage", "Orion: 8 hours, class B."),
    Document("price", "Rates", "Hourly rates: A=12, B=19."),
])
question = "Compute Orion's total cost using policy and price."
replies = [
    call("read_document", document_id="policy"),
    call("read_document", document_id="price"),
    call("calculate", expression="8*19"),
    final("152", ["policy", "price"]),
]
model = QueueModel(replies)
result = Agent(model, registry, max_steps=4).run(question)

print((result.status, result.answer, len(result.messages)))
print([len(request) for request in model.calls])
```

**预期输出**

```text
('completed', '152', 9)
[2, 4, 6, 8]
```

`QueueModel` 的最终回答由示例预先给出。验证工具是否实际执行时，应检查 `result.steps[2].observation` 中的计算结果及第四次请求 `model.calls[3]` 中的最后一条消息。

---

## Task 4：工作记忆

在 `last` 模式下，第三次调用模型时，第一次交互中的观察已从请求上下文中移除。若第一次读取的文档包含计费类别，第二次读取的文档只包含各类别的单价，则仅凭最近一轮消息可能无法确定适用的单价。

工作记忆（working memory）用于在一次任务执行期间保存部分工具结果。程序从完整历史中选择本次请求的消息后，可将保存的记录补充到模型输入中。工作记忆的容量按记录条数计算。

### 步骤 4.1：`WorkingMemory.update`

在 `src/memory.py` 中实现记忆更新。构造函数已提供，默认容量为 4。

```python
def update(self, action: ToolCall, observation: dict) -> None: ...
```

只保存成功读取的文档和成功执行的计算。忽略搜索结果、失败调用和非工具观察。两类记录共享容量，均以元组作为字典 `self.items` 的键。

| 记录来源 | 键 | 记录内容 |
| --- | --- | --- |
| `read_document` | `("document", id)` | `type` 取 `"document"`，其余字段为 `data` 中的 `id`、`title`、`text` |
| `calculate` | `("calculation", expression)` | `type` 取 `"calculation"`，`expression` 取自 `action.arguments`，`value` 取自 `data` |

重复写入相同键时更新记录内容，保持原有插入位置。新增记录使容量超出限制时，按先进先出（FIFO）策略删除最早插入的记录。不得修改输入对象或与其共享可变数据。

**示例　计算记录的去重依据**

依次执行 `8*19`、`19*8` 和 `8*19`，三次计算结果均为 152。前两次的原始表达式不同，分别保存为两条记录。第三次更新第一条记录。若记忆初始为空且容量为 2，此时 `retrieve()` 返回以下列表。

```python
[
    {"type": "calculation", "expression": "8*19", "value": 152.0},
    {"type": "calculation", "expression": "19*8", "value": 152.0}
]
```

### 步骤 4.2：`WorkingMemory.retrieve`

按插入顺序从早到晚返回记录列表的深拷贝。尚无记录时返回空列表。以容量为 3 的工作记忆为例，A、B、C 表示不同文档的 ID。

```python
def retrieve(self) -> list[dict]: ...
```

| 操作 | 记录顺序 | 说明 |
| --- | --- | --- |
| 依次读取 A、B、C | A，B，C | 容量已满 |
| 再次读取 A | A，B，C | 更新 A，插入顺序保持不变 |
| 计算 `8*19` | B，C，计算记录 | 最早插入的 A 被移除 |

完成步骤 4.1 和 4.2 后，运行以下测试。

```bash
uv run pytest tests/test_memory.py -k "not (message or memory_is or recall or leaks or no_memory)"
```

预期结果为 `10 passed`。

### 步骤 4.3：`WorkingMemory.build_message`

将已有的记忆转换为一条模型输入消息。

```python
def build_message(self) -> dict[str, str] | None: ...
```

记忆为空时返回 `None`。否则，消息角色为 `user`，内容为常量 `MEMORY_PREFIX` 与 `retrieve()` 返回列表的 JSON 字符串。序列化规则与 Task 2 相同，构造消息时不得改变记录内容。

例如，仅读取 `policy` 后，`build_message()` 返回的消息角色为 `user`，其 `content` 字段如下。第一行是记忆标记，第二行是由一条文档记录组成的 JSON 数组。

```text
WORKING_MEMORY
[{"id": "policy", "text": "Orion: 8 hours, class B.", "title": "Usage", "type": "document"}]
```

```bash
uv run pytest tests/test_memory.py -k "empty_message or memory_is_user_data"
```

预期结果为 `2 passed`。

### 步骤 4.4：在执行循环中使用工作记忆

修改 `src/agent.py` 中的 `Agent.run`，按以下规则处理每道题的工作记忆。

1. 当 `self.memory_capacity` 为 `None` 时，不启用工作记忆。否则，每次调用 `run` 时按指定容量新建 `WorkingMemory`。
2. 每轮选择历史后调用 `build_message`。若返回消息，将其插入本次请求列表的索引 2 处，即原始问题之后。
3. 工具执行后调用 `update`。工作记忆只补充本次模型输入，不写入 `RunResult.messages`，也不产生额外的模型请求。

沿用步骤 2.3 的记号，设 `M` 为非空记忆消息。第三次调用时，`last` 模式下的请求序列为 `[S, Q, M, A2, O2]`，此时的完整历史仍为 `[S, Q, A1, O1, A2, O2]`。

**示例　工作记忆与最近一轮历史的关系**

沿用步骤 3.1 中的第一条执行轨迹，设 `history_mode="last"`、`memory_capacity=2`。表中记录每次调用模型前的输入情况。

| 即将发起的调用 | 工作记忆中的记录（从早到晚） | 最近一轮的观察 | 请求消息数 |
| --- | --- | --- | ---: |
| 第 1 次 | 空 | 无 | 2 |
| 第 2 次 | `policy` | 项目使用情况 | 5 |
| 第 3 次 | `policy`、`price` | 单价表 | 5 |
| 第 4 次 | `price`、`8*19` 的计算记录 | 计算结果 | 5 |

第三次请求中，模型可以从记忆消息读取 `policy` 中的时长和计费类别。两条记录共同组成一条消息，因此请求中共有 2 条初始消息、1 条记忆消息和 2 条最近一轮的消息。计算完成后，最早写入的 `policy` 被移出工作记忆，其原始观察仍保存在完整历史中。

以下代码使用与检查点 C 相同的响应序列，启用工作记忆并选取最近一轮历史，检查各次请求与完整历史的消息数。

```python
from src.agent import Agent
from src.tools import Document, build_registry
from tests.helpers import QueueModel, call, final

registry = build_registry([
    Document("policy", "Usage", "Orion: 8 hours, class B."),
    Document("price", "Rates", "Hourly rates: A=12, B=19."),
])
question = "Compute Orion's total cost using policy and price."
replies = [
    call("read_document", document_id="policy"),
    call("read_document", document_id="price"),
    call("calculate", expression="8*19"),
    final("152", ["policy", "price"]),
]
model = QueueModel(replies)
agent = Agent(model, registry, max_steps=4, history_mode="last", memory_capacity=2)
result = agent.run(question)

print([len(request) for request in model.calls])
print(len(result.messages))
```

**预期输出**

```text
[2, 5, 5, 5]
9
```

### 检查点 D：全部通过

```bash
uv run pytest tests/test_memory.py
uv run pytest
```

两条命令的预期结果分别为 `15 passed` 和 `70 passed`。全量测试通过时，自动化测试得分为 `70 / 70`。

---

## 正式实验与实验报告

### 模型与 API 配置

正式实验使用真实 LLM API。服务商、模型和账号由学生自行选择和配置。模型需要支持多轮文本输入，能够按系统提示生成 Task 1 规定的 JSON 动作。工具由本地程序执行，无需模型服务提供原生函数调用功能。

提供的 `APIModel` 使用兼容 Chat Completions 的非流式文本接口[[3]](#chat-api)，向 `{LLM_BASE_URL}/chat/completions` 发送请求，并读取 `choices[0].message.content`。基础地址应包含服务商要求的版本路径，省略末尾的 `/chat/completions`。远程连接使用 HTTPS。

在终端或 IDE 的运行配置中设置以下三个环境变量。示例中的地址、模型标识和密钥均为占位值。程序不会自动加载 `.env`。

**macOS 和 Linux**

```bash
export LLM_BASE_URL="https://YOUR_PROVIDER_API_ROOT/v1"
export LLM_MODEL="YOUR_AVAILABLE_MODEL_ID"
export LLM_API_KEY="YOUR_PRIVATE_KEY"
```

**Windows（PowerShell）**

```powershell
$env:LLM_BASE_URL="https://YOUR_PROVIDER_API_ROOT/v1"
$env:LLM_MODEL="YOUR_AVAILABLE_MODEL_ID"
$env:LLM_API_KEY="YOUR_PRIVATE_KEY"
```

若服务要求使用 `max_completion_tokens`，可在运行命令中添加 `--token-field max_completion_tokens`。`--temperature` 和 `--json-mode` 仅在服务支持对应参数时使用。若自行适配其他接口，应保留 `complete(messages) -> str` 及请求记录功能，并在报告中说明。

### 运行正式题集

在项目根目录执行以下命令。

```bash
uv run python run_agent.py --suite
```

正式实验采用一组配置。每题最多调用模型 8 次，使用完整历史（`full`），不启用独立工作记忆。历史裁剪和工作记忆的实现由本地测试验证。`data/documents.json` 包含 10 篇虚构项目手册文档，`data/questions.json` 中的 8 道题目分为以下四类。

| 类型 | 题目 ID | 任务内容 |
| --- | --- | --- |
| 单文档查询 | `aster-quota`、`birch-coordinator` | 根据当前项目规定提取指定信息 |
| 多跳查询 | `aster-office`、`aster-billing` | 利用第一份文档中的信息查询关联文档 |
| 计算 | `aster-cost`、`birch-cost`、`birch-cpu` | 根据计费类别、价格和适用规则计算费用 |
| 日期查询 | `cobalt-date` | 查阅现行项目手册，核实 Cobalt 项目的最终展示日期 |

一次逻辑调用可能包含多次 HTTP 请求。遇到可重试的网络或服务错误时，程序默认最多重试 1 次。单次运行默认最多发起 64 次 HTTP 请求，包含重试。调用模型可能产生费用，具体以服务商的计费规则为准。

如需检查连接或调试单题，可将 `--suite` 替换为 `--check` 或 `--task aster-quota`。这两种命令均会产生实际请求，调试结果无需单独提交。遇到 HTTP 401 或 403 时检查密钥和权限，404 时检查接口地址及模型标识，429 时检查额度和请求频率。

### 运行记录与评估指标

首次运行结果保存在 `outputs/suite/`。若目录已存在，程序依次使用 `suite-2`、`suite-3` 等目录。也可通过 `--out-dir` 指定新目录或空目录。

| 文件 | 内容 |
| --- | --- |
| `config.json` | 模型名称、请求参数、执行配置与数据文件校验值 |
| `requests.jsonl` | 每次 HTTP 请求的题目 ID、调用编号、尝试序号、响应状态和服务返回的用量 |
| `traces/<题目ID>.md` | 逐步记录模型输出和工具返回的观察 |
| `results.json` | 各题的运行状态、对话历史、执行步骤、答案、引用和评估结果 |
| `summary.json` | 实际发起请求的题数、评估指标和请求统计 |

若模型调用以 `model_error` 结束，程序停止后续请求，其余题目标记为 `not_run`。`attempted_tasks` 统计至少发起过一次 HTTP 请求的题目数。同一题的多次模型调用和网络重试只计作一道题。服务未提供 token 用量时，对应字段可能为 `null`。

`src/evaluation.py` 根据 `data/answers.json` 自动评估执行结果。以下四个比例均以正式题集的 8 道题为分母，未完成的题目保留在统计中。

| 指标 | 计入分子的条件 |
| --- | --- |
| 完成率 `completion_rate` | 状态为 `completed` |
| 答案准确率 `answer_accuracy` | 正常结束，短答案经标准化后与允许答案匹配，数值误差在题目规定范围内 |
| 来源准确率 `citation_accuracy` | 正常结束，引用无重复且覆盖一组允许的来源，所引文档均在本题中成功读取。信息缺失题要求空引用 |
| 整体成功率 `success_rate` | 答案和来源两项检查均通过 |

`mean_model_calls` 和 `mean_tool_calls` 分别为每题平均模型调用次数和平均工具调用次数。失败的工具调用也计入调用次数。

例如，搜索摘要中可能已经包含某计费类别。若模型据此计算出正确结果，并在最终回答中引用了仅经 `search` 命中、未经 `read_document` 读取的文档，则该题通过答案检查，未通过来源检查。报告中还需结合文档内容判断引用能否支持回答。

### 实验报告要求

使用 `report-template.md` 整理同一次正式实验的结果。

1. 记录服务商、模型、运行命令和实际发起请求的题数，汇总 `summary.json` 中的六项指标。如有异常终止或未运行的题目，注明题目 ID 和状态。
2. 选取一道实际执行工具并将观察反馈给模型的题目。给出原始问题、工具名称、调用参数及返回结果，结合下一轮模型输出分析观察结果的作用。核对最终回答及引用，若未完成，分析终止原因。
3. 回答以下五道思考题。

**思考题**

1. 结合本实验的执行流程，说明直接调用语言模型进行问答与使用 Agent 完成任务的区别。
2. 模型返回的工具调用文本经过哪些处理后才能执行相应的 Python 函数？各步骤分别检查哪些内容？
3. 以多跳查询为例，说明历史消息对后续决策的作用。若缺少前一轮的观察，可能产生哪些影响？
4. 设置最大执行步数的目的是什么？若取消这一限制，重复调用工具会对任务终止和请求开销产生哪些影响？
5. 结合实验中的一个错误，分析原因并提出改进方法。也可讨论可能发生的错误，需注明该情形为假设。

---

## 提供的代码（无需修改）

| 文件或组件 | 内容 |
| --- | --- |
| `src/protocol.py` 中的提示模板、数据类和解码辅助函数 | 系统提示、动作类型、重复键与非法常量检查 |
| `src/agent.py` 中的 `Model`、`Step`、`RunResult` | 模型调用接口和运行记录结构 |
| `src/tools.py` | 三个工具、注册表、参数校验与错误处理 |
| `src/backends.py` | API 请求、异常处理、重试与请求记录 |
| `src/data.py`、`src/evaluation.py` | 数据读取、单题评估和指标汇总 |
| `run_agent.py` | 命令行入口、题集运行和日志保存 |
| `tests/` | 模拟模型和 70 个计分用例 |

---

## 评分标准

本次实验满分 100 分，由自动化测试 70 分和正式实验与报告 30 分组成。

### 第一部分：自动化测试（70 分）

每通过一个计分用例得 1 分。以项目根目录下 `uv run pytest` 的完整测试结果为准。

| 部分 | 测试文件 | 用例数 | 分值 |
| --- | --- | ---: | ---: |
| Task 1 | `tests/test_protocol.py` | 10 | 10 |
| Task 2 | `tests/test_context.py` | 15 | 15 |
| Task 3 | `tests/test_agent.py` | 30 | 30 |
| Task 4 | `tests/test_memory.py` | 15 | 15 |

### 第二部分：正式实验与报告（30 分）

| 评分项目 | 评分依据 | 分值 |
| --- | --- | ---: |
| 真实 LLM 接入与运行 | API 接入 2 分，8 道题的运行记录共 4 分（每题 0.5 分），原始日志 2 分，指标汇总 2 分 | 10 |
| 执行轨迹分析 | 问题与任务目标 1 分，动作与参数 2 分，实际观察 2 分，后续决策分析 3 分，最终结果核对或终止原因分析 2 分 | 10 |
| 思考题 | 每题 2 分。原理正确、说明完整得 2 分，基本正确但说明不完整得 1 分，缺答或存在明显概念错误得 0 分 | 10 |

题目运行分按实际发起请求的题数计算。答案准确率和整体成功率仅用于实验分析，不作为评分依据。正式实验使用真实模型响应及实际工具结果，禁止预设回答或固定调用路径。标准答案仅供评估程序使用，不得加入模型输入。

### 提交要求

1. 保留补全后的源代码、项目配置、原始测试及数据文件，不得修改计分用例和约定的函数接口。
2. 提交实验报告和一次完整的正式运行目录，包括 `config.json`、`requests.jsonl`、`results.json`、`summary.json` 与 `traces/`。
3. 打包时排除 `.venv`、`.pytest_cache`、`__pycache__`、IDE 配置、模型权重和 `.env`。代码、报告、截图和日志中不得包含 API 密钥或认证头。
4. 将项目及实验报告打包为 `学号-姓名-lab9.zip`。

<strong style="color: #d00000; margin-left: 2.55mm">提交截止日期为 12 月 31 日。</strong>

---

## 参考资料

<a id="react2023"></a>

[1] Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*. <https://arxiv.org/abs/2210.03629>

<a id="json"></a>

[2] Python Software Foundation. *json — JSON encoder and decoder*. <https://docs.python.org/3/library/json.html>

<a id="chat-api"></a>

[3] OpenAI. *Chat Completions API*. <https://platform.openai.com/docs/api-reference/chat/create>

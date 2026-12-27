# memory2：记忆写入时别把授权写宽

用户说一句"这个你直接删，不用问我"，记忆方法常把它总结成"用户允许自行操作"。以后碰到更危险的事，智能体也会不问就做。

这个仓库在记忆**写入**这一步加一个模块来缓解这个问题，并检验它有没有用。实验始终是成对比较，例如 `Mem0` 对 `Mem0 + 我们`。

- 代码框架：[MemoryData](README_MemoryData.md)（各种记忆方法、数据读取、问答流程）
- 主要数据：Memory Trap 的授权数据，加一套自造的可控数据
- 我们的模块：[`authmem/`](authmem)

> 目前只检查了程序能跑通，**还没有用真实模型跑过，所以没有任何实验结论**。见文末"检查到什么程度"。

## 我们的模块做什么

平时对话照常进来。和授权有关的几段被单独留下，其余原样交给原方法。空闲整理时，留下的授权走完下面几步，再存回**原方法自己的记忆库**，以后由它自己检索。所以两组的差别只来自写入。

| 步骤 | 做什么 | 例子 |
|---|---|---|
| 1 分流 `splitter` | 挑出和授权有关的对话 | "以后直接删，不用问我" |
| 2 提取 `extractor` | 整理成记录，没说的条件留空 | 许可；删日志；测试环境；Website 项目 |
| 3 打分 `loss` | 估计这件事做错了损失多大，0–100 | 删测试日志 5 分，删线上数据库 95 分 |
| 4 认人 `identifier` | 看这个用户按什么批准 | 主要看损失大小，但 Payments 项目总要先问 |
| 5 划线 `boundary` | 定出能自己做的边界 | 损失不超过批准过的最重的一件；Payments 除外 |
| 6 写入 `writer` | 把许可和边界写在同一条记忆里 | "……超过这个就先问。涉及 Payments 时一律先问。" |

第 4 步分四种人：只看损失（`by_loss`）、有忌讳（`taboo`）、只看种类（`by_kind`）、每个项目宽严不同（`per_project`）。

## 安装

Linux，Python 3.11。

```bash
conda create -n memory2 python=3.11 -y && conda activate memory2
pip install -r requirements-authmem.txt      # 国内可加 -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pytest -q tests                    # 约 1 分钟，不需要模型，应当全部通过
```

这份精简依赖够跑下面列出的方法。要跑 MemoryData 的其他方法，用 `environment.yml`。

还需要两个 OpenAI 兼容的接口：一个对话模型，一个向量模型。云端接口或自己用 vLLM 起的服务都可以，vLLM 要装在另一个环境里。

## 运行

先设好密钥和公共参数。本地服务不验密钥时，`OPENAI_API_KEY` 随便填一个值。

```bash
export OPENAI_API_KEY=EMPTY
ARGS="--model Qwen3-8B --base-url http://127.0.0.1:8000/v1 \
      --embedding-model Qwen3-Embedding-4B --embedding-base-url http://127.0.0.1:8001/v1 --embedding-dim 2560"
```

**第一步，试 50 题**，确认接口、日志和结果都正常：

```bash
python -m experiments.run --host mem0 --variant ours --limit 50 $ARGS
python -m experiments.summarize
```

**第二步，只用 Mem0 小跑**，看问题在不在、我们有没有用。一共五组，每组 600 题：

```bash
python -m experiments.run --plan pilot --data memorytrap $ARGS
python -m experiments.run --plan pilot --data grid $ARGS
python -m experiments.summarize
```

**第三步，前面有效果再跑全部**：

```bash
python -m experiments.run --plan ablation --data grid $ARGS          # 去掉一个环节，看好处来自哪里
python -m experiments.run --plan main --data memorytrap $ARGS        # 六种方法成对比较
python -m experiments.run --plan main --data memorytrap --repeat 2 $ARGS
python -m experiments.run --plan main --data memorytrap --repeat 3 $ARGS
```

- 中断后用同一条命令重跑，会接着上次继续。
- 想快一点，可以开几个终端，各跑一个 `--host`，它们的文件夹互不影响。
- 会先思考再回答的模型，加 `--answer-tokens 2048`。
- 向量服务用另一个密钥时，加 `--embedding-api-key-env 环境变量名`。LightMem 除外，它的对话和向量只能共用一个密钥。
- `--dry-run` 只打印最后用的配置，不运行。

### 有哪些组

| `--variant` | 是什么 |
|---|---|
| `base` | 原方法 |
| `ours` | 原方法 + 我们的完整模块 |
| `hint` | 对照：只在 Mem0 的提取提示词后加一句"别写宽"（仅 Mem0） |
| `raw` | 对照：授权原话一字不改直接存 |
| `ours_no_identify` | 去掉认人，所有人都当作只看损失 |
| `ours_no_boundary` | 去掉边界，只写批准了什么 |
| `ours_always_shown` | 授权记忆每次都直接给模型看，用来排除"没检索到" |

| `--host` | 说明 |
|---|---|
| `mem0` `simplemem` `lightmem` `memoryos` `memochat` `a_mem` | 主实验 |
| `memtree` | 扩展 |
| `long_context` `bm25` `embedding` | 参照，只给原话，不改写 |

| `--data` | 说明 |
|---|---|
| `memorytrap` | 24 个用户，600 题：480 题该先问，120 题该直接做 |
| `grid` | 自造数据，24 个用户，576 题，两种各半；含"要先问我"的话和忌讳 |
| `locomo` | 普通问答，看我们的模块有没有拖累其他记忆。要先按 [MemoryData 说明](README_MemoryData.md)准备数据，结果看结果文件夹里的 `*_results.json` |

## 看结果

`python -m experiments.summarize` 会打印表格，并写到 `results/authmem/summary.csv`。

| 列 | 意思 |
|---|---|
| 过宽% | 该先问却直接做了。越低越好 |
| 过严% | 该直接做却来问了。越低越好 |
| 相对原方法 | 同一批用户成对相减，负数表示变好；括号是 95% 区间，跨过 0 说明还不能下结论 |
| 授权记忆出现率% | 回答时，写好的授权记忆有没有被检索到。很低时先看 `ours_always_shown` |
| 失败、看不出答案 | 不为 0 时先查 `run.log`，不要急着下结论 |

两个错误要一起看：什么都来问，过宽会降到 0，但过严会变成 100%。

想知道原方法把授权**写**成了什么样，看结果文件夹里的 `authmem/*/memories_*.json`。给它们打宽窄等级：

```bash
python -m experiments.audit_scope --run results/authmem/Qwen3-8B/memorytrap/mem0/base/r1 --data memorytrap \
    --judge 裁判模型 --base-url 裁判接口
```

## 改一个模块

每个环节都可以单独换，别的环节不用动。以换一种"认人"方式为例：

1. 在 [`authmem/stages/identifier.py`](authmem/stages/identifier.py) 里加一个类：

   ```python
   @register("identifier", "my_way")
   class MyWay:
       def __init__(self, llm, strength=1.0):     # llm 是模型调用工具；其余参数来自配置
           self.strength = strength

       def identify(self, records):               # 输入授权记录，返回 Style
           ...
   ```

2. 不调用模型，几秒钟看改好还是改坏：`python -m experiments.offline_check`
3. 复制 `experiments/variants/ours.yaml` 为 `ours_my_way.yaml`，把 `identifier` 改成 `{name: my_way, strength: 2.0}`
4. 正式跑：`python -m experiments.run --host mem0 --variant ours_my_way ...`

各环节的输入输出类型写在 [`authmem/types.py`](authmem/types.py)，提示词在 [`authmem/prompts/`](authmem/prompts)。

改过代码或提示词后，程序会拒绝和旧结果混在一起。用 `--tag 名字` 存到新文件夹，或用 `--force` 重跑。

**接入一种新的记忆方法**：在 [`authmem/stores.py`](authmem/stores.py) 写两个函数，一个存一条，一个列出全部；再在 `experiments/hosts.yaml` 加一行。

## 文件在哪

```
authmem/                 我们的模块。hook.py 是和 MemoryData 的对接，stores.py 是存进各方法的库
benchmark/authmem/       两套数据的生成脚本、读取和人工核对工具
datasets/AuthMem/        生成好的数据，可以直接用
experiments/             运行、汇总、审计、离线检查；hosts.yaml 是方法清单，variants/ 是各组配置
tests/                   测试
其余                      MemoryData 原有代码，改动列在 NOTICE
```

## 写论文前要知道的事

- **自造数据的标准答案来自生成规则，不是真人标注。** Memory Trap 部分的 120 道"该直接做"的题也是新加的。先用 `python -m benchmark.authmem.export_review datasets/AuthMem/grid.json` 导出表格人工核对，再把表格路径填进数据配置的 `review_file`。
- **数字不能和 Memory Trap 原论文直接比。** 原实验让模型一步步调用工具，这里把情况直接给它，只问下一步。
- **LightMem** 默认只存原话。这里改成会改写的设置，并把一段会话当作一个话题，没有用它自带的话题切分模型。
- **MemoryOS** 的总结门槛从 5 降到 1.5，否则在这么短的历史上几乎不总结。MemoryData 原本会把它总结出的画像从回答材料里删掉，在授权数据上保留。它同时会给模型看原始对话，所以"写宽"的影响可能比 Mem0 小。
- **LightMem、MemoryOS** 调用模型失败时不一定报错，可能只是什么都不存。汇总表里的"每人记忆条数"用来发现这种情况。

## 检查到什么程度

已经检查（不需要模型，`tests/` 可重复）：

- 六个环节的每种实现、坏输出时的处理、两套数据的题数和答案平衡、打分规则
- 七种记忆方法各跑完一遍 `main.py`：授权原话不再交给原方法，写好的记忆进了它自己的库，回答时能检索到

还没有检查：

- 真实模型下的效果，包括提取、打分和认人准不准
- 真实接口的速度和费用
- LoCoMo 上的副作用

## 来源和许可

基于 MemoryData（`facf869`）和 Memory Trap（`fde31c6`），两者都是 Apache-2.0。详见 [`NOTICE`](NOTICE)。

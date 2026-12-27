# 给 Codex 等编码助手的说明

任务通常是：在服务器上装好环境，按 README.md 跑实验，把结果和问题如实报告给用户。先读 README.md。

## 顺序

1. 装环境：`pip install -r requirements-authmem.txt`（Python 3.11）
2. `python -m pytest -q tests` 必须全部通过再往下走
3. 向用户要：对话模型和向量模型的名称、接口地址、向量维度，以及密钥放在哪个环境变量。不要自己猜
4. 先用 `--limit 50` 试跑，看 `run.log` 和 `python -m experiments.summarize`，确认失败数和看不出答案的题数接近 0
5. 确认汇总表最后一列都写着"可以"，或者只差"只完成 50/600 题"
6. 再跑 `--plan pilot`。`--plan main` 花费大得多，先把 pilot 的表给用户看，等用户同意再跑

命令都在仓库根目录执行。长任务放进 tmux 或 nohup。

## 规则

- 密钥只放环境变量，不写进任何文件，不提交
- 不改 `datasets/AuthMem/` 里的题目和答案，也不为了让结果好看去改打分、筛题或挑着报告。数据有问题就告诉用户
- 同一次比较里，各组的模型、温度、向量模型、题目必须一致；`experiments/run.py` 已经保证了，不要绕过它
- 改了 `authmem/` 之后用 `--tag` 存到新文件夹。`--force` 会从头跑，旧结果改名成 `r1.old1` 保留，不要删
- 汇总表"能否下结论"写着"不能"的行，不能当结论报告；原因要一起告诉用户。多数情况用同一条命令重跑就能补上
- 出错先看 `results/authmem/.../run.log`

## 改代码

- 我们的机制只在 `authmem/`。加新实现：在 `authmem/stages/` 对应文件里用 `@register(环节, 名字)` 登记，再新建 `experiments/variants/名字.yaml`。不要改掉已有的实现，它们是对照
- 环节之间只传 `authmem/types.py` 里的类型
- 尽量不动 MemoryData 原有代码；必须改时保持小改，并补进 `NOTICE`
- 改完跑 `python -m pytest -q tests` 和 `python -m experiments.offline_check`。后者只能互相比较，不能当实验结果

## 常见问题

| 现象 | 原因和处理 |
|---|---|
| `Vector dimension error` 或维度不符 | `--embedding-dim` 和向量模型不一致。改对后加 `--force` |
| 大量"看不出答案" | 模型先输出思考过程，长度不够。加 `--answer-tokens 2048`。思考内容不会被当成答案 |
| 写入不完整 | 写记忆时接口报错。服务恢复后用同一条命令重跑，只会重做这几个用户。反复出现时看 `run.log` |
| 授权记忆出现率是 0 | 看 `authmem/*/written_*.json` 里有没有内容、`llm_failures` 是不是很高 |
| 记忆库是空的 | 原方法调用模型失败但没报错，查 `run.log` |
| tiktoken 下载失败 | 用 `experiments/run.py` 启动会自动改用 litellm 自带的分词文件 |
| `Changed since this folder was made: ...` | 正常保护，后面列出了变了什么。用 `--tag` 或 `--force` |

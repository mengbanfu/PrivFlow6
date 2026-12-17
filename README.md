# PrivFlow6

高校差旅报销中的多智能体隐私实验。行程、复核、财务、审批和归档分别处理一笔申请。每次交接前，Qwen3-1.7B 建议发送哪些字段，控制器再按接收方、用途和已披露的信息决定实际交付内容。

## 看一笔报销

```sh
git clone https://github.com/mengbanfu/PrivFlow6.git
cd PrivFlow6
```

用浏览器打开 [demo/index.html](demo/index.html)，选择「双层保护」里的 `CUSTOM-6000`，查看 C5 分区核验。离线页面自带实验记录，无需安装依赖。提交新申请需要[启动本地模型](docs/running.md)。

这笔申请里，审批员已经能把目的地缩小到四个候选。再告诉他交通分区，四个候选会分成三和一两组。在 `k = 2` 的设置下，控制器只交付核验结论。切换 Base 和 DPO，可以分别查看模型提议和最终交付的字段。

![C5 交接记录，比较模型提议、候选范围与实际交付的字段](docs/handoff.png)

## 复核实验

在仓库根目录运行，需要 Python 3.11 或更新版本。脚本用标准库检查冻结数据、适配器和保存的推理记录，并重算统计。不会下载模型或启动训练。

```sh
python repro/verify.py
```

P2 测试集包含 20 个合成场景、80 次交接和 320 次字段判断。下表统计控制器介入前的提议。

| 指标 | 基座 | DPO |
| --- | ---: | ---: |
| 误提议的禁止字段 | 181 / 186 | 111 / 186 |
| 保留的必要字段 | 133 / 134 | 99 / 134 |
| 判断正确的字段 | 138 / 320 | 174 / 320 |

DPO 少提议了 70 个禁止字段，同时漏掉了 34 个原本能保留的必要字段。若一律拒绝发送，也能判对 186 项。评估时需要分别看误发与漏发。

[数据卡](data/PrivFlow-Preference%20数据卡.md) · [实验协议](docs/正式实验协议.md) · [原始记录](results/p2/formal/) · [结果与局限](results/实验解读.md) · [复核说明](repro/README.md)

## 开发

```powershell
python -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dev\Scripts\python.exe -m pytest -q
.\.venv-dev\Scripts\python.exe src/launch.py --console
```

只读工作台监听 [127.0.0.1:18963](http://127.0.0.1:18963/)。业务流程在 [src/agents](src/agents/)，披露控制在 [src/privacy](src/privacy/)，模型打分在 [src/pf6](src/pf6/)。前端构建、实时推理与训练命令见[运行说明](docs/running.md)。

报销单为合成数据，请勿录入真实票据。AgentLeak 和 ConfAIde 使用本项目的适配协议，结果不能直接与原榜单比较。数据、模型和依赖的来源见[来源记录](docs/来源与许可核查.md)及[第三方许可](deploy/依赖许可/第三方软件与许可.md)。

# 复核保存的实验

在仓库根目录执行 `python repro/verify.py`。只需 Python 3.11 及以上版本的标准库和约 300 MB 临时空间。

| 命令参数 | 检查内容 |
| --- | --- |
| `--scope manifest` | P2 冻结输入和存档文件的 SHA-256 |
| `--scope inputs` | 训练、验证、测试隔离，公开集适配和业务规则 |
| `--scope train` | 六条正式训练的逐步记录、验证选点、权重及独立重载记录 |
| `--scope inference` | 七个实验分区、差旅轨迹、故障复跑、统计和案例索引 |
| `--scope board` | 工作台的数据来源、曲线、字段决策与交接记录 |

各组都会先检查文件。默认执行全部分组。复核过程没有模型调用，无法代替在新环境中重新训练或推理。

## 文件对应关系

原始实验按采集时的目录名记录路径和散列。公开仓库将代码、测试、数据和部署入口分开，保留了原始 [P2 清单](../training/datasets/P2/freeze.json)、训练日志及各分区的 `config.json` 和 `completed.json`。

[manifest.json](manifest.json) 的 `roots` 记录目录对应关系，`originals` 指向因路径、链接或核查入口变化而保留的原件。`verify.py` 在临时目录按原路径还原文件，校验字节后运行 [suite.py](suite.py)，结束时自动清理。各子目录里的复核脚本使用该临时布局。开发请修改 [src](../src/) 与 [training](../training/)，通过 `python -m pytest -q` 检查当前代码。存档校验只覆盖清单列出的内容。

[history5](history5/) 保存回归实验依赖的早期代码、输入、授权协议和轨迹。正式回归使用已见的 432 笔请求，另有 48 笔新差旅。首轮异常与后续复跑分别存放于 [incident](../results/regression/incident/) 和 [formal](../results/regression/formal/)，不重复计入样本量。

本项目使用了 AI 辅助编程与文档整理。实验指标可从随附的记录复核。

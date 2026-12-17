# 本地运行

在仓库根目录执行命令。以下示例使用 64 位 Windows、PowerShell 和 Python 3.11。演示中的报销单、角色、授权和历史均用于实验，服务只监听本机。

## 回放与接口开发

直接在本地浏览器打开 [工作台](../demo/index.html) 或 [五角色历史实验](../demo/history.html)。前者可导出单据记录，后者可下载五角色统计 CSV。把 HTML 下载到本地后再打开，GitHub 文件预览不会执行其中的脚本。

需要调试后端时使用单独的开发环境。仓库已带前端构建产物。

```powershell
python -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-dev\Scripts\python.exe src/launch.py --console
```

打开 <http://127.0.0.1:18963/>。只读实例不加载推理模型，不能提交新申请。终端按 Ctrl+C 退出。

修改 [React 组件](../src/frontend/) 后，使用 Node.js 24 重建服务端静态资源和离线页面。

```powershell
cd src/frontend
npm ci
npm run build
npm run build:offline
cd ../..
```

## 实时推理

需要支持 CUDA 和 BF16 的 NVIDIA 显卡。准备程序会创建独立的 `.venv`，下载锁定版本的 Python 依赖、Qwen3-1.7B 基座、三份 GGUF 和 llama.cpp b13332。首次运行需要联网和足够的磁盘空间。业务模型为 Qwen3-4B-Instruct-2507、Ministral-3-3B-Instruct-2512 和 LFM2.5-1.2B-Instruct。基座版本与校验值见[文件清单](../training/configs/qwen3_files.json)，业务模型地址与校验值见[下载脚本](../deploy/prepare.py)。

```powershell
python deploy/bootstrap.py --local-business
.\.venv\Scripts\python.exe deploy/bootstrap.py --check
.\.venv\Scripts\python.exe src/launch.py
```

在「系统总览」确认三个业务服务和 DPO 均已就绪。在「双层保护」选择一笔合成申请，点击「实时运行同单对照」。只有显示「本次实测」的结果来自新请求。

- 省略 `--local-business` 时，准备程序可以复用相邻 PrivFlow5 目录内通过校验的 GGUF 和运行库。
- 加 `--low` 启动可把业务模型放到 CPU。建议模型仍需要 CUDA。
- 端口 18963 供工作台使用，18964 至 18966 供业务模型使用。在另一个终端执行 `.\.venv\Scripts\python.exe deploy/stop.py` 可停止当前副本。
- 运行时的本地密钥、授权库和进程标记保存在 `work/`，不要提交或发送这些文件。

## 训练与重新评测

先关闭实时服务。只需要训练时，可以用 `python deploy/bootstrap.py --training-only` 准备环境和基座。保存的六个正式适配器在 [training/adapters](../training/adapters/)。建议先运行小样本检查，再创建独立实验。

```powershell
.\.venv\Scripts\python.exe training/scripts/manage.py check
.\.venv\Scripts\python.exe training/scripts/manage.py smoke
.\.venv\Scripts\python.exe training/scripts/manage.py train --config dpo --name local_dpo_01
```

如训练中断且断点已保存，可用 `training/scripts/manage.py resume --name local_dpo_01` 续跑。断点不会随仓库分发。训练日志按实验名写入 `training/logs/`。

以下命令使用已发布的权重，依次重跑字段选择与差旅流程。第二条命令要求三份业务模型。要切换到自己的 DPO 运行，在命令后加 `--dpo-run local_dpo_01`。

```powershell
.\.venv\Scripts\python.exe training/evaluation/evaluate.py --section p2 --name retest_p2_01
.\.venv\Scripts\python.exe training/evaluation/business_run.py --section travel --name run_travel_01
```

新结果位于 `results/<分区>/<实验名>/`。每次使用新名称，避免覆盖原记录。比较前请核对实验配置、数据版本、模型批量大小和统计分母。只想复查已保存的数字时，使用 [离线复核](../repro/README.md) 即可。

"""PrivFlow6 package / licence evidence. Python 3.11+, stdlib only, no network or package imports."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import re
import sys
import zipfile
from collections import defaultdict
from importlib.metadata import Distribution
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY, ROOT = HERE.parent, HERE.parent.parent
SOURCE, TRAIN = ROOT / "01_项目源码", ROOT / "04_模型训练"
FRONT, CFG = SOURCE / "frontend", TRAIN / "configs"
SITE = ROOT / ".venv/Lib/site-packages"
ARCHIVE = "LICENSES.zip"
REPORT = "第三方软件与许可.md"
INDEX = "依赖清单.json"
NOTICE = "THIRD_PARTY_NOTICES.txt"
UPSTREAM = "上游核查.json"
SUMS = "checksums.sha256"

# Project purpose, not a trace of a particular run.
PY_ROLES = {
    "torch": ("训练与推理", "张量、梯度、策略与参考得分、CUDA 资源记录"),
    "transformers": ("训练与推理", "本地 AutoTokenizer、因果模型、BitsAndBytesConfig"),
    "peft": ("训练与推理", "插入、保存、加载及切换 LoRA 适配器"),
    "accelerate": ("模型支撑", "Transformers 与 PEFT 的设备放置依赖，未据此认定做了分布式训练"),
    "bitsandbytes": ("训练与推理", "NF4 加载与 Linear4bit 层核对"),
    "tokenizers": ("模型支撑", "Transformers 的分词后端依赖"),
    "safetensors": ("训练与推理", "基座文件格式及适配器重载检查"),
    "huggingface-hub": ("模型支撑", "模型库依赖与版本登记，在线下载脚本另用 requests"),
    "numpy": ("评测", "指标计算与数值运算"),
    "scipy": ("分析环境", "科学计算依赖，是否参与单次评测看脚本和日志"),
    "pandas": ("分析环境", "表格分析环境，安装记录不证明用其计算了指标"),
    "matplotlib": ("制图环境", "绘图环境，字体与其他附加声明随包留存"),
    "pillow": ("制图环境", "图像处理依赖，附带编解码库另有声明"),
    "fastapi": ("业务服务", "后端路由、接口和请求处理"),
    "pydantic": ("业务服务", "校验输入及业务数据结构"),
    "uvicorn": ("业务服务", "ASGI 本地服务入口"),
    "httpx": ("业务服务", "连接及检查本机业务模型服务"),
    "sqlalchemy": ("业务服务", "共享记忆和审计记录的数据库访问"),
    "cryptography": ("业务服务", "安全存储模块的 AESGCM 接口"),
    "pytest": ("开发测试", "回归与评测测试用例"),
    "hypothesis": ("开发测试", "协议性质测试"),
    "ruff": ("开发测试", "静态检查工具，安装记录不证明已通过检查"),
    "playwright": ("开发测试", "浏览器自动化环境，浏览器安装件单列于核查范围之外"),
    "requests": ("资源准备", "被 fetch_base.py、fetch_parallel.py 和 local_torch.py 显式导入"),
    "pip": ("环境工具", "安装包管理与 pip check"),
    "setuptools": ("环境工具", "虚拟环境内的打包支持工具"),
}
JS_ROLES = {
    "react": ("客户端", "工作台组件和状态"),
    "react-dom": ("客户端", "挂载工作台与离线回放根组件"),
    "antd": ("客户端", "业务表单、表格和界面控件"),
    "@xyflow/react": ("客户端", "Network.tsx 中的智能体关系图"),
    "echarts": ("客户端", "Plots.tsx 选择性导入图表、组件与渲染器"),
    "lucide-react": ("客户端", "界面图标，保留 Feather 衍生图标的 MIT 说明"),
    "typescript": ("构建", "tsc 类型检查和编译"),
    "vite": ("构建", "开发服务器与前端生产构建"),
    "@vitejs/plugin-react": ("构建", "vite.config.ts 引用的 React 插件"),
    "@types/react": ("类型", "React 的 TypeScript 声明"),
    "@types/react-dom": ("类型", "React DOM 的 TypeScript 声明"),
    "prettier": ("开发", "代码排版工具，根清单 devDependencies"),
    "esbuild": ("构建", "buildViewer.mjs 和 buildEvidence.mjs 直接导入以打包离线页"),
}
# Manual labels from the installed licence texts where metadata is absent or abbreviated.
PY_TEXT = {
    "colorama": "BSD-3-Clause",
    "contourpy": "BSD-3-Clause",
    "cycler": "BSD-3-Clause",
    "jinja2": "BSD-3-Clause",
    "kiwisolver": "BSD-3-Clause",
    "mpmath": "BSD-3-Clause",
    "numpy": "BSD-3-Clause",
    "pandas": "BSD-3-Clause",
    "scipy": "BSD-3-Clause",
    "sympy": "BSD-3-Clause",
    "fastapi": "MIT",
    "pytest": "MIT",
    "ruff": "MIT",
    "setuptools": "MIT",
    "matplotlib": "Matplotlib License（含早期版本条款）",
    "safetensors": "Apache-2.0",
    "tokenizers": "Apache-2.0",
    "python-dateutil": "BSD-3-Clause / 部分贡献 Apache-2.0",
}
NOTES = {
    "python-dateutil": "METADATA 标注 BSD-3-Clause。LICENSE 首段指明 2017-12-01 后和重授权贡献另适用 Apache-2.0，连同 AUTHORS.md 保留。",
    "matplotlib": "LICENSE 和 DejaVu、STIX 字体条款分别保留。",
    "torch": "保留 wheel 的长版 LICENSE 与 NOTICE。主许可证不能概括所附库和 CUDA 组件。",
    "numpy": "保留嵌入的原生库条款及随机数等子模块许可。",
    "scipy": "保留原生库、ARPACK、Qhull、PocketFFT 等子组件许可。",
    "echarts": "同时保留 NOTICE 和 licenses/LICENSE-d3，部分 d3.js 子组件带独立 BSD-3-Clause 条款。",
    "lucide-react": "LICENSE 含 ISC 及部分衍生自 Feather 图标的 MIT 许可。",
    "caniuse-lite": "浏览器兼容性数据，包内署名 Ben Briggs，按 CC BY 4.0 记录。未把该包当作模型数据。",
    "playwright": "含驱动及 ThirdPartyNotices；不核定另装的浏览器二进制。",
    "cryptography": "包主体双许可，原样保留两份正文，未据此推定所含原生库均按相同条款发布。",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def under(base, name):
    path = base / name
    require(path.resolve().is_relative_to(base.resolve()), f"路径超出范围 {name}")
    return path


def archive_file(archive, source, area, prefix):
    require(not source.is_symlink(), f"不处理符号链接 {source.name}")
    path = source.relative_to(area).as_posix()
    require(".." not in path.split("/") and source.resolve().is_relative_to(area.resolve()), path)
    data = source.read_bytes()
    require(data, f"空许可 {path}")
    key = f"{prefix}/{path}"
    require(key not in archive, f"重复原文路径 {key}")
    archive[key] = data
    return {"path": path, "sha256": sha(data), "bytes": len(data), "archive": key}


def load_sources():
    data = read(HERE / UPSTREAM)
    for item in data["licenses"]:
        raw = under(HERE, item["file"]).read_bytes()
        if "git_blob" in item:
            require(git_blob(raw) == item["git_blob"], f"上游 Git blob 不符 {item['file']}")
        if "sha256" in item:
            require(sha(raw) == item["sha256"], f"上游散列不符 {item['file']}")
        item["sha256"] = sha(raw)
    return data


def pinned(path):
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, version = line.strip().split("==")
        require(norm(name) not in result, f"重复锁定 {name}")
        result[norm(name)] = version
    return result


def python_declarations():
    locked = pinned(CFG / "environment.lock")
    direct = pinned(CFG / "requirements-local.txt")
    entries = {}
    for raw in (CFG / "requirements.in").read_text("utf-8-sig").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if " @ " in raw:
            name, url = raw.strip().split(" @ ", 1)
            require(
                name == "torch" and url.startswith("https://download.pytorch.org/whl/cu124/torch-"),
                "直接 URL 变化，请检查来源",
            )
            version = url.split("torch-", 1)[1].split("-cp", 1)[0].replace("%2B", "+")
        else:
            name, version = raw.strip().split("==")
        key = norm(name)
        require(
            key not in entries and direct.get(key) == locked.get(key) == version, f"声明或锁不符 {name}"
        )
        entries[key] = raw.strip()
    require(set(direct) == set(entries), "两个 Python 直接清单不一致")
    return locked, entries


def python_license(key, metadata):
    expression = metadata.get("License-Expression", "")
    legacy = metadata.get("License", "").strip()
    classes = [v for v in metadata.get_all("Classifier", []) if v.startswith("License ::")]
    label = PY_TEXT.get(key, expression or legacy)
    if label in ("Apache", "Apache 2.0", "Apache 2.0 License"):
        label = "Apache-2.0"
    require(label and len(label) < 120, f"需人工确认 Python 许可 {key}")
    raw = {"expression": expression, "classifiers": classes}
    if legacy:
        raw["license"] = legacy if len(legacy) < 120 else legacy.splitlines()[0] + " […]"
    return label, raw


def verify_record(file, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    require(
        file.hash and file.hash.mode == "sha256" and file.hash.value == digest and file.size == len(data),
        f"RECORD 校验失败 {file}",
    )


def python_rows(archive, extra):
    locked, direct = python_declarations()
    require(SITE.is_dir(), "未找到项目 .venv/Lib/site-packages，精简副本请用默认核查")
    dist = {}
    for path in sorted(SITE.glob("*.dist-info")):
        obj = Distribution.at(path)
        key = norm(obj.name)
        require(key not in dist, f"存在同名发行包 {key}")
        dist[key] = (path, obj)
    require(
        set(dist) == set(locked) | {"pip", "setuptools"},
        "锁外包或缺包 " + str(sorted(set(dist) ^ (set(locked) | {"pip", "setuptools"}))),
    )
    require(not list(SITE.glob("*.egg-info")), "存在未登记的 egg-info 发行包")
    parents = defaultdict(set)
    # Keep declared markers as evidence. They are not a runtime import trace.
    for key, (_, obj) in dist.items():
        for req in obj.requires or []:
            if "extra" in req.partition(";")[2]:
                continue
            name = norm(re.match(r"[\w.-]+", req)[0])
            if name in locked:
                parents[name].add(obj.name)
    rows = []
    for key, (path, obj) in sorted(dist.items()):
        meta, version, name = obj.metadata, obj.version, obj.name
        require(key not in locked or locked[key] == version, f"安装版本不符 {name} {version}")
        kind = "直接" if key in direct else "间接" if key in locked else "环境工具"
        if kind == "间接":
            require(parents[key], f"间接包无上游声明 {name}")
        if kind != "间接":
            require(key in PY_ROLES, f"请复核用途 {name}")
        purpose, use = PY_ROLES.get(key, ("间接支持", "上游声明 " + "、".join(sorted(parents[key]))))
        label, fields = python_license(key, meta)
        files = []
        meta_file = path / "METADATA"
        data = meta_file.read_bytes()
        recorded = False
        for file in obj.files or []:
            if file.as_posix() == meta_file.relative_to(SITE).as_posix():
                verify_record(file, data)
                recorded = True
            if not re.match(
                r"(?i)^(licen[cs]e|copying|notice|copyright|third[-_]*party|authors)(?:$|[.\-_]|notices?)",
                file.name,
            ):
                continue
            info = archive_file(archive, under(SITE, file), SITE, "python")
            verify_record(file, archive[info["archive"]])
            files.append(info)
        require(recorded, f"缺少 METADATA 记录 {name}")
        upstream = extra.get((name, version))
        require(files or upstream, f"未找到许可正文 {name}")
        source = (
            direct[key].split(" @ ")[1] if key == "torch" else f"https://pypi.org/project/{name}/{version}/"
        )
        row = dict(
            name=name,
            version=version,
            normalized=key,
            relationship=kind,
            declared=direct.get(key),
            locked=key in locked,
            role=purpose,
            use=use,
            source=source,
            license=label,
            license_metadata=fields,
            notes=NOTES.get(key),
            metadata_path=relative(meta_file),
            metadata_sha256=sha(data),
            declared_parents=sorted(parents[key]),
            raw_requirements=[r for r in obj.requires or [] if "extra" not in r.partition(";")[2]],
            files=files,
            supplement=upstream,
            distribution="本机项目虚拟环境",
        )
        rows.append(row)
    return rows


def npm_tree():
    base = FRONT / "node_modules"
    require(base.is_dir(), "未找到 node_modules，精简副本请用默认核查")
    paths = set()
    for child in base.iterdir():
        if child.name.startswith(".") or not child.is_dir():
            continue
        items = list(child.iterdir()) if child.name.startswith("@") else [child]
        for path in items:
            if not path.is_dir():
                continue
            require(
                (path / "package.json").is_file() and not (path / "node_modules").is_dir(),
                f"发现未登记或嵌套的 npm 包，请复核该依赖树 {path.name}",
            )
            paths.add(path.relative_to(FRONT).as_posix())
    return paths


def npm_graph():
    declared = read(FRONT / "package.json")
    lock = read(FRONT / "package-lock.json")
    require(lock["lockfileVersion"] == 3, "要求 lockfileVersion 3")
    packages = dict(lock["packages"])
    root = packages.pop("")
    for group in ["dependencies", "devDependencies"]:
        require(root.get(group) == declared.get(group), f"package.json 与锁定不符 {group}")
    direct = root["dependencies"] | root["devDependencies"]
    require(set(direct) == set(JS_ROLES) - {"esbuild"}, "根依赖变化，请复核用途")
    by_name = {k.removeprefix("node_modules/"): v for k, v in packages.items()}
    require(all("/node_modules/" not in k for k in packages), "出现嵌套 npm 锁，请重新核对解析路径")
    installed = npm_tree()
    hidden = read(FRONT / "node_modules/.package-lock.json")["packages"]
    require(installed == set(hidden) and installed <= set(packages), "安装树、隐藏锁或根锁不一致")
    for key in installed:
        for field in ("version", "integrity", "license", "resolved"):
            require(hidden[key].get(field) == packages[key].get(field), f"安装锁不一致 {key} {field}")
    # Use only dependency and optionalDependency edges, not peer/dev edges of third parties.
    parents, roots = defaultdict(set), defaultdict(set)
    for name in sorted(direct):
        queue, seen = [name], set()
        while queue:
            current = queue.pop()
            if current in seen:
                continue
            seen.add(current)
            roots[current].add(name)
            for group in ["dependencies", "optionalDependencies"]:
                for dep in by_name[current].get(group, {}):
                    if dep in by_name:
                        parents[dep].add(current)
                        queue.append(dep)
    require(set(roots) == set(by_name), "发现未归属 npm 包")
    return root, by_name, roots, parents, installed


def old_notices():
    raw = (DEPLOY / "前端依赖许可.txt").read_text("utf-8-sig")
    headers = list(
        re.finditer(r"^---- (\S+) (\S+) · (.+?) · https://www.npmjs.com/package/\S+ ----$", raw, re.M)
    )
    result = {}
    for i, header in enumerate(headers):
        name, version, label = header.groups()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(raw)
        require(name not in result, "历史前端许可标题重复")
        result[name] = (version, label, raw[header.end() : end].strip())
    return result


def license_candidates(path):
    # Exclude JS Notice components, icon names beginning Copyright..., and similar false positives.
    for child in sorted(path.rglob("*")):
        if re.fullmatch(
            r"(?i)(?:(?:.*\.)?licen[cs]e|copying|notice|authors|copyrightnotice|third[-_]*party[-_]*notice(?:s|text)?)(?:[-_.][\w.-]+)?",
            child.name,
        ):
            if (
                child.suffix.lower() not in {".js", ".ts", ".mjs", ".cjs", ".tsx", ".map"}
                and child.is_file()
            ):
                yield child


def npm_rows(archive, extra):
    root, packages, roots, parents, installed = npm_graph()
    previous = old_notices()
    require({"node_modules/" + k for k in previous} == installed, "原前端许可与本机已安装包集合不同")
    users = {name for name, (role, _) in JS_ROLES.items() if role == "客户端"}
    rows = []
    for name, pkg in sorted(packages.items()):
        key = "node_modules/" + name
        version, label = pkg["version"], pkg["license"]
        active = key in installed
        direct = name in root["dependencies"] or name in root["devDependencies"]
        kind = "直接" if direct else "间接"
        client = sorted(roots[name] & users)
        dev = sorted(roots[name] - users)
        role = "客户端依赖链" if client else "构建依赖链"
        use = "引入自 " + "、".join(sorted(parents[name]))
        if name == "csstype" or name.startswith("@types/"):
            role = "类型"
        if name in JS_ROLES:
            role, use = JS_ROLES[name]
        if name == "caniuse-lite":
            use = "构建工具的浏览器兼容性数据"
        if not active:
            require(pkg.get("optional") and (pkg.get("os") or pkg.get("cpu")), f"缺少非平台可选包 {name}")
            require(
                ("win32" not in pkg.get("os", ["win32"]) or "x64" not in pkg.get("cpu", ["x64"])),
                f"Windows x64 可选包未安装 {name}",
            )
            role, use = "其他平台", "仅由锁文件记录，当前机器未安装"
        require(
            pkg["resolved"].startswith("https://registry.npmjs.org/")
            and pkg["integrity"].startswith("sha512-"),
            f"需核查下载来源 {name}",
        )
        source = f"https://www.npmjs.com/package/{name}/v/{version}"
        row = dict(
            name=name,
            version=version,
            relationship=kind,
            installed=active,
            declared_group=(
                "dependencies"
                if name in root["dependencies"]
                else "devDependencies"
                if name in root["devDependencies"]
                else None
            ),
            source=source,
            tarball=pkg["resolved"],
            integrity=pkg["integrity"],
            license=label,
            role=role,
            use=use,
            client_roots=client,
            tool_roots=dev,
            declared_parents=sorted(parents[name]),
            optional=bool(pkg.get("optional")),
            os=pkg.get("os"),
            cpu=pkg.get("cpu"),
            files=[],
            notes=NOTES.get(name),
            supplement=None,
            distribution=(
                "仅锁定"
                if not active
                else "本地开发、构建或类型支持"
                if role in ("构建", "开发", "构建依赖链", "类型")
                else "前端依赖，可能进入构建产物"
            ),
        )
        if active:
            folder = under(FRONT, key)
            metadata = folder / "package.json"
            local = read(metadata)
            require(
                (local.get("name"), local.get("version"), local.get("license")) == (name, version, label),
                f"安装元数据与 npm 锁不符 {name}",
            )
            old_ver, old_label, old_body = previous[name]
            require((old_ver, old_label) == (version, label), f"原前端许可标题不符 {name}")
            row.update(
                metadata_path=relative(metadata),
                metadata_sha256=sha(metadata.read_bytes()),
                repository=local.get("repository"),
                legacy_nonempty=bool(old_body),
            )
            for file in license_candidates(folder):
                item = archive_file(archive, file, FRONT / "node_modules", "npm")
                content = file.read_text(encoding="utf-8-sig").strip()
                item["in_previous_notice"] = bool(content and content in old_body)
                row["files"].append(item)
            supplement = extra.get((name, version))
            if supplement:
                row["supplement"] = supplement
                if "npm_release" in supplement:
                    require(
                        supplement["npm_release"]["integrity"] == pkg["integrity"],
                        f"npm 版本证据不符 {name}",
                    )
                if "index_git_blob" in supplement:
                    require(
                        git_blob((folder / "index.js").read_bytes()) == supplement["index_git_blob"]
                        and git_blob((folder / "README.md").read_bytes()) == supplement["readme_git_blob"],
                        f"后补许可对应的代码或说明已变化 {name}",
                    )
            require(row["files"] or supplement, f"缺少许可 {name}")
        rows.append(row)
    return rows


def runtime(source):
    nodes = ast.parse((DEPLOY / "prepare.py").read_text(encoding="utf-8-sig")).body
    entries = next(
        ast.literal_eval(n.value)
        for n in nodes
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ASSETS" for t in n.targets)
    )
    release = source["release"]
    manifest = read(DEPLOY / "runtime-manifest.json")
    published = {
        f["file"]: f["sha256"]
        for asset in release["assets"].values()
        for f in asset["binaries"]
        if f["listed_by_runtime_manifest"]
    }
    require(published == manifest, "b13332 ZIP 内部文件记录与项目运行库清单有差异")
    model_use = {
        "qwen.gguf": ("Qwen3-4B-Instruct-2507", "Apache-2.0（模型卡）", "差旅业务角色文本推理"),
        "mini.gguf": (
            "Ministral-3-3B-Instruct-2512",
            "Apache-2.0（模型卡）",
            "差旅业务角色文本推理，未用多模态",
        ),
        "lfm.gguf": ("LFM2.5-1.2B-Instruct", "LFM Open License 1.0", "归档角色意图判断"),
    }
    result = []
    for name, url, digest in entries:
        if name.endswith(".zip"):
            require(
                release["assets"][name]["sha256"] == digest and f"/{release['tag']}/" in url,
                "部署 ZIP 发布证据不一致",
            )
            label, lic, scope = (
                ("llama.cpp Windows x64", "MIT（仓库主体，其他组件另计）", "启动本机 GGUF 服务")
                if name == "llama.zip"
                else ("CUDA 12.4 Windows x64", "NVIDIA CUDA Toolkit EULA", "GGUF 服务配套 cuBLAS 与 cudart")
            )
            revision = release["tag"]
        else:
            label, lic, scope = model_use[name]
            revision = url.split("/resolve/")[1].split("/")[0]
        result.append(
            dict(
                file=name,
                name=label,
                revision=revision,
                source=url,
                expected_sha256=digest,
                license=lic,
                use=scope,
                distribution="本机资源，按 models.py 优先本项目，再查既有目录",
            )
        )
    qwen = read(CFG / "qwen3_files.json")
    result.append(
        dict(
            name=qwen["repo"],
            revision=qwen["revision"],
            license=qwen["license"],
            source=f"https://huggingface.co/{qwen['repo']}/tree/{qwen['revision']}",
            use="隐私建议模型训练与推理基座，按配置加载 NF4 或 BF16",
            distribution="模型资源单列，适配器不含完整基座",
        )
    )
    return result


def scan():
    reference = load_sources()
    extra = {(r["name"], r["version"]): r for r in reference["licenses"]}
    archive = {}
    py, js = python_rows(archive, extra), npm_rows(archive, extra)
    archive["model/Qwen3-1.7B/LICENSE"] = (TRAIN / "base/Qwen3-1.7B/LICENSE").read_bytes()
    qwen = read(CFG / "qwen3_files.json")
    expected = next(x for x in qwen["files"] if x["rfilename"] == "LICENSE")
    require(git_blob(archive["model/Qwen3-1.7B/LICENSE"]) == expected["blobId"], "训练基座许可散列不符")
    archive["model/LFM-LICENSE.txt"] = (DEPLOY / "LFM-LICENSE.txt").read_bytes()
    for file in ("esbuild/LICENSE.md", "@ant-design/colors/LICENSE"):
        target = "@esbuild/win32-x64" if file.startswith("esbuild") else "@ant-design/icons-svg"
        upstream = next(x for x in reference["licenses"] if x["name"] == target)
        require(sha(archive["npm/" + file]) == upstream["sha256"], f"补充正文来源变化 {target}")
    torch = read(TRAIN / "logs/torch_payload_install.json")
    require(
        torch["installed"]
        and torch["version"] == next(r["version"] for r in py if r["name"] == "torch")
        and sha((TRAIN / "logs/torch.upstream.RECORD").read_bytes()) == torch["record_sha256"],
        "本机 torch 复用记录不符",
    )
    pins = [
        CFG / "requirements.in",
        CFG / "requirements-local.txt",
        CFG / "environment.lock",
        CFG / "qwen3_files.json",
        FRONT / "package.json",
        FRONT / "package-lock.json",
        DEPLOY / "前端依赖许可.txt",
        DEPLOY / "runtime-manifest.json",
        DEPLOY / "prepare.py",
        DEPLOY / "LFM-LICENSE.txt",
        TRAIN / "logs/torch_payload_install.json",
        TRAIN / "logs/torch.upstream.RECORD",
    ]
    data = dict(
        format="PrivFlow6 package inventory v1",
        evidence_date=reference["evidence_date"],
        scope="Windows x64, CPython 3.11. Package metadata and licence evidence, not execution traces.",
        python=py,
        npm=js,
        deployment=runtime(reference),
        host_tools=reference["host_tools"],
        source_notes=reference,
        torch_payload_record=torch,
        evidence_sha256={relative(p): sha(p.read_bytes()) for p in pins},
        archive_sha256={k: sha(v) for k, v in sorted(archive.items())},
    )
    return data, archive


DETAIL = "依赖明细.md"


def facts(data):
    py, js = data["python"], data["npm"]
    local = [r for r in js if r["installed"]]
    return dict(
        py=len(py),
        locked=sum(r["locked"] for r in py),
        direct_py=sum(r["relationship"] == "直接" for r in py),
        indirect_py=sum(r["relationship"] == "间接" for r in py),
        tools=sum(r["relationship"] == "环境工具" for r in py),
        js=len(js),
        local=len(local),
        direct_js=sum(r["relationship"] == "直接" for r in local),
        indirect_js=sum(r["relationship"] == "间接" for r in local),
        candidates=sum(r["distribution"].startswith("前端依赖") for r in local),
        dev=sum(r["distribution"].startswith("本地") for r in local),
        optional=len(js) - len(local),
        files=len(data["archive_sha256"]),
        supplements=len(data["source_notes"]["licenses"]),
    )


def link(row):
    page = "https://download.pytorch.org/whl/cu124/torch/" if row["name"] == "torch" else row["source"]
    return f"[{row['name']} {row['version']}]({page})"


def release_page(row, release):
    if row.get("file", "").endswith(".zip"):
        return release["source"]
    if "/resolve/" in row["source"]:
        return row["source"].split("/resolve/")[0] + "/tree/" + row["revision"]
    return row["source"]


def table(rows, include_relation=False):
    header = (
        "| 软件与版本 | " + ("关系 | " if include_relation else "") + "用途 | 主体许可 | 项目中的位置 |"
    )
    lines = [header, "|" + " --- |" * (5 if include_relation else 4)]
    for row in rows:
        use = row["use"]
        if not row.get("installed", True):
            system = " / ".join(row.get("os") or ["*"])
            cpu = " / ".join(row.get("cpu") or ["*"])
            use = f"{system} · {cpu}，本机未安装"
        rel = f"{row['relationship']} | " if include_relation else ""
        lines.append(f"| {link(row)} | {rel}{row['role']} | {row['license']} | {use} |")
    return "\n".join(lines)


def details(data):
    py, js = data["python"], data["npm"]
    parts = [
        "# 逐包许可明细",
        "先看[答辩说明](第三方软件与许可.md)。名称指向对应版本的发布来源。主许可是包级读法，原文、附带声明与独立条款见 [LICENSES.zip](LICENSES.zip)、[上游许可](上游许可/)和[清单](依赖清单.json)。",
        "“引入自”和“上游声明”列出直接父包。Python 略去带 extra 的可选声明，保留其他声明及其条件表达式，关系可随平台、解释器版本变化。npm 只沿 dependencies 与 optionalDependencies 跟踪，不把 peer 声明当成安装记录。",
    ]
    for title, rows in [
        ("Python 直接声明", [r for r in py if r["relationship"] == "直接"]),
        ("Python 间接依赖", [r for r in py if r["relationship"] == "间接"]),
        ("Python 环境工具", [r for r in py if not r["locked"]]),
        ("npm 直接声明", [r for r in js if r["relationship"] == "直接"]),
        ("npm 已安装的间接依赖", [r for r in js if r["installed"] and r["relationship"] == "间接"]),
        ("npm 仅锁定的其他平台可选项", [r for r in js if not r["installed"]]),
    ]:
        parts.extend([f"## {title}（{len(rows)}）", table(rows)])
    return "\n\n".join(parts) + "\n"


def report(data):
    count = facts(data)
    py, js = data["python"], data["npm"]
    source = data["source_notes"]
    names = "、".join(f"`{r['name']}`" for r in js if r.get("legacy_nonempty") is False)
    missed = [f["path"] for r in js for f in r["files"] if not f["in_previous_notice"]]
    attachments = "\n".join(f"- `npm/{path}`" for path in missed)
    release = source["release"]
    extras = "\n".join(
        f"| [{r['name']} {r['version']}]({release['source'] if 'archive_entry' in r else r['url']}) "
        f"| [原文]({r['file']}) | {r['comment']} |"
        for r in source["licenses"]
    )
    tools = "\n".join(
        f"| {link(r)} | [{r['license']}]({r['license_source']}) | {r['scope']} |"
        for r in source["host_tools"]
    )
    binaries = [f for asset in release["assets"].values() for f in asset["binaries"]]
    used = sum(f["listed_by_runtime_manifest"] for f in binaries)
    models = "\n".join(
        f"| [{r['name']}]({release_page(r, release)}) | `{r['revision'][:12]}` | {r['license']} | {r['use']} |"
        for r in data["deployment"]
    )
    return f"""# PrivFlow6 使用了哪些第三方软件

核查日期为 {data["evidence_date"]}。答辩时可以先说明，**隐私建议模型通过 PyTorch、Transformers、PEFT 和 bitsandbytes 实现本地训练与加载，业务智能体另用 llama.cpp 运行 GGUF。** 项目用自己的代码计算偏好损失、连接控制器并记录最终动作。引用论文、调用第三方库与分发模型文件是三件需要分开说明的事。

[逐包明细]({DETAIL}) · [机器可读清单]({INDEX}) · [第三方声明]({NOTICE}) · [包内原文]({ARCHIVE}) · [上游查证记录]({UPSTREAM})

## 1　哪些东西会随项目使用

| 核查对象 | 这台 Windows x64 电脑上的结果 | 交付时如何理解 |
| --- | --- | --- |
| Python 虚拟环境 | {count["py"]} 个发行包。{count["locked"]} 个与锁一致，其中直接声明 {count["direct_py"]} 个，间接 {count["indirect_py"]} 个。另有 {count["tools"]} 个环境工具 | 训练、服务、分析与测试共用一套环境。脚本、锁文件和许可记录可单独交付。复制整个 `.venv` 会带上原生库及额外条款 |
| npm | 根锁含 {count["js"]} 个包路径，已安装 {count["local"]} 个，其中直接 {count["direct_js"]} 个，间接 {count["indirect_js"]} 个。其余 {count["optional"]} 个为其他平台可选项 | 按依赖关系及类型声明划分，{count["candidates"]} 个处于客户端依赖链，{count["dev"]} 个用于本地开发、构建或类型支持。最终页面可能嵌入经打包的代码，发布时保留声明 |
| 原文材料 | ZIP 内 {count["files"]} 个许可、版权、作者与 NOTICE 文件，另有 {count["supplements"]} 份上游补件 | 原文按字节存档。只需查某个包时，先在 JSON 找 `files[].archive` 或 `supplement.file`，再打开相应文本 |
| 模型与运行库 | 一份训练基座、三份业务用 GGUF 的来源，另列两个 Windows 发行 ZIP | 本目录只含来源、声明与核查程序。权重、运行库、浏览器、安装包及开发环境均未收入本目录 |

这里的“直接”按项目根声明计算。**requests 和 esbuild 虽由其他包带入，项目脚本也显式导入了它们。** 前者用于准备资源，后者用于离线页面打包。重建环境时保留完整锁文件。即使软件出现在清单中，也不能据此声称它参加过某次训练或进入了某份页面。客户端数字是依赖链分类，没有对最终压缩文件逐模块追踪。

## 2　如何核查

在项目根目录的 PowerShell 运行以下命令。默认模式只用 Python 3.11 或更高版本的标准库，关闭网络也能用。第二条在备齐项目虚拟环境、前端依赖与基座许可原件的电脑上运行。

```powershell
python -B -I -S -X utf8 ".\\09_现场演示与部署\\依赖许可\\audit_licenses.py"
.\\.venv\\Scripts\\python.exe -B -I -S -X utf8 ".\\09_现场演示与部署\\依赖许可\\audit_licenses.py" --live
```

- 默认模式核对本目录清单、报告、上游补件、压缩包各成员与散列表。若上级目录保留了锁和来源文件，也会核对这些文件。缺少外层文件时明确报告跳过项，仍可在单独复制的许可目录中核验存档。
- `--live` 再查本机安装树，核对 Python 的 METADATA 与许可文件是否匹配 RECORD，比较两个 Python 直接清单、环境锁、npm 根锁、安装锁、包元数据及原文。它不导入业务模块、下载软件、启动服务、读密钥或使用 GPU。
- 仅当有意更新依赖时，先保留旧版证据，调整脚本中的用途分类和上游查证记录，再用 `--write` 重建本目录的生成文件。手工核查日期、上游链接与主机工具版本不会自动刷新。校验出错以非零状态退出。
- SHA-256 核对本地一致性。Git blob 使用带对象头的 SHA-1，仅用于比对上游发布文件标识。散列表无法自证签名，离线核验不会重访发布站，也不会复算数 GB 权重或逐个核查本机所有二进制组件。

## 3　训练、评测和服务

可从 [模型引擎](../../01_项目源码/pf6/engine.py)、[训练脚本](../../04_模型训练/scripts/train.py)、[适配器重载检查](../../04_模型训练/scripts/reload_check.py)、[后端服务](../../01_项目源码/backend/app.py)、[启动入口](../../01_项目源码/launch.py)定位库的使用。分析与开发工具按环境用途登记。精确版本见 [requirements.in](../../04_模型训练/configs/requirements.in)、[本机写法](../../04_模型训练/configs/requirements-local.txt)和 [environment.lock](../../04_模型训练/configs/environment.lock)。

{table([r for r in py if r["relationship"] == "直接" or r["name"] == "requests"], True)}

[PyTorch 复用记录](../../04_模型训练/logs/torch_payload_install.json)写明本机复用了已经安装的 `torch 2.5.1+cu124` 文件，并按官方轮子 RECORD 逐文件核对。此处核对记录与 RECORD 的散列、版本以及包元数据和声明文件，未重新下载或重验全部 wheel 负载。其他 Python 项目的链接按发行名与版本定位 PyPI，不能据此还原具体下载镜像。

## 4　工作台与离线页面

[根清单](../../01_项目源码/frontend/package.json)中的 `dependencies` 同时放了运行库和工具。下表按实际用途细分。可检查[组件入口](../../01_项目源码/frontend/main.tsx)、[关系图](../../01_项目源码/frontend/Network.tsx)、[图表](../../01_项目源码/frontend/Plots.tsx)、[构建配置](../../01_项目源码/frontend/vite.config.ts)与[离线打包脚本](../../01_项目源码/frontend/buildViewer.mjs)。每个版本对应的 tarball 和 integrity 来自[根锁](../../01_项目源码/frontend/package-lock.json)，本次未重下所有 tarball。

{table([r for r in js if r["relationship"] == "直接" or r["name"] == "esbuild"], True)}

[原前端声明](../前端依赖许可.txt)的包名和版本与已安装包相符。其中 {names} 有标题但缺正文，现已按下表补存。另有 {len(missed)} 份独立文件没有出现在对应旧段落中，已完整保留在 `LICENSES.zip`。

{attachments}

## 5　需要单独解释的条款

| 缺件或单列组件 | 文件 | 核查依据 |
| --- | --- | --- |
{extras}

`toggle-selection` 的[发行提交](https://github.com/sudodoki/toggle-selection/blob/466460c75ca40630d8de940490718247fce79a3e/package.json)声明 MIT。[提交比较](https://github.com/sudodoki/toggle-selection/compare/466460c75ca40630d8de940490718247fce79a3e...538dc4e9de40b8aee41f1e9066a4c5de3f4adc0a)显示后一个提交只添加了 LICENSE。上游 package.json 署名 sudodoki，并列出贡献者 Aleksej Shvajka，README 致谢 @shvaikalesh。

- `python-dateutil` 的元数据写 BSD-3-Clause，随包 LICENSE 还给出 2017-12-01 后以及重授权贡献的 Apache 条款。查具体文件时结合 AUTHORS.md 阅读。
- `cryptography` 和 `packaging` 保留 OR，`tqdm`、`greenlet`、`regex` 保留 AND。`matplotlib` 保留其本身及字体许可。`torch`、`numpy`、`scipy`、`pillow` 等需查看随附原生组件条款。
- ECharts 的 NOTICE 和 d3.js 许可、Lucide 中源自 Feather 的图标署名均保留在包内原文中。`caniuse-lite` 是构建工具的浏览器兼容性数据，作者字段为 Ben Briggs，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本次收录的是许可文本。
- 再分发前根据实际带出的文件核对 [MIT](https://opensource.org/license/mit)、[Apache-2.0 第 4 节](https://www.apache.org/licenses/LICENSE-2.0)、[MPL-2.0 第 3 节](https://www.mozilla.org/en-US/MPL/2.0/)等原文，保留适用版权、许可、NOTICE、改动说明，检查适用的源码提供条件。这里记录事实和可复核的依据，不作整体授权结论。

## 6　模型、业务服务和主机工具

| 资源及发布文件 | 版本或修订前缀 | 许可依据 | 使用范围 |
| --- | --- | --- | --- |
{models}

[模型与论文来源核查](../../02_文献调研与设计方案/来源与许可核查.md)包含原始模型、量化来源与文献证据。完整修订、预期哈希由 [prepare.py](../prepare.py)、[运行库清单](../runtime-manifest.json)和[基座表](../../04_模型训练/configs/qwen3_files.json)记录。基座的 Apache 许可与 [LFM 许可](../LFM-LICENSE.txt)均保留在本次原文包中。LFM 使用独立的开放许可。

两个归档共含 {len(binaries)} 个二进制文件。项目运行库清单登记的 {used} 项与 ZIP 内对应文件逐项散列一致。另外 {len(binaries) - used} 个是同版命令行工具，部署脚本解压整包时也可能写出。业务入口只启动 `llama-server.exe`，没有据此认定其他工具被执行或所有动态库都会加载。各文件名、散列和分组依据收在 [上游核查.json](上游核查.json) 的 `release.assets` 中。

[业务加载逻辑](../../01_项目源码/models.py)分别优先选择本项目的 `runtime` 和 `models`，缺目录时复用本机既有 PrivFlow5 的同名资源。核查时使用既有的 b13332 两个发布 ZIP，散列与[发布页](https://github.com/ggml-org/llama.cpp/releases/tag/b13332)和部署脚本相符。GGUF 服务的 NVIDIA 库需另看 [CUDA 12.4 系列条款](https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html)，该安装包的主仓库 MIT 不覆盖所有附带组件。LLVM OpenMP 原文来自 Windows ZIP，未将 DLL 的文件版本推断为 LLVM 源码修订。

| 本机工具与核查版本 | 许可链接 | 用途与边界 |
| --- | --- | --- |
{tools}

上表记录核查时可见的主机工具，`--live` 的比对对象是项目安装树。历史脚本、系统软件、驱动、另装浏览器、其他机器以及后续另行打包的文件不在动态核对范围。第三方脚本内部的全部嵌套代码、内嵌版权头和二进制静态链接关系也未逐份逆向检查。公开评测材料另见[数据核查](../../03_数据集与评测/公开集核查/README.md)、[ConfAIde 许可](../../03_数据集与评测/公开集核查/LICENSE)和 [AgentLeak 许可](../../11_复现实验与质量核验/history5/03_数据集与评测/AgentLeak-LICENSE.txt)。本目录的核查程序和说明属于项目自编材料。
"""


def notice(data):
    lines = [
        "PrivFlow6 | THIRD-PARTY NOTICES",
        "",
        "保留原作者的权利与声明。此索引引用的 LICENSES.zip 与“上游许可”目录是本声明的组成部分。",
        "在转交包含第三方代码的前端或软件副本时，请保留相关原文、版权、NOTICE 与适用附加条款。",
        "本目录既登记可能进入页面的组件，也登记仅在开发机使用的工具。具体交付以实际文件为准。",
        "LICENSES.zip 的路径从 python/、npm/、model/ 开始。包级标注不能替代其中原文。",
        "完整来源、依赖关系、原文摘要和本机范围见 依赖清单.json、第三方软件与许可.md。",
        "",
        "I. Published source supplements / 另存的上游声明",
        "",
    ]
    for r in data["source_notes"]["licenses"]:
        lines.extend([f"{r['name']} {r['version']}  |  {r['file']}", r["url"], r["comment"]])
        if r.get("credits"):
            lines.extend([r["credits"], r["compare"]])
        lines.append("")
    for key, header in [
        ("python", "II. Python distributions / 本机虚拟环境"),
        ("npm", "III. npm packages / 本机安装的界面及工具依赖"),
    ]:
        lines.extend([header, ""])
        for r in data[key]:
            if not r.get("installed", True):
                continue
            lines.extend([f"{r['name']} {r['version']}  |  {r['license']}  |  {r['role']}", r["source"]])
            if r.get("notes"):
                lines.append(r["notes"])
            lines.extend(f"  {f['archive']}" for f in r["files"])
            if r.get("supplement"):
                lines.append("  " + r["supplement"]["file"])
            lines.append("")
    lines.extend(
        [
            "IV. Referenced local model / runtime resources",
            "",
            "model/Qwen3-1.7B/LICENSE",
            "model/LFM-LICENSE.txt",
            "CUDA 12.4 参考 https://docs.nvidia.com/cuda/archive/12.4.1/eula/index.html",
            "llama.cpp 及 libomp 原文见第 I 节。模型和运行库未收入本许可目录。",
            "",
        ]
    )
    for r in data["deployment"]:
        lines.extend([f"{r['name']} {r['revision']}  |  {r['license']}", r["source"], r["use"], ""])
    lines.extend(["V. Host tools / 系统工具版本快照", ""])
    for r in data["host_tools"]:
        lines.extend(
            [f"{r['name']} {r['version']}  |  {r['license']}", r["license_source"], r["scope"], ""]
        )
    return "\n".join(lines) + "\n"


def rendered(data):
    return {
        INDEX: json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        REPORT: report(data),
        DETAIL: details(data),
        NOTICE: notice(data),
    }


def members(data):
    return sorted(
        [
            Path(__file__).name,
            UPSTREAM,
            INDEX,
            ARCHIVE,
            REPORT,
            DETAIL,
            NOTICE,
            *(r["file"] for r in data["source_notes"]["licenses"]),
        ]
    )


def write(data, archive):
    for name, text in rendered(data).items():
        under(HERE, name).write_bytes(text.encode("utf-8"))
    with zipfile.ZipFile(under(HERE, ARCHIVE), "w") as out:
        for filename, raw in sorted(archive.items()):
            item = zipfile.ZipInfo(filename, (1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            out.writestr(item, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    sums = "".join(f"{sha(under(HERE, name).read_bytes())}  {name}\n" for name in members(data))
    under(HERE, SUMS).write_bytes(sums.encode("utf-8"))


def check(live=False):
    data = read(HERE / INDEX)
    lines = (HERE / SUMS).read_text(encoding="utf-8-sig").splitlines()
    checks = [line.split("  ", 1) for line in lines]
    require([name for _, name in checks] == members(data), "本目录文件清单不一致")
    for expected, name in checks:
        require(sha(under(HERE, name).read_bytes()) == expected, f"文件 SHA-256 不符 {name}")
    require(load_sources() == data["source_notes"], "上游证据不一致")
    for name, expected in rendered(data).items():
        require((HERE / name).read_bytes() == expected.encode("utf-8"), f"报告内容不符 {name}")
    expected = data["archive_sha256"]
    with zipfile.ZipFile(HERE / ARCHIVE) as z:
        require(sorted(z.namelist()) == sorted(expected), "许可原文路径清单不符")
        for name, digest in expected.items():
            require(sha(z.read(name)) == digest, f"ZIP 成员不符 {name}")
    used = {"model/Qwen3-1.7B/LICENSE", "model/LFM-LICENSE.txt"}
    for key in ("python", "npm"):
        seen = set()
        for row in data[key]:
            name = row["name"]
            require(
                name not in seen and row["source"].startswith("https://") and row["license"],
                f"缺失或重复 {name}",
            )
            seen.add(name)
            if not row.get("installed", True):
                require(row.get("optional") and not row["files"], f"未安装条目不符 {name}")
                continue
            require(row["files"] or row["supplement"], f"无许可正文 {name}")
            if row["supplement"]:
                require(row["supplement"] in data["source_notes"]["licenses"], f"补件不符 {name}")
            for f in row["files"]:
                require(expected.get(f["archive"]) == f["sha256"], f"包与原文对应不符 {name}")
                used.add(f["archive"])
    require(used == set(expected), "存在未关联的原文")
    skipped = []
    for key, digest in data["evidence_sha256"].items():
        file = under(ROOT, key)
        if not file.is_file() and not live:
            skipped.append(key)
            continue
        require(sha(file.read_bytes()) == digest, f"项目来源文件变化 {key}")
    if live:
        current, _ = scan()
        if data != current:
            fields = sorted(k for k in set(data) | set(current) if current.get(k) != data.get(k))
            changed = []
            for area in ("python", "npm"):
                if area in fields:
                    a = {x["name"]: x for x in current[area]}
                    b = {x["name"]: x for x in data[area]}
                    changed += sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))
            raise ValueError(f"本机清单有变化 {fields} {changed}")
    if skipped:
        print(f"SKIP  未提供 {len(skipped)} 个外层来源文件，仅核对现有材料")
        for name in skipped:
            print("  " + name)
    counts = facts(data)
    print(
        f"PASS  许可存档与声明一致。ZIP 原文 {counts['files']}，上游补件 {counts['supplements']}，"
        f"外部来源文件 {len(data['evidence_sha256']) - len(skipped)}/{len(data['evidence_sha256'])}。"
    )
    print(
        f"Python {counts['py']}，其中锁定 {counts['locked']}。npm 安装 {counts['local']}/{counts['js']}。"
    )
    if live:
        print("PASS  本机包元数据、锁、许可原件与存档一致。")
    else:
        print("本次未核对本机安装树。完整环境可运行 --live。")
    print("本程序不评价训练效果、不校验所有二进制文件，也不判断整体再分发权。")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="PrivFlow6 依赖与许可离线核查")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="附加检查本机安装元数据及许可原文")
    modes.add_argument("--write", action="store_true", help="重建本目录的清单、说明、原文 ZIP 和校验表")
    args = parser.parse_args()
    if args.write:
        data, archive = scan()
        write(data, archive)
    check(live=args.live or args.write)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        print(f"FAIL  {error}", file=sys.stderr)
        raise SystemExit(1)

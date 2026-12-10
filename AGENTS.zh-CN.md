# AGENTS.md

> 中文参考译文(文件名 `AGENTS.zh-CN.md`),仅供人工阅读;AI 工具实际加载的仍是 `AGENTS.md` / `CLAUDE.md`。命令、路径与代码标识符保持英文原文。

本文件为 AI 编程智能体(Claude Code 等)在本仓库中处理代码时提供指导。CLAUDE.md 是指向本文件的符号链接。`docs/AGENTS.md` 覆盖文档树;只要改动涉及公开 Python API,就先阅读它,因为文档参考页是根据 docstring 生成的。

Ultralytics(PyPI 上的 `ultralytics`,AGPL-3.0)是 YOLO 系列视觉模型的官方 Python 包——涵盖检测、实例与语义分割、深度估计、分类、姿态估计、旋转框(obb)和跟踪——外加训练、验证、基准测试、导出至 24 种部署格式,以及 `yolo` CLI。支持的版本下限为 Python>=3.8 与 PyTorch>=1.8。版本号位于 `ultralytics/__init__.py`(`__version__`)。

## 核心原则(CRITICAL)

**少即是多。最简单的方案就是最好的方案。** 每次变更的动作优先级:**删除 > 替换 > 新增**。

1. **在属主处解决**:把行为放进拥有或观察它的代码路径里。做修复时,绝不用过期检查、初始化标志、"跳过首次调用"分支,或用 `try/except` 包住坏逻辑来防守症状;应重新安置触发点并删除错误路径。做功能时,扩展现有属主,而不是另造一套并行抽象。
2. **先搜索、先复用**:在创建任何功能、组件、辅助函数、工作流或工具之前,先搜索整个仓库。复用或改造现有实现,把范围内的重复合并进共享属主,并删除重复路径。三行相似代码胜过一个没人调用的辅助函数。绝不添加基础依赖:用标准库或已有依赖,确需新包时在使用处惰性 `check_requirements`。
3. **先删改现有代码,再谈新增**:bugfix 默认应是净减变更,除非删除与重定位被证明不可行。新文件必须首先证明它无法干净地放进某个现有属主。
4. **保持最小范围**:只实现最简单的完整方案。避免不可能状态处理、投机性开关、兼容垫片、策略脚手架和无关清理。测试默认不在范围内——依赖现有覆盖和针对性验证;只有未覆盖的高风险回归路径才值得添加最少的新测试代码。
5. **交付零回归、生产可用的变更**:理解你删除的东西,而不是把坏代码当保险留着。移除未使用的导入、函数、类型、文件和注释;运行相关清理检查;彻底调试并验证被修改的属主。除非 PR 有意移除某些功能并给出证据,否则不要破坏现有功能或工作流。

**评审门槛(review gate):** 对每一处新增,评审者要判断"删除或修改现有代码是否本就能解决该问题"——如果能,即为一票否决的阻塞项。PR 描述缺失或单薄,其本身永远不算一个问题。

绝不 push 到 `main`。绝不 force push。永远在新建的 feature 分支 git worktree 中开始工作(`git fetch origin main && git worktree add <path> -b <branch> origin/main`)并开 PR——绝不直接编辑主检出,那里可能存有进行中的工作。

## PR 评审

- 要求存在可复现的生产 bug 或广泛有用的功能;关闭错误的、小众的、投机的或 AI 生成的臃肿 PR。
- 新增参数、新增依赖、以及净新增非文档代码超过 50 行的 PR(把测试计入,新增与删除相抵)都按高门槛例外对待。PR 作者必须充分说明为什么完整改动无法更小或使用现有属主,并论证它如何避免重复、改善可维护性或可扩展性。
- 删除 mock 测试,包括 monkeypatch 平台或设备状态的做法。优先在真实 CI 目标上验证真实代码路径,只为高风险缺口添加最少的回归覆盖。
- 独立评审完整的实况 diff;approve、评论、描述和绿 CI 只是辅助证据,不是证明。
- 拒绝兼容垫片、重复的辅助函数、死代码、无关清理,以及得不偿失的复杂度。
- 当维护者明确要求某个现有实现保留在属主处但临时禁用、并附有关联的跟踪 issue 时,保留该实现;要求 issue 中写明重新启用所需的证据。
- 要求受属主变更影响的所有受支持任务、平台、版本和集成都达到生产可用水平。
- 提醒未签署 CLA 的贡献者完成 CLA。不要关闭 Ultralytics 组织成员提交的 PR。
- 只有在终检全绿、零未解决评审线程之后,才合并那个经过冷评审的、原封不动的远端当前 head。
- 被接受的贡献在其原 PR 分支上修复;绝不为评审修复另开替代 PR 或后续 PR。

## PR 工作流

打开 PR 之后:

1. 等待 Ultralytics Actions(`format.yml`)的自动 PR 评审与自动格式化提交,然后 pull 并处理全部发现。
2. 在会话中对照核心原则、性能和上述评审门槛自查完整 diff,再把修复合并为一个 commit 推送。每轮 bot 或人工提交之后,pull 并让同一位评审者从 `<last-reviewed-sha>..HEAD` 继续,同时覆盖该 delta 可能影响到的部分。如此重复,直到本地 head 与远端一致。
3. 只在最干净的最终评审后交接或合并:对合并时仍为远端最新的 head,完成一次冷评审(全新完整 diff 评审)且返回 LGTM、无任何发现。
4. 绝不与其他提交对着干:Ultralytics Actions 会推送自动格式化和文件头提交,且多个用户可能在同一个 PR 上工作。push 前先 `git pull --rebase`;绝不 reset 或 revert 不是你写的提交。
5. PR 合并后,删除本地 worktree 和分支。

## 命令

```bash
# 在已激活的虚拟环境中做开发安装(editable);测试还需要 export/solutions extras。
# [dev] 不含 ruff——需单独安装。
uv pip install -e ".[dev,export-base,export-openvino,solutions]" ruff

# 默认(非 slow)测试套件,带基础 export 环境,与 ci.yml 的 Tests 作业一致
# (CI 会恢复 assets tests/cache_test_assets.py 下载的资源,设置 YOLO_AUTOINSTALL=false,
#  并把 macOS 和 ARM 限制在 2 个 worker)
pytest -n auto --dist=loadfile --cov=ultralytics/ --cov-report=xml tests/ --export-env base

# 单文件 / 单测试
pytest tests/test_python.py
pytest tests/test_python.py::test_predict_img -v

# 包含 slow 测试(默认被 tests/conftest.py 排除)
pytest --slow tests/ --export-env base

# 格式化与 lint(事实来源:pyproject.toml 的 [tool.ruff],行宽 120)
ruff format . && ruff check --fix .

# 最快的端到端冒烟测试(自动下载 yolo26n.pt,在 2 张本地资源图片上运行)
yolo predict model=yolo26n.pt
```

- 测试会访问真实网络:权重(如 `yolo26n.pt`)和资源会从 GitHub releases 自动下载进 `WEIGHTS_DIR`,且 `MODEL` 故意放在一个"带空格的路径"目录下。哪怕只跑针对性的 pytest,也会执行会话收尾清理(`tests/conftest.py` 的 `pytest_sessionfinish`):删除 `WEIGHTS_DIR` 下的 `*.onnx`/`*.torchscript` 文件与 `*.mlpackage`/`*_openvino_model` 目录,并无条件删除当前工作目录中的 `bus.jpg`、`yolo26n.onnx`、`yolo26n.torchscript`,所以请在一个临时 cwd 中运行测试,并使用专门的权重目录。导出测试应使用 `isolated_model` fixture(其他权重可用普通辅助函数 `isolated_model_path(tmp_path, model)`)以避免 xdist 文件名竞争。
- `pyproject.toml` 的 pytest `addopts` 含有 `--doctest-modules`,因此把 pytest 指向 `ultralytics/` 会运行 docstring doctests——CI 只跑 `tests/`,所以包内 doctests 在 CI 中并不被执行。
- `tests/test_exports.py` 按 `--export-env` 划分(env id 见 `engine/exporter.py` 的 `EXPORT_ENVS`);省略该标志只是去掉这一过滤——slow、平台与依赖导致的 skip 依然生效,且该标志不会安装任何东西。`.github/scripts/create-export-env.py --list` 列出各个隔离环境,`--env <id>` 会在 `$ULTRALYTICS_ISOLATED_VENVS`(默认 `/opt/venvs`)下构建一个环境并运行其冒烟导出;ci.yml 的 IsolatedExports 矩阵对每个 env 各跑一个并行作业来执行其导出测试。GPU 测试在 `tests/test_cuda.py`,没有 CUDA 就跳过。
- `.github/workflows/` 中的关键工作流:`ci.yml`(`Tests` 作业运行于 ubuntu-latest、macos-latest、windows-latest、ubuntu-26.04-arm 的 Python 3.13,外加一个 Python 3.8 / torch 1.8.0 版本下限条目;IsolatedExports;Benchmarks;GPU)、`format.yml`(Ultralytics Actions:ruff、docstring 格式化、prettier、codespell、license 头、自动 PR 评审——PR 分支上要预期出现 bot 提交)、`docs.yml`(docstring lint 与 "Auto-update Ultralytics Docs Reference" 提交)、`merge-main-into-prs.yml`(手动 dispatch;把 main 合入打开的 PR 分支)、`publish.yml`(发布到 PyPI)。

## 约定

- Ultralytics 自有的 PyPI 包只使用 `MAJOR.MINOR.PATCH` 三段版本;不加后缀。
- 每个 Python 文件都以 `# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license` 开头——该文件头由 Ultralytics Actions 自动添加;不要手动添加或回退它。
- Google 风格 docstring,类型写在括号里(`arg1 (int): ...`);`pyproject.toml` 的 `[tool.ruff.lint]` 保存着 `docs.yml` 强制执行的规则(docstring 用 `convention = "google"`),因此直接 `ruff check` 就与 CI 一致。Ruff 会格式化 docstring 内的代码块;Actions bot 还会运行它自己的 docstring 格式化器、prettier(YAML/JSON/Markdown)和 codespell。Markdown 必须严格按 bot 的方式格式化,绝不要用未固定版本的默认参数:`docs/**/*.md` 用 `npx prettier@3.9.9 --tab-width 4 --print-width 120 --write`(文档方言要求 4 空格的列表续行;prettier 默认 tab 宽度 2 会破坏渲染),`docs/` 之外的 markdown 用不带 `--tab-width` 的同一命令。
- 发布流程:递增 `ultralytics/__init__.py` 里的 `__version__`;push 到 main 后,`publish.yml` 检测到版本递增,随后打 tag、创建 GitHub release 并发布到 PyPI(仅限 ultralytics 仓库与 glenn-jocher)。
- 任务与模式在所有地方都使用同一规范顺序——表格、导航、正文、代码和 Ultralytics Platform:`detect, segment, semantic, depth, classify, pose, obb` 与 `train, val, predict, export, track, benchmark`。`ultralytics/cfg/__init__.py` 中的 `TASKS` 与 `MODES` 就是以有序元组定义该顺序的;绝不引入别的排序。
- 对外的精度参数是单一的 `quantize`(`_handle_deprecation` 把旧参数 `half`/`int8` 映射过去);`nms` 为三态(`None` 外部 NMS、`True` 导出时内嵌 NMS、`False` 在支持的模型上用无 NMS 头;旧的 `end2end` 也映射到这里)。仍使用 `half=`、`int8=` 或 `end2end=` 的旧示例已过时——不要把它们抄进新代码或文档。

## 去哪里找代码

下列包路径相对于 `ultralytics/`;`docs/` 与 `tests/` 路径相对于仓库根。

- 训练循环、AMP、EMA、resume、DDP → `engine/trainer.py`、`utils/torch_utils.py`、`utils/dist.py`;losses → `utils/loss.py`、`utils/tal.py`、`models/utils/loss.py`(RT-DETR)、`nn/tasks.py` 中模型的 `init_criterion()`。
- mAP/指标或 val 输出不对 → `engine/validator.py`、`models/yolo/<task>/val.py`、`utils/metrics.py`。
- 预测结果、绘图、保存 → `engine/predictor.py`、`engine/results.py`、`utils/plotting.py`;输入源路由 → `data/build.py` 的 `check_source`/`load_inference_source`、`data/loaders.py`;NMS/后处理 → `utils/nms.py`。
- 新增或修改参数 → `cfg/default.yaml`、对应的 `CFG_*_KEYS` 类型集合,重命名时走 `_handle_deprecation`,然后更新 `docs/en/usage/cfg.md` 和 `docs/macros/` 中的共享表格(见 `docs/AGENTS.md`)。
- 新层 → `nn/modules/` 下对应模块(`conv.py`、`block.py`、`head.py`、`transformer.py`),从 `nn/modules/__init__.py` 导出,并 import 进 `nn/tasks.py` 让 `parse_model` 能解析;仅当该层需要通道或 repeat 处理时才碰 `base_modules`/`repeat_modules`。
- 新导出格式 → `export_formats()` 加一行、一个 `EXPORT_ENVS` 配方、`export_<fmt>` 方法、`utils/export/` 下的转换代码、`nn/backends/` 中的运行时类(从 `nn/backends/__init__.py` 导出)并注册进 `AutoBackend._BACKEND_MAP`,最后是 `tests/test_exports.py`。
- 新的可训练 YOLO 任务 → `models/yolo/<task>/` 下接入 `task_map` 的 Trainer/Validator/Predictor 三件套、`nn/tasks.py` 中带 `init_criterion` 的模型类、`nn/modules/head.py` 中的头、`cfg/models/` 中的 YAML,以及 `TASKS`、`TASK2DATA`、`TASK2CALIBRATIONDATA`、`TASK2MODEL`、`TASK2METRIC` 的注册;检查 `guess_model_task()`、`build_yolo_dataset()` 和它产出的 `Results` 类型。
- 数据集加载/标签/缓存错误 → `data/utils.py`、`data/base.py`、`data/dataset.py`(删掉过期的 `.cache`);数据增强 → `data/augment.py`、`utils/instance.py`。
- 下载或资源失败 → `utils/downloads.py`、`utils/checks.py` 的 `check_file`。

## 扩展边界

子类化任务无关的引擎并覆写钩子;不要 fork 训练或预测循环。格式特定的导出行为放在 `ultralytics/utils/export/` 中并在导出时绑定;不要往 `nn/modules/head.py` 里加 `self.format` 分支。保持惰性导入,确保 import Ultralytics 不会经由 SAM 提前加载 torchvision。

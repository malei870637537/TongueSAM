# Repository Guidelines（中文）

## 项目结构与模块组织
- 核心脚本：`predict.py`（推理）、`train.py`（训练/评估）、`pre_tongue.py`（数据预处理）。
- 模型与工具：`segment_anything/`（SAM）、`segment/`（YOLOX 提示生成）、`utils/`（数据处理、损失、指标、工具）。
- 数据与资源：`data/`（`data/test_in/` 输入，`data/test_out/` 输出）、`pretrained_model/`（放置 `tonguesam.pth`）。

## 构建、测试与开发命令
- 推理：`python predict.py`
  - 从 `data/test_in/` 读取，输出到 `data/test_out/`。请确保存在 `pretrained_model/tonguesam.pth`，并在脚本中设置合适的 `device`（如 `cuda:0` 或 `cpu`）。
- 预处理：`python pre_tongue.py -i <img_dir> -gt <gt_dir> -o <out_npz_dir>`
  - 生成用于训练的 NPZ（图像嵌入与标签）。
- 训练/评测：`python train.py`
  - 使用 NPZ 数据集，在 `./logs/` 记录结果；根据需要修改脚本顶部路径与 `device`。

## 代码风格与命名规范
- Python 3.8+；遵循 PEP 8，4 空格缩进。
- 命名：文件/函数/变量用 `snake_case`，类用 `PascalCase`。
- 新增参数优先放入 `argparse`；能配置的不硬编码路径。
- 本仓库不强制格式化，推荐本地运行 `black .` 与 `isort .`。

## 测试指南
- 推荐 `pytest`，测试放在 `tests/`，命名为 `test_*.py`。
- 建议添加冒烟测试：小样本预处理与单图推理；对张量形状与路径进行断言。
- 暂无覆盖率硬性要求，关键逻辑需附最小可回归用例。

## 提交与合并请求
- 提交信息使用祈使句，鼓励 Conventional Commits（如 `feat:`, `fix:`, `docs:`）。
- PR 需包含：变更摘要、运行步骤（命令）、示例输出（如 `data/test_out/` PNG）、相关 Issue 链接。
- 请勿提交数据集或大型权重；将权重放入 `pretrained_model/` 并通过链接或说明提供获取方式。

## 安全与配置提示
- 遵守数据集许可与隐私要求；勿上传敏感数据。
- 大文件使用 Git LFS 或加入 `.gitignore` 排除。
- 保持 `device` 与随机种子一致，便于复现实验结果。

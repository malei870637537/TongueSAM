# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
segment_anything 包的便捷导出接口：
- 暴露了构建不同规模 SAM 的工厂函数（build_sam_*）及注册表（sam_model_registry）。
- 提供 SamPredictor 与自动掩膜生成器。

在本项目中：predict.py / pre_tongue.py / train.py
均通过 `from segment_anything import sam_model_registry` 获取构建函数，并使用
`sam_model_registry[model_type](checkpoint=...)` 来实例化指定主干规模的 SAM 模型。
"""

from .build_sam import (
    build_sam,
    build_sam_vit_h,
    build_sam_vit_l,
    build_sam_vit_b,
    sam_model_registry,
)
from .predictor import SamPredictor
from .automatic_mask_generator import SamAutomaticMaskGenerator

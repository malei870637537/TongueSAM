"""
Export ONNX models for mobile/inference:

- YOLOX prompt generator (detector)
- SAM image encoder
- SAM decoder with box prompts (wrapper)

Usage examples:
  - Export YOLOX raw:        python export_onnx.py --yolox out/yolox.onnx --simplify
  - Export YOLOX decoded:    python export_onnx.py --yolox-decoded out/yolox_decoded.onnx
  - Export YOLOX with NMS:   python export_onnx.py --yolox-full out/yolox_full.onnx
  - Export SAM encoder:      python export_onnx.py --sam-encoder out/sam_encoder.onnx --model-type vit_b --ckpt pretrained_model/tonguesam.pth
  - Export SAM decoder:      python export_onnx.py --sam-decoder out/sam_decoder_box.onnx --model-type vit_b --ckpt pretrained_model/tonguesam.pth

Notes:
- Keep input preprocessing the same as predict.py: use ResizeLongestSide + model.preprocess.
- Boxes for the decoder ONNX are in encoder input coordinates (e.g., 1024x1024 for ViT-B).
"""

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import torch

from segment.yolox import YOLOX
from segment.yolox_nets.yolo import YoloBody
from segment.utils_yolox.utils_bbox import decode_outputs as yolox_decode
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


def export_yolox(model_path: str, simplify: bool = False) -> None:
    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    det = YOLOX(cuda=False)
    det.convert_to_onnx(simplify=simplify, model_path=model_path)


class YoloXDecodedModule(torch.nn.Module):
    """YOLOX with decode (no NMS) for ONNX export.

    Forward input: images float32 [1,3,H,W]
    Outputs:
      - boxes:  float32 [1, N, 4] in xyxy normalized to [0,1]
      - scores: float32 [1, C, N] per-class score = obj_conf * cls_conf
    """

    def __init__(self, weights_path: str, num_classes: int, phi: str = 's', input_shape: Tuple[int, int] = (448, 448)):
        super().__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.net = YoloBody(num_classes, phi)
        state = torch.load(weights_path, map_location='cpu')
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        outs = self.net(images)
        decoded = yolox_decode(outs, self.input_shape)  # [B, N, 5+C] (cx,cy,w,h,obj,cls...)
        cxcy = decoded[..., 0:2]
        wh = decoded[..., 2:4]
        xy1 = cxcy - wh / 2.0
        xy2 = cxcy + wh / 2.0
        boxes = torch.cat([xy1, xy2], dim=-1)  # [B,N,4] normalized
        obj = decoded[..., 4:5]
        cls = decoded[..., 5:]
        scores = (obj * cls).permute(0, 2, 1)  # [B,C,N]
        return boxes, scores


class YoloXDecodedNoMeshgrid(YoloXDecodedModule):
    """解码逻辑改写为固定常量网格/步长，避免导出 MeshGrid/高级索引。

    这样 ONNX 图里只有基础算子（Add/Exp/Mul/Concat/Sigmoid/Permute），
    对 onnxruntime-web 更友好，同时规避部分 checker 报错。
    """

    def __init__(self, weights_path: str, num_classes: int, phi: str = 's', input_shape: Tuple[int, int] = (448, 448)):
        super().__init__(weights_path, num_classes=num_classes, phi=phi, input_shape=input_shape)
        # 预先跑一次前向，拿到特征图尺寸，构造常量网格与步长并注册为 buffer
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_shape[0], input_shape[1], dtype=torch.float32)
            outs = self.net(dummy)
            hw = [x.shape[-2:] for x in outs]
            grids = []
            strides = []
            for h, w in hw:
                gx = torch.arange(w, dtype=torch.float32).view(1, 1, w).expand(1, h, w)
                gy = torch.arange(h, dtype=torch.float32).view(1, h, 1).expand(1, h, w)
                grid = torch.stack((gx, gy), dim=3).view(1, -1, 2)  # [1, h*w, 2]
                stride_val = float(self.input_shape[0]) / float(h)
                stride = torch.full((1, h * w, 1), stride_val, dtype=torch.float32)
                grids.append(grid)
                strides.append(stride)
            grid_const = torch.cat(grids, dim=1).contiguous()   # [1,N,2]
            stride_const = torch.cat(strides, dim=1).contiguous()  # [1,N,1]
            self.register_buffer('grid_const', grid_const)
            self.register_buffer('stride_const', stride_const)

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        # Backbone forward
        outs = self.net(images)
        # Flatten and concatenate predictions to [B, N, 5+C]
        decoded_raw = torch.cat([x.flatten(start_dim=2) for x in outs], dim=2).permute(0, 2, 1)

        # Probabilities for objectness and classes (no in-place ops)
        prob = torch.sigmoid(decoded_raw[..., 4:])  # [B, N, 1+C]
        obj = prob[..., :1]
        cls = prob[..., 1:]

        # 常量网格与步长进行解码
        grids = self.grid_const  # [1,N,2]
        strides = self.stride_const  # [1,N,1]

        # Center and size in pixels
        cxcy = (decoded_raw[..., 0:2] + grids) * strides  # [B,N,2]
        wh = torch.exp(decoded_raw[..., 2:4]) * strides    # [B,N,2]

        # Normalize to [0,1]
        inv_w = 1.0 / float(self.input_shape[1])
        inv_h = 1.0 / float(self.input_shape[0])
        x = cxcy[..., 0:1] * inv_w
        y = cxcy[..., 1:2] * inv_h
        w = wh[..., 0:1] * inv_w
        h = wh[..., 1:2] * inv_h

        # Convert to xyxy
        x1 = x - 0.5 * w
        y1 = y - 0.5 * h
        x2 = x + 0.5 * w
        y2 = y + 0.5 * h
        boxes = torch.cat([x1, y1, x2, y2], dim=-1)  # [B,N,4]

        # Scores: [B,C,N]
        scores = (obj * cls).permute(0, 2, 1)
        return boxes, scores


def export_yolox_decoded(weights_path: str, classes_path: str, out_path: str,
                         input_shape: Tuple[int, int] = (448, 448),
                         opset: int = 12) -> None:
    """Export YOLOX with decode (no NMS): outputs boxes and scores.

    boxes:  float32 [1, N, 4] in xyxy normalized [0,1]
    scores: float32 [1, C, N] = obj_conf * cls_conf
    """
    # derive num_classes from file to build network correctly
    with open(classes_path, encoding='utf-8') as f:
        num_classes = len([x.strip() for x in f.readlines() if x.strip()])

    module = YoloXDecodedNoMeshgrid(weights_path, num_classes=num_classes, input_shape=input_shape)
    module.eval()

    module = YoloXDecodedNoMeshgrid(weights_path, num_classes=num_classes, input_shape=input_shape)
    module.eval()

    dummy = torch.zeros(1, 3, input_shape[0], input_shape[1], dtype=torch.float32)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    # 为最大兼容性，默认 opset 12，去掉 keep_initializers_as_inputs，开启常量折叠。
    exp_opset = min(int(opset), 12)
    torch.onnx.export(
        module,
        dummy,
        out_path,
        input_names=["images"],
        output_names=["boxes", "scores"],
        opset_version=exp_opset,
        do_constant_folding=True,
        dynamic_axes=None,
        training=torch.onnx.TrainingMode.EVAL,
    )


def export_yolox_with_nms(weights_path: str, classes_path: str, out_path: str,
                          input_shape: Tuple[int, int] = (448, 448),
                          opset: int = 17,
                          max_out_per_class: int = 100,
                          iou_thresh: float = 0.3,
                          score_thresh: float = 0.7) -> None:
    """Export YOLOX with decode and NonMaxSuppression inside ONNX.

    Outputs three tensors to keep it simple on the client:
      - boxes: float32 [1,N,4]
      - scores: float32 [1,C,N]
      - nms_indices: int64 [K,3] (batch_idx, class_idx, box_idx)
    """
    # Derive num_classes from classes file
    with open(classes_path, encoding='utf-8') as f:
        num_classes = len([x.strip() for x in f.readlines() if x.strip()])

    # 使用无 meshgrid 的解码实现，提升导出与 checker/ORT 的稳定性
    module = YoloXDecodedNoMeshgrid(weights_path, num_classes=num_classes, input_shape=input_shape)
    dummy = torch.zeros(1, 3, input_shape[0], input_shape[1], dtype=torch.float32)

    # First export decoded model
    base_path = out_path
    os.makedirs(os.path.dirname(base_path) or '.', exist_ok=True)
    torch.onnx.export(
        module,
        dummy,
        base_path,
        input_names=["images"],
        output_names=["boxes", "scores"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )

    # Now load ONNX and append NonMaxSuppression node and expose indices
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    model = onnx.load(base_path)
    graph = model.graph

    # Create constants for NMS parameters
    consts = []

    def add_const(name, np_val, proto_type):
        init = numpy_helper.from_array(np_val, name=name)
        graph.initializer.append(init)
        consts.append(name)
        return name

    max_output = np.array([max_out_per_class], dtype=np.int64)
    iou = np.array([iou_thresh], dtype=np.float32)
    score = np.array([score_thresh], dtype=np.float32)

    max_output_name = add_const("max_output_per_class", max_output, TensorProto.INT64)
    iou_name = add_const("iou_threshold", iou, TensorProto.FLOAT)
    score_name = add_const("score_threshold", score, TensorProto.FLOAT)

    # 为避免“将图输出再次作为节点输入”导致的 checker 报错，
    # 我们先把生产 boxes/scores 的张量重命名为 boxes_raw/scores_raw，
    # 然后用 Identity 恢复原有输出名，NMS 从 raw 张量读取。

    def replace_tensor_name(old: str, new: str):
        for node in graph.node:
            for i, name in enumerate(node.output):
                if name == old:
                    node.output[i] = new
            for i, name in enumerate(node.input):
                if name == old:
                    node.input[i] = new

    # 全局替换（通常只有作为输出名存在）
    replace_tensor_name("boxes", "boxes_raw")
    replace_tensor_name("scores", "scores_raw")

    # 通过 Identity 生成原有公开输出名
    id_boxes = helper.make_node("Identity", inputs=["boxes_raw"], outputs=["boxes"], name="Identity_boxes")
    id_scores = helper.make_node("Identity", inputs=["scores_raw"], outputs=["scores"], name="Identity_scores")
    graph.node.extend([id_boxes, id_scores])

    # NonMaxSuppression expects boxes [B,N,4], scores [B,C,N]
    nms_node = helper.make_node(
        "NonMaxSuppression",
        inputs=["boxes_raw", "scores_raw", max_output_name, iou_name, score_name],
        outputs=["nms_indices"],
        name="NMS",
    )
    graph.node.append(nms_node)

    # Expose nms_indices as a model output in addition to prior outputs
    # Provide an explicit (partially dynamic) shape so onnx.checker is satisfied.
    # Shape is [num_selected, 3] where each row is [batch_idx, class_idx, box_idx].
    graph.output.extend([
        helper.make_tensor_value_info("nms_indices", TensorProto.INT64, [None, 3])
    ])

    # Also add fully gathered outputs so前端无需处理索引：
    # selected_boxes [K,4], selected_scores [K], selected_classes [K]
    #
    # 1) 取 nms_indices 的第 1/2 列（class_idx 与 box_idx）
    const_one = numpy_helper.from_array(np.array(1, dtype=np.int64), name="const_one")
    const_two = numpy_helper.from_array(np.array(2, dtype=np.int64), name="const_two")
    graph.initializer.extend([const_one, const_two])

    gather_class = helper.make_node(
        "Gather", inputs=["nms_indices", "const_one"], outputs=["class_idx_1d"], name="Gather_class", axis=1
    )
    gather_box = helper.make_node(
        "Gather", inputs=["nms_indices", "const_two"], outputs=["box_idx_1d"], name="Gather_box", axis=1
    )
    graph.node.extend([gather_class, gather_box])

    # 2) 选取 boxes：Gather(boxes_raw, box_idx, axis=1) -> [1,K,4]，再 Squeeze 轴 0
    gather_boxes = helper.make_node(
        "Gather", inputs=["boxes_raw", "box_idx_1d"], outputs=["selected_boxes_3d"], name="Gather_boxes", axis=1
    )
    # opset >= 13: Squeeze 的 axes 通过第二个输入提供
    squeeze_axes0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="squeeze_axes0")
    graph.initializer.append(squeeze_axes0)
    squeeze_boxes = helper.make_node(
        "Squeeze", inputs=["selected_boxes_3d", "squeeze_axes0"], outputs=["selected_boxes"], name="Squeeze_boxes"
    )
    graph.node.extend([gather_boxes, squeeze_boxes])

    # 3) 选取 scores：先把 [1,C,N] squeeze 成 [C,N]，再用 GatherND 按 [class_idx, box_idx] 取元素
    # opset >= 13: Squeeze 的 axes 通过第二个输入提供
    squeeze_scores = helper.make_node(
        "Squeeze", inputs=["scores_raw", "squeeze_axes0"], outputs=["scores_2d"], name="Squeeze_scores"
    )
    graph.node.append(squeeze_scores)

    # 组装 [K,2] 的二维索引：concat(class_idx, box_idx) 在 axis=1
    # opset >= 13: Unsqueeze 的 axes 通过第二个输入提供
    unsqueeze_axes1 = numpy_helper.from_array(np.array([1], dtype=np.int64), name="unsqueeze_axes1")
    graph.initializer.append(unsqueeze_axes1)
    unsq_class = helper.make_node(
        "Unsqueeze", inputs=["class_idx_1d", "unsqueeze_axes1"], outputs=["class_idx_2d"], name="Unsqueeze_class"
    )
    unsq_box = helper.make_node(
        "Unsqueeze", inputs=["box_idx_1d", "unsqueeze_axes1"], outputs=["box_idx_2d"], name="Unsqueeze_box"
    )
    concat_idx = helper.make_node(
        "Concat", inputs=["class_idx_2d", "box_idx_2d"], outputs=["gather_idx_2d"], name="Concat_indices", axis=1
    )
    graph.node.extend([unsq_class, unsq_box, concat_idx])

    gather_nd_scores = helper.make_node(
        "GatherND", inputs=["scores_2d", "gather_idx_2d"], outputs=["selected_scores"], name="GatherND_scores"
    )
    graph.node.append(gather_nd_scores)

    # 4) 公开最终输出（并保留原有 outputs 以兼容）
    graph.output.extend([
        helper.make_tensor_value_info("selected_boxes", TensorProto.FLOAT, [None, 4]),
        helper.make_tensor_value_info("selected_scores", TensorProto.FLOAT, [None]),
        helper.make_tensor_value_info("selected_classes", TensorProto.INT64, [None]),
    ])

    # 直接将 class_idx_1d 作为 selected_classes
    id_sel_cls = helper.make_node(
        "Identity", inputs=["class_idx_1d"], outputs=["selected_classes"], name="Identity_selected_classes"
    )
    graph.node.append(id_sel_cls)

    onnx.save(model, base_path)


class SamDecoderBoxOnnx(torch.nn.Module):
    """ONNX wrapper: SAM prompt encoder (boxes) + mask decoder + upsampling.

    Inputs:
      - image_embeddings: float32 [1, C=256, H=64, W=64]
      - boxes: float32 [1, 2, 2] in encoder input scale (e.g., 1024x1024)
               [[x0, y0], [x1, y1]] with x0<=x1, y0<=y1
      - mask_input: float32 [1, 1, 256, 256] (use zeros if no prior)
      - orig_im_size: int64 [2] (H, W) of the original image for final upsample

    Outputs:
      - upscaled_masks: float32 [1, 1, H, W] (sigmoid probs)
      - iou_scores: float32 [1, 1]
    """

    def __init__(self, sam_model):
        super().__init__()
        self.sam = sam_model
        self.img_size = sam_model.image_encoder.img_size

    @torch.no_grad()
    def forward(
        self,
        image_embeddings: torch.Tensor,
        boxes: torch.Tensor,
        mask_input: torch.Tensor,
        orig_im_size: torch.Tensor,
    ):
        # Embed box prompts (no points). mask_input is already shape [1,1,256,256].
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None, boxes=boxes, masks=mask_input
        )
        masks, iou_scores = self.sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        # masks is [1,1,256,256] after decoder forward; upsample to orig size.
        upscaled = torch.nn.functional.interpolate(
            masks, size=(orig_im_size[0].item(), orig_im_size[1].item()), mode="bilinear", align_corners=False
        )
        return upscaled, iou_scores


def export_sam_encoder(model_type: str, ckpt: str, model_path: str, opset: int = 17) -> None:
    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    device = 'cpu'
    sam = sam_model_registry[model_type](checkpoint=ckpt).to(device)
    sam.eval()
    dummy = torch.randn(1, 3, sam.image_encoder.img_size, sam.image_encoder.img_size, dtype=torch.float32)
    # The encoder expects preprocessed input (mean/std & pad/resize) outside the graph.
    enc = sam.image_encoder
    torch.onnx.export(
        enc,
        dummy,
        model_path,
        input_names=["images"],
        output_names=["image_embeddings"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )


def export_sam_decoder_box(model_type: str, ckpt: str, model_path: str, opset: int = 17) -> None:
    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)
    device = 'cpu'
    sam = sam_model_registry[model_type](checkpoint=ckpt).to(device)
    sam.eval()
    wrapper = SamDecoderBoxOnnx(sam)

    C, H, W = 256, 64, 64
    img_side = sam.image_encoder.img_size  # e.g., 1024 for ViT-B
    # Dummy inputs with correct shapes/dtypes
    image_embeddings = torch.randn(1, C, H, W, dtype=torch.float32)
    # Box in encoder input scale: [[x0,y0],[x1,y1]]
    boxes = torch.tensor([[[64.0, 64.0], [512.0, 512.0]]], dtype=torch.float32)
    mask_input = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    orig_im_size = torch.tensor([400, 400], dtype=torch.int64)

    torch.onnx.export(
        wrapper,
        (image_embeddings, boxes, mask_input, orig_im_size),
        model_path,
        input_names=["image_embeddings", "boxes", "mask_input", "orig_im_size"],
        output_names=["masks", "iou_scores"],
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,  # fixed shapes for mobile-friendly simplicity
    )


def main():
    parser = argparse.ArgumentParser(description="Export ONNX for YOLOX and SAM components")
    parser.add_argument("--yolox", type=str, default=None, help="Path to save YOLOX ONNX model")
    parser.add_argument("--yolox-decoded", type=str, default=None, help="Path to save YOLOX ONNX (decoded no NMS)")
    parser.add_argument("--yolox-full", type=str, default=None, help="Path to save YOLOX ONNX with decode+NMS")
    parser.add_argument("--yolox-classes", type=str, default="segment/tongue_classes.txt", help="Classes txt for YOLOX")
    parser.add_argument("--simplify", action="store_true", help="Simplify YOLOX ONNX with onnx-simplifier")
    parser.add_argument("--sam-encoder", type=str, default=None, help="Path to save SAM image encoder ONNX")
    parser.add_argument("--sam-decoder", type=str, default=None, help="Path to save SAM decoder (box prompt) ONNX")
    parser.add_argument("--model-type", type=str, default="vit_b", help="SAM model type, e.g., vit_b")
    parser.add_argument("--ckpt", type=str, default="pretrained_model/tonguesam.pth", help="Path to SAM checkpoint")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version for SAM export")
    args = parser.parse_args()

    if not any([args.yolox, args.yolox_decoded, args.yolox_full, args.sam_encoder, args.sam_decoder]):
        parser.error("No export target specified. Use --yolox / --yolox-decoded / --yolox-full / --sam-encoder / --sam-decoder")

    if args.yolox:
        export_yolox(args.yolox, simplify=args.simplify)

    if args.yolox_decoded:
        export_yolox_decoded(
            weights_path='segment/yolox.pth',
            classes_path=args.yolox_classes,
            out_path=args.yolox_decoded,
            input_shape=(448, 448),
            opset=args.opset,
        )

    if args.yolox_full:
        export_yolox_with_nms(
            weights_path='segment/yolox.pth',
            classes_path=args.yolox_classes,
            out_path=args.yolox_full,
            input_shape=(448, 448),
            opset=args.opset,
            max_out_per_class=100,
            iou_thresh=0.3,
            score_thresh=0.7,
        )

    if args.sam_encoder:
        export_sam_encoder(args.model_type, args.ckpt, args.sam_encoder, opset=args.opset)

    if args.sam_decoder:
        export_sam_decoder_box(args.model_type, args.ckpt, args.sam_decoder, opset=args.opset)


if __name__ == "__main__":
    main()

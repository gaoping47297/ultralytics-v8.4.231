#!/usr/bin/env python3
"""按目标尺寸分层统计 AP 的离线验证脚本（不修改 Ultralytics 源码）。

在标准 ``YOLO.val`` 流程上注入自定义 ``DetectionValidator``，按 GT 框在
**模型输入分辨率（letterbox / ``imgsz``）**下的尺寸分档，并以 Ultralytics val
风格输出 Class / Images / Instances / Box(P) / R / mAP50 / mAP50-95。

支持的分档量（``--size-metric``，可逗号多选，一次前向同时统计）:
    - ``sqrt_wh``: ``sqrt(w * h)``，等效边长（默认之一）
    - ``short_side``: ``min(w, h)``，短边
    - ``long_side``: ``max(w, h)``，长边

协议:
    - IoU 匹配：与官方 ``DetectionValidator`` 相同，在 letterbox 空间进行。
    - 尺寸分档：在 letterbox / ``imgsz`` 下由框的 w、h 导出上述标量再分档。
    - 某一档 AP：仅该档内 GT 为正样本；预测全部保留（接近 COCO 尺寸子集评 AP）。
    - 额外输出 ``all`` 档，应与官方 ``box.mAP`` 接近，用于自检。

保存位置:
    结果写在 ``runs/val_size_ap/<name>/``，与 ``runs/detect``、``runs/val``、
    ``runs/predict`` 同级；每种 size-metric 各写一份
    ``size_ap_results_<metric>.txt``。

示例:
    python GP_val_size_ap.py \\
        --weights runs/detect/xxx/weights/best.pt \\
        --data ultralytics/cfg/datasets/data_balloon_smallTargetV3.yaml \\
        --imgsz 960 --bins 16,32 --size-metric sqrt_wh,short_side,long_side --name my_run
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, SETTINGS
from ultralytics.utils.metrics import ap_per_class, box_iou

# 默认分界；末尾由 parse_bins 追加 all
_DEFAULT_BINS = "8,12,20,32"

# 与 detect / val / predict 同级的 runs 子目录名
_DEFAULT_PROJECT_NAME = "val_size_ap"

# 合法的分档量名称及其中文说明
_SIZE_METRIC_HELP = {
    "sqrt_wh": "sqrt(w*h) 等效边长",
    "short_side": "min(w,h) 短边",
    "long_side": "max(w,h) 长边",
}
_DEFAULT_SIZE_METRICS = "sqrt_wh,short_side,long_side"


def parse_bins(bin_spec: str) -> list[tuple[str, float, float]]:
    """将逗号分隔的尺寸分界解析为命名的左闭右开区间。

    Args:
        bin_spec (str): 尺寸分界，如 ``"16,32"``（单位与所选 size-metric 一致）。

    Returns:
        (list[tuple[str, float, float]]): 每项为
        ``(档名, 下界含, 上界不含)``；末尾始终追加覆盖 ``[0, inf)`` 的 ``all``。

    Raises:
        ValueError: ``bin_spec`` 无法解析出有效分界时抛出。
    """
    edges = sorted(float(x) for x in bin_spec.split(",") if x.strip())
    if not edges:
        raise ValueError(f"无效的 --bins 参数: {bin_spec!r}")

    bins: list[tuple[str, float, float]] = []
    lower = 0.0
    for edge in edges:
        name = f"lt{edge:g}" if lower == 0.0 else f"{lower:g}_{edge:g}"
        bins.append((name, lower, edge))
        lower = edge
    bins.append((f"ge{lower:g}", lower, float("inf")))
    bins.append(("all", 0.0, float("inf")))
    return bins


def parse_size_metrics(metric_spec: str) -> list[str]:
    """解析 ``--size-metric``，去重并保持用户给定顺序。

    Args:
        metric_spec (str): 逗号分隔的分档量，如 ``"sqrt_wh,short_side,long_side"``。

    Returns:
        (list[str]): 合法的分档量名称列表。

    Raises:
        ValueError: 为空或包含未知名称时抛出。
    """
    names: list[str] = []
    for raw in metric_spec.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in _SIZE_METRIC_HELP:
            allowed = ", ".join(_SIZE_METRIC_HELP)
            raise ValueError(f"未知 --size-metric {raw!r}，可选: {allowed}")
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError(f"无效的 --size-metric 参数: {metric_spec!r}")
    return names


def resolve_project_dir(project: str) -> Path:
    """解析保存根目录为绝对路径，使其落在 runs/ 下并与 detect 等同级。

    Ultralytics 对相对 ``project`` 会拼成 ``runs/<task>/<project>``；本脚本需要
    ``runs/val_size_ap/`` 这种与 ``detect``、``val``、``predict`` 平级的目录，
    因此相对名一律解析为 ``{runs_dir}/{project}`` 的绝对路径。

    Args:
        project (str): 用户传入的 project；可为相对名或绝对路径。

    Returns:
        (Path): 绝对目录路径。
    """
    project_path = Path(project).expanduser()
    if project_path.is_absolute():
        return project_path
    runs_dir = Path(SETTINGS["runs_dir"]).expanduser().resolve()
    return (runs_dir / project_path).resolve()


def _empty_bin_stats() -> dict[str, Any]:
    """构造单个尺寸档的累积缓冲。

    Returns:
        (dict[str, Any]): 含 tp/conf/pred_cls/target_cls/nt/ni 的空缓冲。
    """
    return {
        "tp": [],
        "conf": [],
        "pred_cls": [],
        "target_cls": [],
        "nt": 0,  # Instances：该档 GT 框数
        "ni": 0,  # Images：含该档 GT 的图像数
    }


class SizeStratifiedValidator(DetectionValidator):
    """在官方 DetectionValidator 上增加按 GT 输入分辨率尺寸分层的 AP。

    类属性 ``size_bins`` / ``size_metrics`` 在 ``main()`` 中于 ``model.val()``
    实例化之前赋值。分档标量在 letterbox / ``imgsz`` 空间由框 w、h 导出。

    Attributes:
        size_bins (list[tuple[str, float, float]]): 待评估的尺寸区间列表。
        size_metrics (list[str]): 分档量名称，如 ``sqrt_wh`` / ``short_side`` / ``long_side``。
        size_stats (dict[str, dict[str, dict[str, Any]]]):
            ``size_stats[metric][bin_name]`` 供 ``ap_per_class`` 使用的累积量。
    """

    size_bins: list[tuple[str, float, float]] = []
    size_metrics: list[str] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """初始化验证器及「分档量 × 尺寸档」的统计缓冲。"""
        super().__init__(*args, **kwargs)
        bins = list(self.size_bins) if self.size_bins else parse_bins(_DEFAULT_BINS)
        metrics = (
            list(self.size_metrics)
            if self.size_metrics
            else parse_size_metrics(_DEFAULT_SIZE_METRICS)
        )
        self.size_bins = bins
        self.size_metrics = metrics
        # 两层结构：先按分档量，再按尺寸档
        self.size_stats: dict[str, dict[str, dict[str, Any]]] = {
            metric: {name: _empty_bin_stats() for name, _, _ in bins} for metric in metrics
        }

    def update_metrics(
        self,
        preds: list[dict[str, torch.Tensor]],
        batch: dict[str, Any],
    ) -> None:
        """更新官方 DetMetrics，并按各分档量累积尺寸档匹配统计。

        Args:
            preds (list[dict[str, torch.Tensor]]): 每张图的预测结果。
            batch (dict[str, Any]): 验证 DataLoader 的一个 batch。
        """
        for sample_idx, pred in enumerate(preds):
            self.seen += 1
            prepared = self._prepare_batch(sample_idx, batch)
            predn = self._prepare_pred(pred)

            gt_letterbox = prepared["bboxes"]
            gt_cls = prepared["cls"]
            num_gt = int(gt_cls.shape[0])
            num_pred = int(predn["cls"].shape[0])

            # 在 letterbox / imgsz 下由 w、h 导出各分档量
            size_by_metric = self._compute_size_by_metric(gt_letterbox, num_gt)

            # 官方整体指标（与 YOLO.val 一致；每种 metric 共用同一次前向）
            stats = {
                **self._process_batch(predn, prepared),
                "target_cls": gt_cls.cpu().numpy(),
                "conf": predn["conf"].cpu().numpy(),
                "pred_cls": predn["cls"].cpu().numpy(),
            }
            self.metrics.update_stats(
                {
                    **stats,
                    "target_img": np.unique(stats["target_cls"]),
                    "im_name": (
                        Path(prepared["im_file"])
                        .absolute()
                        .relative_to(self.label_root)
                        .as_posix()
                    ),
                }
            )

            # 对各分档量分别按尺寸档累积；IoU 匹配仍在 letterbox 空间
            for metric in self.size_metrics:
                sizes = size_by_metric[metric]
                for name, lower, upper in self.size_bins:
                    self._accumulate_bin(
                        metric=metric,
                        bin_name=name,
                        lower=lower,
                        upper=upper,
                        sizes=sizes,
                        gt_letterbox=gt_letterbox,
                        gt_cls=gt_cls,
                        predn=predn,
                        num_gt=num_gt,
                        num_pred=num_pred,
                    )

    def _compute_size_by_metric(
        self,
        gt_letterbox: torch.Tensor,
        num_gt: int,
    ) -> dict[str, torch.Tensor]:
        """由 letterbox 框计算当前启用的各分档量。

        Args:
            gt_letterbox (torch.Tensor): GT 框，xyxy，letterbox / imgsz 坐标。
            num_gt (int): GT 数量。

        Returns:
            (dict[str, torch.Tensor]): ``metric -> (N,)`` 尺寸标量。
        """
        if num_gt == 0:
            empty = gt_letterbox.new_zeros((0,))
            return {metric: empty for metric in self.size_metrics}

        widths = (gt_letterbox[:, 2] - gt_letterbox[:, 0]).clamp_min(0)
        heights = (gt_letterbox[:, 3] - gt_letterbox[:, 1]).clamp_min(0)
        catalog = {
            "sqrt_wh": torch.sqrt(widths * heights),
            "short_side": torch.minimum(widths, heights),
            "long_side": torch.maximum(widths, heights),
        }
        return {metric: catalog[metric] for metric in self.size_metrics}

    def _accumulate_bin(
        self,
        metric: str,
        bin_name: str,
        lower: float,
        upper: float,
        sizes: torch.Tensor,
        gt_letterbox: torch.Tensor,
        gt_cls: torch.Tensor,
        predn: dict[str, torch.Tensor],
        num_gt: int,
        num_pred: int,
    ) -> None:
        """将一张图上的匹配结果累积到指定分档量的某一尺寸档。

        Args:
            metric (str): 分档量名称。
            bin_name (str): 尺寸档名。
            lower (float): 档下界（含）。
            upper (float): 档上界（不含）；``all`` 档忽略上下界。
            sizes (torch.Tensor): 本图各 GT 的分档标量。
            gt_letterbox (torch.Tensor): GT xyxy（letterbox）。
            gt_cls (torch.Tensor): GT 类别。
            predn (dict[str, torch.Tensor]): 本图预测。
            num_gt (int): GT 数。
            num_pred (int): 预测数。
        """
        if bin_name == "all":
            keep = (
                torch.ones(num_gt, dtype=torch.bool, device=gt_cls.device)
                if num_gt
                else gt_cls.new_zeros((0,), dtype=torch.bool)
            )
        elif num_gt:
            keep = (sizes >= lower) & (sizes < upper)
        else:
            keep = gt_cls.new_zeros((0,), dtype=torch.bool)

        target_cls_bin = gt_cls[keep]
        num_targets = int(target_cls_bin.shape[0])
        bin_stats = self.size_stats[metric][bin_name]
        bin_stats["nt"] += num_targets
        if num_targets:
            bin_stats["ni"] += 1

        if num_pred:
            if num_targets:
                iou = box_iou(gt_letterbox[keep], predn["bboxes"])
                true_positive = (
                    self.match_predictions(predn["cls"], target_cls_bin, iou).cpu().numpy()
                )
            else:
                # 本档无 GT：全部预测记为本档 FP
                true_positive = np.zeros((num_pred, self.niou), dtype=bool)
            bin_stats["tp"].append(true_positive)
            bin_stats["conf"].append(predn["conf"].detach().cpu().numpy())
            bin_stats["pred_cls"].append(predn["cls"].detach().cpu().numpy())
        if num_targets:
            bin_stats["target_cls"].append(target_cls_bin.detach().cpu().numpy())

    def finalize_metrics(self) -> None:
        """完成官方指标收尾，并按每种分档量打印/保存尺寸分层结果。"""
        super().finalize_metrics()
        save_dir = Path(self.save_dir)
        for metric in self.size_metrics:
            lines = self._format_size_ap_table(metric)
            for line in lines:
                LOGGER.info(line)
            out_path = save_dir / f"size_ap_results_{metric}.txt"
            out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            LOGGER.info("尺寸分层结果（%s）已保存到 %s", metric, out_path)

    def _format_size_ap_table(self, metric: str) -> list[str]:
        """生成与官方 val 类似的单种分档量指标表。

        列含义对齐 Ultralytics ``DetectionValidator.print_results``：
        Class / Images / Instances / Box(P) / R / mAP50 / mAP50-95。
        Class 列填写尺寸档名；尺寸在 letterbox / imgsz 下按 ``metric`` 计量。

        Args:
            metric (str): 分档量名称。

        Returns:
            (list[str]): 可打印、可写入文件的文本行。
        """
        header = ("%22s" + "%11s" * 6) % (
            "Class",
            "Images",
            "Instances",
            "Box(P)",
            "R",
            "mAP50",
            "mAP50-95",
        )
        row_fmt = "%22s" + "%11i" * 2 + "%11.3g" * 4
        metric_desc = _SIZE_METRIC_HELP.get(metric, metric)
        lines = [
            "",
            (
                fr"======== 尺寸分层指标:{metric}: {metric_desc}；"
                # "letterbox/imgsz；格式对齐 Ultralytics val）========"
            ),
            header,
        ]

        for name, _, _ in self.size_bins:
            bin_stats = self.size_stats[metric][name]
            num_images = int(bin_stats["ni"])
            num_instances = int(bin_stats["nt"])

            # all 档 Images 与官方一致：验证过的总图数
            if name == "all":
                num_images = int(self.seen)

            if num_instances == 0:
                lines.append(row_fmt % (name, num_images, 0, 0, 0, 0, 0))
                continue

            true_positive = (
                np.concatenate(bin_stats["tp"], axis=0)
                if bin_stats["tp"]
                else np.zeros((0, self.niou), dtype=bool)
            )
            conf = (
                np.concatenate(bin_stats["conf"], axis=0)
                if bin_stats["conf"]
                else np.zeros((0,), dtype=np.float32)
            )
            pred_cls = (
                np.concatenate(bin_stats["pred_cls"], axis=0)
                if bin_stats["pred_cls"]
                else np.zeros((0,), dtype=np.float32)
            )
            target_cls = np.concatenate(bin_stats["target_cls"], axis=0)

            # 返回: tp, fp, p, r, f1, ap, ...；p/r 与官方 Box(P)/R 同源
            _, _, precision, recall, _, average_precision, *_ = ap_per_class(
                true_positive,
                conf,
                pred_cls,
                target_cls,
                plot=False,
                names=self.names,
            )
            box_p = float(precision.mean()) if precision.size else 0.0
            box_r = float(recall.mean()) if recall.size else 0.0
            map50 = float(average_precision[:, 0].mean()) if average_precision.size else 0.0
            map50_95 = float(average_precision.mean()) if average_precision.size else 0.0
            lines.append(
                row_fmt
                % (name, num_images, num_instances, box_p, box_r, map50, map50_95)
            )

        lines.append("-" * 70+"\n")
        return lines


def build_parser() -> argparse.ArgumentParser:
    """构建单次「权重 + 数据集」验证的命令行解析器。

    Returns:
        (argparse.ArgumentParser): 已配置的参数解析器。
    """
    metric_choices = ", ".join(_SIZE_METRIC_HELP)
    parser = argparse.ArgumentParser(
        description=(
            "按 GT 在 letterbox/imgsz 下的尺寸（sqrt_wh/short_side/long_side）分层计算 AP"
            "（离线脚本，不改 ultralytics 源码）"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
示例:
  python GP_val_size_ap.py \\
      -w runs/detect/H0_xxx/weights/best.pt \\
      -d ultralytics/cfg/datasets/data_balloon_smallTargetV3.yaml \\
      --imgsz 960 --bins 16,32 --size-metric sqrt_wh,short_side,long_side --name H0_baseline

  # 只评短边分档
  python GP_val_size_ap.py -w ... -d ... --size-metric short_side


分档量可选: {metric_choices}
结果默认保存在 runs/val_size_ap/<name>/（与 detect、val、predict 同级）
""",
    )
    parser.add_argument(
        "--weights",
        "-w",
        required=True,
        help="模型权重 .pt 路径。",
    )
    parser.add_argument(
        "--data",
        "-d",
        required=True,
        help="验证用数据集 yaml。",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="推理尺寸，需与训练一致（默认: 960）。",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="置信度阈值；算 AP 建议 0.001（默认: 0.001）。",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="验证 batch size（默认: 16）。",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="设备，如 0、0,1 或 cpu（默认: 0）。",
    )
    parser.add_argument(
        "--bins",
        default=_DEFAULT_BINS,
        help=(
            f"尺寸分界，逗号分隔（默认: {_DEFAULT_BINS}；"
            "会自动追加 ge* 与 all；单位随 --size-metric）。"
        ),
    )
    parser.add_argument(
        "--size-metric",
        default=_DEFAULT_SIZE_METRICS,
        help=(
            f"分档量，逗号多选（默认: {_DEFAULT_SIZE_METRICS}；"
            f"可选: {metric_choices}）。"
        ),
    )
    parser.add_argument(
        "--project",
        default=_DEFAULT_PROJECT_NAME,
        help=(
            f"结果目录名或绝对路径；相对名会落到 "
            f"runs/{{name}}/，与 detect/val/predict 同级"
            f"（默认: {_DEFAULT_PROJECT_NAME}）。"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help="project 下的本次运行子目录名（默认: 权重文件名 stem）。",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="若指定，则保存官方 Ultralytics 验证图。",
    )
    return parser


def main() -> None:
    """解析命令行参数，执行验证，并打印整体与分层 AP。"""
    args = build_parser().parse_args()
    weights = Path(args.weights).expanduser().resolve()
    if not weights.is_file():
        raise SystemExit(f"未找到权重文件: {weights}")

    SizeStratifiedValidator.size_bins = parse_bins(args.bins)
    SizeStratifiedValidator.size_metrics = parse_size_metrics(args.size_metric)
    run_name = args.name or weights.stem
    # 绝对路径 → runs/val_size_ap/，避免变成 runs/detect/val_size_ap/
    project_dir = resolve_project_dir(args.project)

    model = YOLO(str(weights))
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        device=args.device,
        plots=args.plots,
        save_json=False,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        validator=SizeStratifiedValidator,
        max_det=800,
    )
    # 若与表格中 all 档相差很大，优先检查 imgsz / conf / data 是否一致
    LOGGER.info(
        "官方 box.map50=%.4f map=%.4f", metrics.box.map50, metrics.box.map
    )
    LOGGER.info("结果目录: %s", project_dir / run_name)
    LOGGER.info(
        "分档量: %s",
        ", ".join(
            "%s(%s)" % (m, _SIZE_METRIC_HELP[m])
            for m in SizeStratifiedValidator.size_metrics
        ),
    )


'''

python GP_val_size_ap.py --weights runs/detect/H0_11n_960_maxdet800/weights/best.pt \
        --data data_balloon_smallTargetV3.yaml \
        --name H0_11n_960_maxdet800 \
        --size-metric short_side \
        --conf 0.5 \

'''


if __name__ == "__main__":
    main()

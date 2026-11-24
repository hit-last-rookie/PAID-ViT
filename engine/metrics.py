"""
评估指标 —— 旋转误差、平移误差、综合位姿指标
"""

import torch
import numpy as np
from utils.geometry import rotation_error_deg, translation_error


class PoseMetrics:
    """
    位姿评估指标累积器

    支持逐 batch 累积，最终汇总统计
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """重置所有累积量"""
        self.rot_errors = []   # 旋转误差列表 (度)
        self.trans_errors = [] # 平移误差列表 (米)

    @torch.no_grad()
    def update(
        self,
        R_pred: torch.Tensor,
        R_gt: torch.Tensor,
        t_pred: torch.Tensor,
        t_gt: torch.Tensor,
    ):
        """
        累积一个 batch 的预测与 GT

        Args:
            R_pred: [B, 3, 3]
            R_gt:   [B, 3, 3]
            t_pred: [B, 3]
            t_gt:   [B, 3]
        """
        rot_err = rotation_error_deg(R_pred, R_gt)    # [B]
        trans_err = translation_error(t_pred, t_gt)    # [B]

        self.rot_errors.extend(rot_err.cpu().numpy().tolist())
        self.trans_errors.extend(trans_err.cpu().numpy().tolist())

    def compute(self) -> dict:
        """
        汇总所有累积结果，计算统计指标

        Returns:
            dict: 包含均值、中位数、各分位数等
        """
        rot = np.array(self.rot_errors)
        trans = np.array(self.trans_errors)

        results = {
            "num_samples": len(rot),
            "rot_mean_deg": float(np.mean(rot)),
            "rot_median_deg": float(np.median(rot)),
            "rot_std_deg": float(np.std(rot)),
            "trans_mean_m": float(np.mean(trans)),
            "trans_median_m": float(np.median(trans)),
            "trans_std_m": float(np.std(trans)),
        }

        # 综合位姿指标: 不同阈值下的正确率
        for rot_th in [5.0, 10.0, 15.0]:
            for trans_th in [0.1, 0.5, 1.0]:
                correct = ((rot < rot_th) & (trans < trans_th)).sum()
                key = f"acc_rot{rot_th:.0f}deg_trans{trans_th:.1f}m"
                results[key] = float(correct / len(rot) * 100.0)

        return results

    def summary_string(self) -> str:
        """生成人类可读的评估摘要"""
        results = self.compute()
        lines = [
            f"  样本数:       {results['num_samples']}",
            f"  旋转误差:     {results['rot_mean_deg']:.2f}° (mean) / "
            f"{results['rot_median_deg']:.2f}° (median)",
            f"  平移误差:     {results['trans_mean_m']:.4f}m (mean) / "
            f"{results['trans_median_m']:.4f}m (median)",
            f"  准确率 (5°/0.5m): {results.get('acc_rot5deg_trans0.5m', 0):.1f}%",
            f"  准确率 (10°/1.0m): {results.get('acc_rot10deg_trans1.0m', 0):.1f}%",
        ]
        return "\n".join(lines)

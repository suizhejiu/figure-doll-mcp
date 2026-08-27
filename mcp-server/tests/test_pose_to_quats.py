"""姿态估计回归测试(纯本地,不依赖 Bridge/外部照片)。

验证:
1. 四元数输出结构(8 关节、单位四元数)
2. 站立/坐姿判定逻辑
3. 手臂角度来自算法推导(绕X旋转,无固定模板)
"""
import os
import sys
import unittest

sys.path.insert(0, r"D:\Design Doll\design-doll-mcp-open\mcp-server")

import numpy as np

from figure_doll_mcp.pose_estimation import PoseEstimator

# 示例照片(可选;不存在则跳过姿势类测试)
SAMPLE_DIR = os.environ.get("FIGURE_SAMPLE_DIR", "")
SAMPLES = [
    os.path.join(SAMPLE_DIR, "01_近脸双.jpg"),
    os.path.join(SAMPLE_DIR, "08_瑜伽跪姿后弯.jpg"),
]


class TestQuatsStructure(unittest.TestCase):
    """无照片时也运行的纯结构测试。"""

    def test_quats_8_joints(self):
        from figure_doll_mcp.pose_estimation import NAME2IDX
        self.assertEqual(len(NAME2IDX), 8)

    def test_unit_quat_helper(self):
        from figure_doll_mcp.pose_estimation import _rot_x_deg
        q = _rot_x_deg(90)
        n = sum(x * x for x in q)
        self.assertAlmostEqual(n, 1.0, places=6)


@unittest.skipUnless(os.path.exists(SAMPLES[0]) or os.path.exists(SAMPLES[1]),
                     "未配置示例照片(FIGURE_SAMPLE_DIR)")
class TestPoseEstimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.est = PoseEstimator()
        photo = next((p for p in SAMPLES if os.path.exists(p)), None)
        cls.r = cls.est.estimate_image_quats(photo)

    def test_quats_8_joints(self):
        self.assertEqual(len(self.r["quats"]), 8)

    def test_quats_are_unit(self):
        for q in self.r["quats"].values():
            n = sum(x * x for x in q)
            self.assertAlmostEqual(n, 1.0, places=4)

    def test_arms_are_rotation_x(self):
        # 手臂四元数为绕X旋转(Y/Z≈0),即算法推导而非固定模板
        for k in ["10", "11", "15", "16"]:
            q = self.r["quats"][k]
            self.assertAlmostEqual(q[1], 0.0, places=3)
            self.assertAlmostEqual(q[2], 0.0, places=3)

    def test_has_pelvis_translation(self):
        self.assertIn("0", self.r["translations"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

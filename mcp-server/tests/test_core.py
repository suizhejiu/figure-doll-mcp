"""核心逻辑单元测试(python -m unittest 运行,不依赖 pytest)。

运行:
  .venv\\Scripts\\python.exe -m unittest discover -s mcp-server -t mcp-server
"""
import sys
import unittest

sys.path.insert(0, r"D:\Design Doll\design-doll-mcp\mcp-server")

from figure_doll_mcp import math3d
from figure_doll_mcp.joints import normalize_pose, CANONICAL_JOINTS, DEFAULT_JOINT_MAP
from figure_doll_mcp.pose_library import PoseLibrary


class TestMath3d(unittest.TestCase):
    def test_euler_quat_roundtrip(self):
        for deg in ([0, 0, 0], [90, 0, 0], [0, 45, 0], [10, -20, 30], [0, 0, 90], [-30, 60, -120]):
            q = math3d.euler_to_quat(deg)
            back = math3d.quat_to_euler(q)
            for a, b in zip(deg, back):
                self.assertLess(abs(a - b), 0.01, f"roundtrip {deg} -> {back}")

    def test_quat_unit(self):
        q = math3d.euler_to_quat([33, 44, 55])
        norm = sum(x * x for x in q)
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_rotation_between(self):
        q = math3d.rotation_between([0, -1, 0], [1, 0, 0])  # 下 → 右 = 绕 Z 90°
        e = math3d.quat_to_euler(q)
        self.assertAlmostEqual(e[2], 90.0, places=2)


class TestJoints(unittest.TestCase):
    def test_normalize_pose(self):
        p = normalize_pose({"joints": {"pelvis": {"euler_deg": [1, 2, 3]}}})
        self.assertEqual(p["joints"]["pelvis"]["euler_deg"], [1.0, 2.0, 3.0])

    def test_normalize_quaternion(self):
        p = normalize_pose({"joints": {"pelvis": {"quaternion": [1, 0, 0, 0]}}})
        self.assertEqual(p["joints"]["pelvis"]["quaternion"], [1.0, 0.0, 0.0, 0.0])

    def test_normalize_reject_bad(self):
        with self.assertRaises(ValueError):
            normalize_pose({"joints": {"pelvis": {"euler_deg": [1, 2]}}})

    def test_canonical_joints(self):
        self.assertEqual(len(CANONICAL_JOINTS), 16)


class TestPoseLibrary(unittest.TestCase):
    def test_keyword_match(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            lib = PoseLibrary(d)
            lib.save_pose("站立", {"schema_version": 1, "joints": {}}, ["站立", "站"])
            name, tpl = lib.match_keywords("站立")
            self.assertEqual(name, "站立")

    def test_synonym(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            lib = PoseLibrary(d)
            lib.save_pose("跑", {"schema_version": 1, "joints": {}}, ["奔跑"])
            name, _ = lib.match_keywords("跑步")  # 同义词
            self.assertEqual(name, "跑")

    def test_no_match(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            lib = PoseLibrary(d)
            self.assertIsNone(lib.match_keywords("不存在"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

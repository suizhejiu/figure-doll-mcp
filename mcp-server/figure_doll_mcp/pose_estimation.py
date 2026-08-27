"""MediaPipe 姿态识别 → 目标软件 规范关节(四元数)。

双后端:
  - 首选:旧版 `mp.solutions.pose`(mediapipe 0.10.x,模型内置、离线可用)
  - 兜底:新版 Tasks API `PoseLandmarker`(mediapipe 1.x,需外部 .task 模型文件)

坐标约定(docs/技术方案.md(坐标约定) 实测标定):
  - 目标软件坐标系:Y-up、Z-前、X-右
  - MediaPipe world → DD:(X,Z 不变,Y 取反)
  - 四元数:目标软件四元数约定 [x,y,z,w](与 math3d 的 [w,x,y,z] 不同,勿混用)

主要输出 estimate_image_quats():{quats:{index:[x,y,z,w]}, translations:{0:[x,y,z]}}
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Optional

import numpy as np

from . import math3d
from .joints import CANONICAL_JOINTS

log = logging.getLogger("figure_doll_mcp.pose")

# ---------------------------------------------------------------------------
# MediaPipe Pose 33 关键点索引(0.10.x 与 1.x Tasks 一致)
# ---------------------------------------------------------------------------
LM = {
    "nose": 0,
    "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6,
    "left_ear": 7, "right_ear": 8,
    "mouth_left": 9, "mouth_right": 10,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

# 规范关节名 → (姿态文件) 四元数索引(骨骼标定表)
NAME2IDX = {
    "armR_shoulder": 15, "armR_elbow": 16, "armL_shoulder": 10, "armL_elbow": 11,
    "legR_hip": 23, "legR_knee": 24, "legL_hip": 19, "legL_knee": 20,
}


# ---------------------------------------------------------------------------
#  四元数工具([x,y,z,w] 约定,与 DD (姿态文件) 一致)
# ---------------------------------------------------------------------------
def _rot_x_deg(deg: float) -> list[float]:
    a = math.radians(deg) / 2
    return [math.sin(a), 0.0, 0.0, math.cos(a)]


def _rot_y_deg(deg: float) -> list[float]:
    a = math.radians(deg) / 2
    return [0.0, math.sin(a), 0.0, math.cos(a)]


def _rot_z_deg(deg: float) -> list[float]:
    a = math.radians(deg) / 2
    return [0.0, 0.0, math.sin(a), math.cos(a)]


def _qmul_(a, b) -> list[float]:
    """ 四元数相乘([x,y,z,w],先 a 后 b)。"""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ]


def _mirror_lr(q) -> list[float]:
    """左右镜像:DD 约定 (x, -y, -z, w)。calib_stand(姿态文件) 左右关节逐位吻合(2026-08-27 实测)。"""
    return [q[0], -q[1], -q[2], q[3]]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros(3)


def _vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return b - a


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2


class PoseEstimator:
    """从图片/视频提取 MediaPipe 关键点,映射为 目标软件 规范关节四元数。"""

    # 髋内收补偿:目标软件髋 rest 轻微外展,纯绕X前抬致大腿外展,加 Z 内收回正(2026-08-26)
    HIP_ADDUCT_DEG = 12.0

    # DD rest pose 参考轴(rotation_between 用):手臂/大腿 -Y(下垂),躯干 +Y
    _DD_REST_AXIS = {
        "torso": np.array([0.0, 1.0, 0.0]),
        "upper_arm_R": np.array([0.0, -1.0, 0.0]),
        "upper_arm_L": np.array([0.0, -1.0, 0.0]),
        "thigh_R": np.array([0.0, -1.0, 0.0]),
        "thigh_L": np.array([0.0, -1.0, 0.0]),
        "head": np.array([0.0, 1.0, 0.0]),
    }

    def __init__(
        self,
        model_complexity: int = 1,
        confidence_threshold: float = 0.5,
        smoothing_alpha: float = 0.4,
        mirror_left_right: bool = False,
        model_path: Optional[str] = None,
    ):
        self.model_complexity = model_complexity
        self.confidence_threshold = confidence_threshold
        self.smoothing_alpha = smoothing_alpha
        self.mirror_left_right = mirror_left_right
        self.model_path = model_path
        self._backend = None
        self._solutions = None       # 旧版 mp.solutions.pose
        self._landmarker = None      # 新版 Tasks PoseLandmarker
        self._init_backend()

    # ------------------------------------------------------------------ 后端 --
    def _init_backend(self) -> None:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._solutions = mp.solutions.pose
            self._backend = "solutions"
            log.info("pose backend: mp.solutions.pose")
        else:
            self._backend = "tasks"
            log.info("pose backend: mediapipe.tasks PoseLandmarker")

    def _ensure_tasks_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
        except Exception as e:
            raise RuntimeError(f"mediapipe Tasks API 不可用:{e}") from e
        path = self.model_path or os.path.join(os.path.dirname(__file__), "models", "pose_landmarker_lite.task")
        if not os.path.exists(path):
            raise RuntimeError(
                f"未找到姿态模型文件 {path}。mediapipe 1.x 需要下载 pose_landmarker_*.task "
                f"(或降级到 mediapipe==0.10.14 以使用内置模型)。"
            )
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.confidence_threshold,
            min_pose_presence_confidence=self.confidence_threshold,
            min_tracking_confidence=0.5,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        return self._landmarker

    # ------------------------------------------------------- 关键点提取 ----
    def _extract(self, rgb: np.ndarray) -> dict:
        """返回 {'landmarks': [(x,y,z,vis)*33], 'world': [(x,y,z)*33] 或 None}"""
        if self._backend == "solutions":
            pose = self._solutions.Pose(
                static_image_mode=True,
                model_complexity=self.model_complexity,
                min_detection_confidence=self.confidence_threshold,
                min_tracking_confidence=0.5,
            )
            try:
                res = pose.process(rgb)
            finally:
                pose.close()
            if res.pose_landmarks is None:
                return {"landmarks": None, "world": None}
            lm = [(p.x, p.y, p.z, p.visibility) for p in res.pose_landmarks.landmark]
            wl = None
            if res.pose_world_landmarks is not None:
                wl = [(p.x, p.y, p.z) for p in res.pose_world_landmarks.landmark]
            return {"landmarks": lm, "world": wl}
        # tasks 后端
        import mediapipe as mp
        landmarker = self._ensure_tasks_landmarker()
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = landmarker.detect(mp_img)
        if not res.pose_landmarks:
            return {"landmarks": None, "world": None}
        lm = [(p.x, p.y, p.z, p.visibility) for p in res.pose_landmarks[0]]
        wl = None
        if res.pose_world_landmarks:
            wl = [(p.x, p.y, p.z) for p in res.pose_world_landmarks[0]]
        return {"landmarks": lm, "world": wl}

    def _load_rgb(self, image_path: str) -> np.ndarray:
        """读图 → RGB。优先 PIL(支持中文路径),失败再试 cv2。"""
        try:
            from PIL import Image
            return np.array(Image.open(image_path).convert("RGB"))
        except Exception:
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"无法读取图片:{image_path}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------- 关节角解算 ----
    def _to_pose(self, pts: list[tuple], world: Optional[list[tuple]]) -> dict:
        """输出规范 Pose(欧拉角),用于关节角接口。"""
        if world is not None and len(world) == 33:
            p = [np.array([x, -y, z], dtype=float) for (x, y, z) in world]
        else:
            p = [np.array([x, 1.0 - y, 0.0], dtype=float) for (x, y, z, *_) in pts]

        def get(idx):
            return p[idx]

        l_sh = get(LM["left_shoulder"]); r_sh = get(LM["right_shoulder"])
        l_el = get(LM["left_elbow"]); r_el = get(LM["right_elbow"])
        l_wr = get(LM["left_wrist"]); r_wr = get(LM["right_wrist"])
        l_hi = get(LM["left_hip"]); r_hi = get(LM["right_hip"])
        l_kn = get(LM["left_knee"]); r_kn = get(LM["right_knee"])
        l_an = get(LM["left_ankle"]); r_an = get(LM["right_ankle"])
        nose = get(LM["nose"])

        shoulder_mid = _mid(l_sh, r_sh)
        hip_mid = _mid(l_hi, r_hi)
        seg = {
            "torso": shoulder_mid - hip_mid,
            "head": nose - shoulder_mid,
            "upper_arm_R": _vec(r_sh, r_el), "forearm_R": _vec(r_el, r_wr),
            "upper_arm_L": _vec(l_sh, l_el), "forearm_L": _vec(l_el, l_wr),
            "thigh_R": _vec(r_hi, r_kn), "shin_R": _vec(r_kn, r_an),
            "thigh_L": _vec(l_hi, l_kn), "shin_L": _vec(l_kn, l_an),
        }

        def rot(rest_key: str, segment: str) -> list[float]:
            a = self._DD_REST_AXIS[rest_key]
            b = seg[segment]
            if np.linalg.norm(b) < 1e-6:
                return [0.0, 0.0, 0.0]
            q = math3d.rotation_between(a.tolist(), b.tolist())
            return [round(x, 3) for x in math3d.quat_to_euler(q)]

        def rot_rel(parent: str, child: str) -> list[float]:
            a, b = seg[parent], seg[child]
            if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
                return [0.0, 0.0, 0.0]
            q = math3d.rotation_between(a.tolist(), b.tolist())
            return [round(x, 3) for x in math3d.quat_to_euler(q)]

        shoulder_line = r_sh - l_sh
        chest_yaw = math.degrees(math.atan2(shoulder_line[2], shoulder_line[0])) \
            if np.linalg.norm(shoulder_line) > 1e-6 else 0.0

        joints = {
            "pelvis": {"euler_deg": rot("torso", "torso")},
            "spine1": {"euler_deg": [0.0, 0.0, 0.0]},
            "spine2": {"euler_deg": [0.0, 0.0, 0.0]},
            "neck": {"euler_deg": [0.0, 0.0, 0.0]},
            "head": {"euler_deg": rot("head", "head")},
            "chest": {"euler_deg": [0.0, round(chest_yaw, 3), 0.0]},
        }
        armR = "armR" if not self.mirror_left_right else "armL"
        armL = "armL" if not self.mirror_left_right else "armR"
        legR = "legR" if not self.mirror_left_right else "legL"
        legL = "legL" if not self.mirror_left_right else "legR"

        joints[armR + "_shoulder"] = {"euler_deg": rot("upper_arm_R", "upper_arm_R")}
        joints[armR + "_elbow"] = {"euler_deg": rot_rel("upper_arm_R", "forearm_R")}
        joints[armL + "_shoulder"] = {"euler_deg": rot("upper_arm_L", "upper_arm_L")}
        joints[armL + "_elbow"] = {"euler_deg": rot_rel("upper_arm_L", "forearm_L")}
        joints[legR + "_hip"] = {"euler_deg": rot("thigh_R", "thigh_R")}
        joints[legR + "_knee"] = {"euler_deg": rot_rel("thigh_R", "shin_R")}
        joints[legR + "_ankle"] = {"euler_deg": [0.0, 0.0, 0.0]}
        joints[legL + "_hip"] = {"euler_deg": rot("thigh_L", "thigh_L")}
        joints[legL + "_knee"] = {"euler_deg": rot_rel("thigh_L", "shin_L")}
        joints[legL + "_ankle"] = {"euler_deg": [0.0, 0.0, 0.0]}

        out = {"schema_version": 1, "joints": {}}
        for name in CANONICAL_JOINTS:
            if name in joints:
                out["joints"][name] = joints[name]
        return out

    # ------------------------------------------------------- 对外接口 ----
    def estimate_frame(self, frame_bgr: np.ndarray) -> dict:
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ex = self._extract(rgb)
        if ex["landmarks"] is None:
            raise ValueError("未检测到人体关键点(置信度低于阈值)")
        return self._to_pose(ex["landmarks"], ex["world"])

    def estimate_image(self, image_path: str) -> dict:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在:{image_path}")
        ex = self._extract(self._load_rgb(image_path))
        if ex["landmarks"] is None:
            raise ValueError("未检测到人体关键点(置信度低于阈值)")
        return self._to_pose(ex["landmarks"], ex["world"])

    # --------------------------------------------------- 四元数直接输出 ----
    def estimate_image_quats(self, image_path: str, natural: float = 0.0) -> dict:
        """照片 → DD 四元数 + 骨盆平移。

        流程:MediaPipe 提取 → 坐标变换 → 分段方向 → 关节角(髋/膝/肩/肘)
        → 近脸手模板覆盖 → 骨盆平移。natural>0 时做自然度松弛。
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在:{image_path}")
        ex = self._extract(self._load_rgb(image_path))
        if ex["landmarks"] is None:
            raise ValueError("未检测到人体关键点(置信度低于阈值)")
        if ex["world"] is None or len(ex["world"]) != 33:
            raise ValueError("需要 MediaPipe 3D 世界坐标(pose_world_landmarks)")
        w = ex["world"]
        lm = ex["landmarks"]

        # MediaPipe world → 目标软件坐标(Y 取反)
        def P(idx):
            x, y, z = w[idx]
            return np.array([x, -y, z], dtype=float)

        # 骨骼段方向(目标软件坐标,单位向量)
        seg = {
            "upper_arm_R": _unit(P(LM["right_elbow"]) - P(LM["right_shoulder"])),
            "upper_arm_L": _unit(P(LM["left_elbow"]) - P(LM["left_shoulder"])),
            "forearm_R": _unit(P(LM["right_wrist"]) - P(LM["right_elbow"])),
            "forearm_L": _unit(P(LM["left_wrist"]) - P(LM["left_elbow"])),
            "thigh_R": _unit(P(LM["right_knee"]) - P(LM["right_hip"])),
            "thigh_L": _unit(P(LM["left_knee"]) - P(LM["left_hip"])),
            "shin_R": _unit(P(LM["right_ankle"]) - P(LM["right_knee"])),
            "shin_L": _unit(P(LM["left_ankle"]) - P(LM["left_knee"])),
        }

        # ---- 关节角(髋/膝/肩/肘)----
        hips, knees = self._leg_angles(seg)
        shoulders, elbows = self._arm_angles(seg)

        # ---- 自然度松弛 ----
        if natural > 0:
            shoulders, elbows, knees, hips = self._apply_natural(
                shoulders, elbows, knees, hips, natural)

        # ---- 组装四元数(手臂走算法推导,无模板)----
        results = self._build_quats(shoulders, elbows, hips, knees)

        # ---- 骨盆平移 ----
        translations = self._pelvis_translation(lm, natural=natural)

        return {
            "quats": results,
            "translations": translations,
            "joints_deg": {**hips, **knees, **shoulders, **elbows},
        }

    # --------------------------------------------------- 子步骤 ----
    def _leg_angles(self, seg: dict) -> tuple[dict, dict]:
        """髋/膝角。髋用 hip_raw 映射(坐姿+27/站立20),膝用大腿-小腿夹角。"""
        def hip_raw(thigh):
            # 大腿 YZ 分量:atan2(-z, y)。下垂=-180 附近,前伸≈90
            return math.degrees(math.atan2(-thigh[2], thigh[1])) \
                if abs(thigh[2]) > 0.01 or abs(thigh[1]) > 0.01 else 0.0

        def dd_hip(angle):
            if angle <= 95:
                return angle + 27.0    # 坐姿修正(照片 92→119°,贴近用户 114/125)
            if angle >= 150:
                return 20.0            # 大腿下垂 = 站立/直立依靠(04 实测)
            return angle               # 深蹲直接

        def knee(thigh, shin):
            return math.degrees(math.acos(np.clip(np.dot(thigh, shin), -1, 1)))

        hips_raw = {"legR_hip": hip_raw(seg["thigh_R"]), "legL_hip": hip_raw(seg["thigh_L"])}
        self._last_hips_raw = hips_raw
        hips = {k: dd_hip(v) for k, v in hips_raw.items()}
        knees = {
            "legR_knee": knee(seg["thigh_R"], seg["shin_R"]),
            "legL_knee": knee(seg["thigh_L"], seg["shin_L"]),
        }
        return hips, knees

    def _arm_angles(self, seg: dict) -> tuple[dict, dict]:
        """肩/肘绕X角。肩=atan2(z,-y)相对下垂;肘=上臂-前臂夹角。"""
        def shoulder_x(upper_arm):
            return math.degrees(math.atan2(upper_arm[2], -upper_arm[1]))

        def elbow(upper_arm, forearm):
            return math.degrees(math.acos(np.clip(np.dot(upper_arm, forearm), -1, 1)))

        shoulders = {
            "armR_shoulder": shoulder_x(seg["upper_arm_R"]),
            "armL_shoulder": shoulder_x(seg["upper_arm_L"]),
        }
        elbows = {
            "armR_elbow": elbow(seg["upper_arm_R"], seg["forearm_R"]),
            "armL_elbow": elbow(seg["upper_arm_L"], seg["forearm_L"]),
        }
        return shoulders, elbows

    def _apply_natural(self, shoulders, elbows, knees, hips, natural: float) -> tuple:
        """自然度松弛:肘/膝弯曲量减小,肩微不对称,髋略微收紧。"""
        n = max(0.0, min(1.0, natural))
        elbows = {k: max(15.0, v - 15.0 * n) for k, v in elbows.items()}
        knees = {k: max(15.0, v - 12.0 * n) for k, v in knees.items()}
        shoulders["armR_shoulder"] += 8.0 * n
        shoulders["armL_shoulder"] -= 6.0 * n
        hips["legR_hip"] -= 5.0 * n
        hips["legL_hip"] -= 5.0 * n
        return shoulders, elbows, knees, hips

    def _build_quats(self, shoulders, elbows, hips, knees, near_side=None, far_side=None) -> dict:
        """组装 8 关节四元数。手臂始终用算法推导(肩/肘绕X),不用固定模板。

        2026-08-27 修正:废弃近脸手模板。原模板机制的问题是——瑜伽/健身图的
        手上举/撑地,2D 投影必然靠近头部,腕-鼻距离 < 0.25 误判为近脸手,
        然后硬套"手抬到嘴"的固定四元数 → 每张图都变成右手近脸。改为
        手臂角度一律从照片 3D 上臂/前臂方向推导。
        """
        results = {}
        for name, deg in shoulders.items():
            results[name] = _rot_x_deg(-deg)
        for name, deg in elbows.items():
            results[name] = _rot_x_deg(-deg)
        for name, deg in hips.items():
            results[name] = _qmul_(_rot_x_deg(deg), _rot_z_deg(self.HIP_ADDUCT_DEG))
        for name, deg in knees.items():
            results[name] = _rot_x_deg(-deg)

        quats = {}
        for name, q in results.items():
            if name in NAME2IDX:
                quats[str(NAME2IDX[name])] = q
        return quats

    def _pelvis_translation(self, lm, natural: float = 0.0) -> dict:
        """骨盆平移:站立位(+1.07)或坐地平台(-33~-36,cap 37)。"""
        hip_img_y = (lm[LM["left_hip"]][1] + lm[LM["right_hip"]][1]) / 2
        # 站立判定:大腿下垂(hip_raw≥150°,04 实测),数据由 _leg_angles 存到 _last_hips_raw
        hips_raw = getattr(self, "_last_hips_raw", None)
        is_standing = (hips_raw is not None) and max(hips_raw.values()) >= 150.0
        if is_standing:
            pelvis_y, pelvis_z = 1.07, -0.97
        else:
            hip_drop = (hip_img_y - 0.45) / 0.157 * 37.0  # 0.607(坐地)→-37,cap 37
            hip_drop = max(0.0, min(37.0, hip_drop))
            pelvis_y = round(0.97 - hip_drop, 4)
            pelvis_z = round(-0.9725 + min(5.5, 5.0 * (hip_drop / 37.0)), 4)
        if natural > 0:
            pelvis_z += 0.05 * min(1.0, natural)
        return {"0": [0.3345, pelvis_y, pelvis_z]}

    # ------------------------------------------------------- 视频 ----
    def estimate_video(self, video_path: str, step: int = 1) -> list[dict]:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频:{video_path}")
        poses = []
        prev = None
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step != 0:
                    i += 1
                    continue
                i += 1
                try:
                    p = self.estimate_frame(frame)
                except ValueError:
                    p = None
                if p is not None:
                    p = self._smooth(p, prev)
                    prev = p
                    poses.append(p)
        finally:
            cap.release()
        return poses

    def _smooth(self, p: dict, prev: Optional[dict]) -> dict:
        if prev is None or self.smoothing_alpha <= 0:
            return p
        a = self.smoothing_alpha
        out = {"schema_version": 1, "joints": {}}
        for name in p["joints"]:
            e = p["joints"][name]["euler_deg"]
            if name in prev.get("joints", {}):
                pe = prev["joints"][name]["euler_deg"]
                e = [a * x + (1 - a) * y for x, y in zip(e, pe)]
            out["joints"][name] = {"euler_deg": [round(x, 3) for x in e]}
        return out

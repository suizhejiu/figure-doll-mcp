"""规范关节定义 + 骨骼索引映射。单一事实来源。

命名约定:以人偶自身坐标系,legR/armR 为"从人偶视角看右侧"(与观察者相反)。
骨骼索引映射为抽象层:适配具体 3D 软件时,按该软件骨骼编号填写即可。
"""
from __future__ import annotations

# 规范关节顺序(用于序列化稳定性)
CANONICAL_JOINTS: list[str] = [
    "pelvis",
    "spine1", "spine2", "neck", "head",
    "legR_hip", "legR_knee", "legR_ankle",
    "legL_hip", "legL_knee", "legL_ankle",
    "chest",
    "armR_shoulder", "armR_elbow",
    "armL_shoulder", "armL_elbow",
]

# 规范名 -> 骨骼索引(默认映射,适配层可按软件覆盖)
# 示例布局:0=骨盆(根,含平移) | 1-4=脊柱 | 6-7=颈/头
#          9-11=左臂(锁骨/肩/肘) | 14-16=右臂(锁骨/肩/肘)
#          19-21=左腿(髋/膝/踝) | 23-25=右腿(髋/膝/踝)
# 注:锁骨(9/14)未纳入规范关节;臂"肩"映射到主旋转关节(10/15)。
DEFAULT_JOINT_MAP: dict[str, int] = {
    "pelvis": 0,
    "spine1": 1, "spine2": 2, "chest": 3,
    "neck": 6, "head": 7,
    "armL_shoulder": 10, "armL_elbow": 11,
    "armR_shoulder": 15, "armR_elbow": 16,
    "legL_hip": 19, "legL_knee": 20, "legL_ankle": 21,
    "legR_hip": 23, "legR_knee": 24, "legR_ankle": 25,
}


def normalize_pose(pose: dict) -> dict:
    """校验并规范化一个 Pose(接受 euler_deg 或 quaternion)。"""
    joints = pose.get("joints")
    if not isinstance(joints, dict):
        raise ValueError("pose.joints must be a dict")
    out: dict = {"schema_version": 1, "joints": {}}
    for name in CANONICAL_JOINTS:
        v = joints.get(name)
        if v is None:
            continue
        if not isinstance(v, dict):
            raise ValueError(f"joint {name} value must be dict")
        if "euler_deg" in v:
            e = v["euler_deg"]
            if len(e) != 3:
                raise ValueError(f"joint {name} euler_deg must be len 3")
            out["joints"][name] = {"euler_deg": [float(x) for x in e]}
        elif "quaternion" in v:
            q = v["quaternion"]
            if len(q) != 4:
                raise ValueError(f"joint {name} quaternion must be len 4")
            out["joints"][name] = {"quaternion": [float(x) for x in q]}
        else:
            raise ValueError(f"joint {name} must have euler_deg or quaternion")
    if "root" in pose and isinstance(pose["root"], dict):
        out["root"] = pose["root"]
    return out

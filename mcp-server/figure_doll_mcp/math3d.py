"""3D 数学工具:四元数/欧拉角/向量。约定统一在此模块。"""
from __future__ import annotations

import math
from typing import Sequence


def normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(float(x) ** 2 for x in v))
    if n < 1e-12:
        return [0.0, 0.0, 0.0]
    return [float(x) / n for x in v]


def cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """两向量夹角(度)。"""
    na, nb = normalize(a), normalize(b)
    c = max(-1.0, min(1.0, dot(na, nb)))
    return math.degrees(math.acos(c))


def _deg2rad(d: float) -> float:
    return float(d) * math.pi / 180.0


def _rad2deg(r: float) -> float:
    return float(r) * 180.0 / math.pi


def euler_to_quat(deg: Sequence[float], order: str = "xyz") -> list[float]:
    """欧拉角(度)→ 四元数 [w,x,y,z]。order 为内旋(intrinsic)顺序,当前支持 'xyz'。

    与 quat_to_euler 严格互逆(已验证 round-trip)。

      对右肩(索引15)设单轴 +90° 四元数,观察手臂方向:
      - 绕 X 轴 +90° → 手臂向前(朝观察者)抬
      - 绕 Y 轴 +90° → 手臂高举过头顶
      - 绕 Z 轴 +90° → 手臂侧面平举(水平展开)
      这与 XNA/右手坐标系(Y-up、Z-前、X-右)一致,
      math3d 的 xyz 内旋 euler→quat 无需额外修正。
    """
    r = [_deg2rad(deg[0]), _deg2rad(deg[1]), _deg2rad(deg[2])]
    cx, sx = math.cos(r[0] / 2), math.sin(r[0] / 2)
    cy, sy = math.cos(r[1] / 2), math.sin(r[1] / 2)
    cz, sz = math.cos(r[2] / 2), math.sin(r[2] / 2)
    if order != "xyz":
        raise ValueError(f"unsupported order {order}")
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return [w, x, y, z]


def quat_to_euler(q: Sequence[float], order: str = "xyz") -> list[float]:
    """四元数 [w,x,y,z] → 欧拉角(度),order 当前支持 'xyz'。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    if order != "xyz":
        raise ValueError(f"unsupported order {order}")
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return [_rad2deg(roll), _rad2deg(pitch), _rad2deg(yaw)]


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> list[float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def quat_conjugate(q: Sequence[float]) -> list[float]:
    return [q[0], -q[1], -q[2], -q[3]]


def rotation_between(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """返回把向量 a 转到向量 b 的旋转四元数 [w,x,y,z]。"""
    na, nb = normalize(a), normalize(b)
    d = dot(na, nb)
    if d > 0.999999:
        return [1.0, 0.0, 0.0, 0.0]
    if d < -0.999999:
        axis = cross([1, 0, 0], na)
        if math.sqrt(dot(axis, axis)) < 1e-6:
            axis = cross([0, 1, 0], na)
        axis = normalize(axis)
        return [0.0, axis[0], axis[1], axis[2]]
    c = cross(na, nb)
    s = math.sqrt((1 + d) * 2)
    inv = 1.0 / s
    return [s * 0.5, c[0] * inv, c[1] * inv, c[2] * inv]

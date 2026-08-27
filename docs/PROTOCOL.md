# 驱动适配层通信协议(JSON-RPC over TCP)

MCP Server(Python)↔ 驱动适配层之间的权威接口规范。适配层负责把"规范姿态"落实到具体 3D 软件。

## 1. 传输

- TCP,默认 `127.0.0.1:7860`(见 `config.yaml` 的 `driver.port`)。
- **NDJSON**:每行一个 JSON 对象,UTF-8 编码,以 `\n` 结尾。
- 适配层是服务端,MCP Server 是客户端;长连接,可复用。

## 2. 消息

请求(客户端 → 服务端):
```json
{"id": 1, "method": "set_pose", "params": {"pose": {...}}}
```

成功响应:
```json
{"id": 1, "result": {"ok": true}}
```

错误响应:
```json
{"id": 1, "error": {"code": -32000, "message": "..."}}
```

通知(服务端 → 客户端,无 `id`,客户端不回):
```json
{"method": "status", "params": {"event": "figure_closed"}}
```

## 3. 错误码

| code | 含义 |
|---|---|
| -32700 | JSON 解析失败 |
| -32600 | 非法请求 |
| -32601 | 方法不存在 |
| -32602 | 非法参数 |
| -32603 | 内部错误 |
| 1000 | 目标软件未运行 |
| 1001 | 主窗口未找到 |
| 1002 | UI 元素未找到 |
| 1003 | 操作超时 |
| 1004 | 导出失败 |

## 4. 方法(客户端 → 服务端)

| method | params | result | 说明 |
|---|---|---|---|
| `ping` | `{}` | `{ok, status}` | 心跳;status ∈ `running`/`not_running` |
| `launch` | `{scene_path?}` | `{pid, window_ready}` | 启动目标软件,可选加载场景 |
| `connect` | `{}` | `{pid}` | 连接已运行的实例 |
| `close` | `{}` | `{ok}` | 关闭 |
| `is_running` | `{}` | `{running}` | |
| `get_bone_hierarchy` | `{}` | `{bones:[{index,parent}]}` | 骨骼树 |
| `get_pose` | `{}` | `{pose}` | 读取当前姿态 |
| `set_pose` | `{quats:{index:[x,y,z,w]}}` | `{ok, applied}` | 覆盖设置姿态 |
| `adjust_pose` | `{adjustments}` | `{ok}` | 增量微调 |
| `apply_hand_preset` | `{name}` | `{ok}` | 手部预设 |
| `apply_foot_preset` | `{name}` | `{ok}` | 脚部预设 |
| `apply_pose_quats` | `{quats, translations?}` | `{ok, patched}` | 四元数+平移直接应用(照片链路) |
| `load_scene` | `{path}` | `{ok}` | 打开场景 |
| `save_scene` | `{path}` | `{ok}` | 保存场景 |
| `set_camera` | `{yaw,pitch,distance}` | `{ok}` | 相机位姿(度/单位) |
| `render_view` | `{camera:{yaw,pitch,distance}, resolution:{w,h}, path}` | `{path}` | 相机+导出 PNG |
| `export_image` | `{path,resolution?,background?}` | `{path}` | 导出当前视图 |
| `export_model` | `{format,path}` | `{path}` | 导出模型 |
| `screenshot` | `{path}` | `{path}` | 抓取当前视图 |

## 5. Pose 规范

```json
{
  "schema_version": 1,
  "joints": {
    "pelvis":        {"euler_deg": [0, 0, 0]},
    "spine1":        {"euler_deg": [0, 5, 0]},
    "spine2":        {"euler_deg": [0, 0, 0]},
    "neck":          {"euler_deg": [0, 0, 0]},
    "head":          {"euler_deg": [0, 0, 0]},
    "legR_hip":      {"euler_deg": [-30, 0, 0]},
    "legR_knee":     {"euler_deg": [60, 0, 0]},
    "legR_ankle":    {"euler_deg": [0, 0, 0]},
    "legL_hip":      {"euler_deg": [30, 0, 0]},
    "legL_knee":     {"euler_deg": [60, 0, 0]},
    "legL_ankle":    {"euler_deg": [0, 0, 0]},
    "chest":         {"euler_deg": [0, 0, 0]},
    "armR_shoulder": {"euler_deg": [0, 0, -20]},
    "armR_elbow":    {"euler_deg": [0, 0, 0]},
    "armL_shoulder": {"euler_deg": [0, 0, 20]},
    "armL_elbow":    {"euler_deg": [0, 0, 0]}
  },
  "root": {"translation": [0, 0, 0], "quaternion": [1, 0, 0, 0]}
}
```

- 每个关节可给 `euler_deg`(欧拉角,度,`[x,y,z]`)**或** `quaternion`(四元数,`[w,x,y,z]`)。
- 单位约定:角度=度;`root.translation` = 米。
- 关节名(规范名)与目标软件骨骼索引的对应关系存于 `config.yaml` 的 `pose.joint_map`,按目标软件骨骼编号配置。

## 6. 生命周期约定

1. MCP Server 启动时 `ping`;若 `not_running`,按需 `launch`。
2. `launch`/`connect` 成功后再发控制类方法;否则返回错误 1000。
3. 目标软件被外部关闭时,适配层发通知 `{"method":"status","params":{"event":"figure_closed"}}`。

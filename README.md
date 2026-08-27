# FigureDoll MCP —— AI 驱动的 3D 人偶姿态控制

通过标准 [MCP(Model Context Protocol)](https://modelcontextprotocol.io) 让任意 AI 客户端(Claude Desktop / Cursor / Cline 等)控制 3D 人偶软件:设姿态、从照片/关键词匹配姿态、姿态库管理、多角度渲染导出。

## 架构

```
AI 客户端 → MCP(stdio/SSE) → MCP Server(Python) → 驱动适配层 → 3D 人偶软件
```

- **MCP Server**(Python 3.12):10 个工具、姿态识别(MediaPipe 0.10.14)、姿态库。
- **驱动适配层**:本仓库提供协议定义与示例;具体 3D 软件适配由使用者按协议对接(见 `docs/PROTOCOL.md`)。
- 姿态识别直接输出**关节四元数**,不依赖截图 + 视觉模型。

## 目录

```
figure-doll-mcp/
├── docs/              技术方案 / 协议 / 部署配置
├── mcp-server/        Python MCP Server(figure_doll_mcp 包)
│   └── figure_doll_mcp/{server,protocol,joints,math3d,config,pose_library,pose_estimation}.py
├── pose-library/      姿态库(关键词索引,JSON)
├── tools/             自测 / 标定助手
└── README.md
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r mcp-server/requirements.txt

# 2. 配置(复制并修改 config.example)
#    - 指定驱动适配层地址(host/port)
#    - 指定姿态库路径

# 3. 启动(stdio,默认)
python -m figure_doll_mcp.server

# 4. 启动(SSE)
python -m figure_doll_mcp.server --sse
```

## 核心工具

| 工具 | 说明 |
|---|---|
| `set_pose` | 按关节欧拉角/四元数设姿态 |
| `match_pose_from_image` | 从照片识别姿态(MediaPipe,真人/二次元均可) |
| `match_pose_from_keywords` | 按关键词匹配姿态库(如"奔跑""出拳") |
| `adjust_pose` | 增量微调关节 |
| `render_view` | 多角度渲染导出 PNG |
| `save_pose_template` / `list_pose_templates` | 姿态库管理 |

## 姿态识别原理

1. MediaPipe Pose 提取 33 关键点(优先 3D 世界坐标)
2. 坐标变换到目标软件坐标系(Y 取反等,按约定)
3. 关节旋转 = 相对 rest 轴的旋转四元数(XNA 约定 [x,y,z,w])
4. 支持 `natural` 参数:0-1 松弛度,让姿态更自然

详见 `docs/技术方案.md` 的坐标约定部分。

## 已知边界

- 单张 2D 照片缺失深度信息,肩/髋等球窝关节的 Y/Z 旋转无法可靠推断(经实验验证)。
- 建议配合深度源(手机 ARKit / RGB-D 相机)提升精度,或使用交互式校正闭环积累风格样本。

## License

MIT(见 LICENSE)

## 致谢

架构参考 [Blender MCP](https://github.com/ahujasid/blender-mcp) 的双进程设计。

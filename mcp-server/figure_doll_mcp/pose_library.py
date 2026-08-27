"""姿态库:关键词索引 + 模板读写。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("figure_doll_mcp.library")

# 内置同义词表(可扩展,config 里可覆盖)
DEFAULT_SYNONYMS: dict[str, list[str]] = {
    "奔跑": ["跑", "跑步", "疾跑", "冲刺"],
    "站立": ["站", "立正", "站姿"],
    "挥手": ["招手", "挥手告别", "打招呼"],
    "坐下": ["坐", "坐姿", "坐着"],
    "出拳": ["拳", "打击", "挥拳", "冲拳"],
    "踢": ["踢腿", "踢击", "踹"],
    "蹲": ["蹲下", "下蹲", "蹲姿"],
}


class PoseLibrary:
    def __init__(self, path: str | Path, synonyms: Optional[dict[str, list[str]]] = None):
        self.path = Path(path)
        self.synonyms = {**DEFAULT_SYNONYMS, **(synonyms or {})}
        self._poses: dict[str, dict] = {}
        self._index: dict[str, list[str]] = {}
        self.load()

    def load(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self._poses.clear()
        self._index.clear()
        for f in sorted(self.path.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning("skip bad pose file %s: %s", f, e)
                continue
            name = data.get("name") or f.stem
            self._poses[name] = data
            for kw in data.get("keywords", []):
                self._index.setdefault(kw.lower(), []).append(name)

    def save_pose(self, name: str, pose: dict, keywords: list[str], thumbnail: Optional[str] = None) -> str:
        """自定义姿态入库。返回模板名。"""
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name)
        data = {
            "name": safe,
            "keywords": [k.lower() for k in keywords],
            "pose": pose,
            "thumbnail": thumbnail,
        }
        (self.path / f"{safe}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._poses[safe] = data
        for kw in data["keywords"]:
            self._index.setdefault(kw, []).append(safe)
        log.info("saved pose template %s (%s)", safe, data["keywords"])
        return safe

    def list_templates(self) -> list[str]:
        return sorted(self._poses.keys())

    def get_template(self, name: str) -> Optional[dict]:
        return self._poses.get(name)

    def _expand_keywords(self, keywords: list[str]) -> list[str]:
        out = set()
        for k in keywords:
            k = k.strip().lower()
            if not k:
                continue
            out.add(k)
            for syn in self.synonyms.get(k, []):
                out.add(syn.lower())
            # 反向:若某同义词组包含 k,则把组内其它词也纳入
            for head, syns in self.synonyms.items():
                if k in [s.lower() for s in syns]:
                    out.add(head.lower())
                    out.update(s.lower() for s in syns)
        return list(out)

    def match_keywords(self, keywords: str | list[str]) -> Optional[tuple[str, dict]]:
        """按关键词匹配姿态,返回 (模板名, pose 数据) 或 None。"""
        if isinstance(keywords, str):
            kws = [keywords]
        else:
            kws = list(keywords)
        expanded = self._expand_keywords(kws)
        scores: dict[str, int] = {}
        for kw in expanded:
            for hit in self._index.get(kw, []):
                scores[hit] = scores.get(hit, 0) + 1
        if not scores:
            return None
        best = max(scores, key=lambda n: (scores[n], n))
        return best, self._poses[best]

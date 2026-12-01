"""Folder-based Skills loader with lazy body loading (Challenge 10)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillSummary:
    name: str
    description: str
    path: Path


class SkillRegistry:
    """Discovers skills/<name>/SKILL.md folders dynamically; deleting a folder removes the skill."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = skills_dir

    def list_summaries(self) -> list[SkillSummary]:
        if not self.skills_dir.is_dir():
            return []
        found: list[SkillSummary] = []
        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            raw = skill_md.read_text(encoding="utf-8")
            name_m = re.search(r"^name:\s*(.+)$", raw, re.MULTILINE)
            desc_m = re.search(r"^description:\s*(.+)$", raw, re.MULTILINE)
            name = name_m.group(1).strip() if name_m else skill_md.parent.name
            desc = desc_m.group(1).strip() if desc_m else "No description."
            found.append(SkillSummary(name=name, description=desc, path=skill_md))
        return found

    def one_line_context(self) -> str:
        summaries = self.list_summaries()
        if not summaries:
            return "Available skills: none."
        lines = ["Available skills (load full body with load_skill when relevant):"]
        for s in summaries:
            lines.append(f"- {s.name}: {s.description}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> dict:
        for s in self.list_summaries():
            if s.name == name or s.path.parent.name == name:
                scripts_dir = s.path.parent / "scripts"
                scripts = [p.name for p in sorted(scripts_dir.glob("*"))] if scripts_dir.is_dir() else []
                return {
                    "ok": True,
                    "name": s.name,
                    "body": s.path.read_text(encoding="utf-8"),
                    "scripts": scripts,
                }
        return {"ok": False, "error": f"Skill '{name}' not found (folder may have been removed)."}

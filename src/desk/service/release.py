"""Versioned prompts/config, canary rollout, eval release gate, and 1-step rollback (Challenge 15)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from desk.config import DeskConfig
from desk.evals.suite import run_eval_suite


class ReleaseManager:
    """Manages versioned prompts/config, canary splits, CI eval gates, and 1-step rollback."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.config_path.is_file():
            self._write(
                {
                    "active_version": "v1.0.0",
                    "previous_version": None,
                    "canary_version": None,
                    "canary_pct": 0,
                    "versions": {
                        "v1.0.0": {"prompt_variant": "good", "notes": "Production baseline"},
                    },
                }
            )

    def _read(self) -> dict[str, Any]:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def _write(self, data: dict[str, Any]) -> None:
        self.config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def status(self) -> dict[str, Any]:
        return self._read()

    def deploy_release(
        self,
        version: str,
        *,
        prompt_variant: str = "good",
        canary_pct: int = 100,
        min_pass_rate: float = 0.85,
        traces_dir: Path | None = None,
        config: DeskConfig | None = None,
    ) -> dict[str, Any]:
        """Run eval gate before deploying; block bad release or roll out canary/active."""
        eval_res = run_eval_suite(
            trials=1,
            prompt_variant=prompt_variant,
            min_pass_rate=min_pass_rate,
            traces_dir=traces_dir or (self.config_path.parent / "release_traces"),
            config=config,
        )
        if not eval_res["ci_passed"]:
            return {
                "deployed": False,
                "blocked_by_eval_gate": True,
                "version": version,
                "pass_rate": eval_res["pass_rate"],
                "threshold": min_pass_rate,
            }

        state = self._read()
        state["versions"][version] = {"prompt_variant": prompt_variant, "pass_rate": eval_res["pass_rate"]}
        if canary_pct < 100:
            state["canary_version"] = version
            state["canary_pct"] = canary_pct
        else:
            state["previous_version"] = state["active_version"]
            state["active_version"] = version
            state["canary_version"] = None
            state["canary_pct"] = 0
        self._write(state)
        return {
            "deployed": True,
            "blocked_by_eval_gate": False,
            "version": version,
            "pass_rate": eval_res["pass_rate"],
            "state": state,
        }

    def rollback(self) -> dict[str, Any]:
        """One-step instant rollback to previous_version."""
        state = self._read()
        prev = state.get("previous_version")
        if not prev:
            raise RuntimeError("No previous_version available for rollback.")
        cur = state["active_version"]
        state["active_version"] = prev
        state["previous_version"] = cur
        state["canary_version"] = None
        state["canary_pct"] = 0
        self._write(state)
        return {"rolled_back_from": cur, "active_version": prev}

    def select_version(self, rng: random.Random | None = None) -> str:
        state = self._read()
        canary = state.get("canary_version")
        pct = int(state.get("canary_pct", 0))
        if canary and pct > 0:
            r = (rng or random).randint(1, 100)
            if r <= pct:
                return canary
        return state["active_version"]

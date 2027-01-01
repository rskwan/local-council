#!/usr/bin/env python3
"""Shared model, preset, and effort registry loaded from scripts/models.json.

Single source of truth for the CLI (`council.py`), web UI (`council_ui.py`),
and helper scripts (`save_run.py`). Zero third-party dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).resolve().parent / "models.json"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: str  # "local" | "openrouter"
    display_name: str
    slug: str = ""
    short_name: str = ""
    cost: str = ""
    zdr: str = ""
    big_pack: str = ""
    japanese: str = ""
    best_for: str = ""
    cli_model_help: str = ""
    effort_map: dict[str, str] = field(default_factory=dict)

    def to_ui_meta(self) -> dict[str, str]:
        return {
            "short_name": self.short_name,
            "cost": self.cost,
            "zdr": self.zdr,
            "big_pack": self.big_pack,
            "japanese": self.japanese,
            "best_for": self.best_for,
        }


@dataclass(frozen=True)
class PresetSpec:
    id: str
    label: str
    models: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class Registry:
    models: tuple[ModelSpec, ...]
    presets: tuple[PresetSpec, ...]
    effort_choices: tuple[str, ...]
    ui_effort_choices: tuple[str, ...]
    openrouter_effort_map: dict[str, str]
    default_synthesizer: str
    default_preset_without_openrouter: str
    default_preset_with_openrouter: str

    @property
    def models_by_id(self) -> dict[str, ModelSpec]:
        return {m.id: m for m in self.models}

    @property
    def presets_by_id(self) -> dict[str, PresetSpec]:
        return {p.id: p for p in self.presets}

    @property
    def local_models(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.models if m.kind == "local")

    @property
    def openrouter_aliases(self) -> dict[str, str]:
        return {m.id: m.slug for m in self.models if m.kind == "openrouter"}

    @property
    def preset_models(self) -> dict[str, tuple[str, ...]]:
        return {p.id: p.models for p in self.presets}

    @property
    def display_names(self) -> dict[str, str]:
        return {m.id: m.display_name for m in self.models}

    def resolve_effort(self, model_id: str, effort: str | None) -> str | None:
        if not effort:
            return None
        spec = self.models_by_id.get(model_id)
        if spec is not None and spec.kind == "local":
            return spec.effort_map.get(effort, effort)
        return self.openrouter_effort_map.get(effort, effort)

    def display_name_for(self, who: str) -> str:
        spec = self.models_by_id.get(who)
        if spec is not None:
            return spec.display_name
        if who.startswith("or:"):
            return f"{who[3:]} (OpenRouter)"
        if "/" in who:
            return f"{who} (OpenRouter)"
        return who

    def resolved_aliases(self, cfg: dict[str, Any] | None = None) -> dict[str, str]:
        """Return OpenRouter alias -> slug mapping with config.json and env overrides."""
        aliases = dict(self.openrouter_aliases)
        if isinstance(cfg, dict):
            cfg_aliases = cfg.get("aliases")
            if isinstance(cfg_aliases, dict):
                for k, v in cfg_aliases.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        aliases[k.strip().lower()] = v.strip()
        for alias in tuple(aliases.keys()):
            env_key = f"COUNCIL_{alias.upper().replace('-', '_')}_MODEL"
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                aliases[alias] = env_val
        return aliases

    def resolved_presets(self, cfg: dict[str, Any] | None = None) -> dict[str, PresetSpec]:
        """Return preset id -> PresetSpec with optional user presets from config.json."""
        presets: dict[str, PresetSpec] = {p.id: p for p in self.presets}
        if isinstance(cfg, dict):
            cfg_presets = cfg.get("presets")
            if isinstance(cfg_presets, dict):
                for raw_k, raw_v in cfg_presets.items():
                    if not isinstance(raw_k, str) or not raw_k.strip():
                        continue
                    pid = raw_k.strip().lower()
                    if isinstance(raw_v, list):
                        m_list = tuple(str(m).strip() for m in raw_v if str(m).strip())
                        if m_list:
                            presets[pid] = PresetSpec(id=pid, label=pid, models=m_list)
                    elif isinstance(raw_v, dict):
                        m_raw = raw_v.get("models")
                        if isinstance(m_raw, list):
                            m_list = tuple(str(m).strip() for m in m_raw if str(m).strip())
                            if m_list:
                                presets[pid] = PresetSpec(
                                    id=pid,
                                    label=str(raw_v.get("label") or pid),
                                    models=m_list,
                                    description=str(raw_v.get("description") or ""),
                                )
        return presets


def load_registry(path: Path = REGISTRY_PATH) -> Registry:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Registry at {path} must be a JSON object")

    models: list[ModelSpec] = []
    seen_models: set[str] = set()
    for item in raw.get("models", []):
        mid = str(item["id"]).strip()
        kind = str(item["kind"]).strip()
        if not mid or mid in seen_models:
            raise ValueError(f"Duplicate or empty model id in {path}: {mid!r}")
        if kind not in ("local", "openrouter"):
            raise ValueError(f"Invalid kind {kind!r} for model {mid!r}")
        slug = str(item.get("slug", "")).strip()
        if kind == "openrouter" and not slug:
            raise ValueError(f"OpenRouter model {mid!r} missing slug in {path}")
        seen_models.add(mid)
        models.append(ModelSpec(
            id=mid,
            kind=kind,
            display_name=str(item["display_name"]).strip(),
            slug=slug,
            short_name=str(item.get("short_name", "")).strip(),
            cost=str(item.get("cost", "")).strip(),
            zdr=str(item.get("zdr", "")).strip(),
            big_pack=str(item.get("big_pack", "")).strip(),
            japanese=str(item.get("japanese", "")).strip(),
            best_for=str(item.get("best_for", "")).strip(),
            cli_model_help=str(item.get("cli_model_help", "")).strip(),
            effort_map={str(k): str(v) for k, v in (item.get("effort_map") or {}).items()},
        ))

    presets: list[PresetSpec] = []
    seen_presets: set[str] = set()
    for item in raw.get("presets", []):
        pid = str(item["id"]).strip()
        if not pid or pid in seen_presets:
            raise ValueError(f"Duplicate or empty preset id in {path}: {pid!r}")
        p_models = tuple(str(m).strip() for m in item.get("models", []) if str(m).strip())
        if not p_models:
            raise ValueError(f"Preset {pid!r} has no models in {path}")
        unknown = [m for m in p_models if m not in seen_models]
        if unknown:
            raise ValueError(f"Preset {pid!r} references unknown model(s): {unknown}")
        seen_presets.add(pid)
        presets.append(PresetSpec(
            id=pid,
            label=str(item.get("label") or pid).strip(),
            models=p_models,
            description=str(item.get("description", "")).strip(),
        ))

    efforts = raw.get("efforts") or {}
    effort_choices = tuple(str(e) for e in efforts.get("choices", ("low", "medium", "high", "xhigh", "max")))
    ui_effort_choices = tuple(str(e) for e in efforts.get("ui_choices", ("low", "medium", "high", "xhigh")))
    or_effort_map = {str(k): str(v) for k, v in (efforts.get("openrouter_map") or {}).items()}

    default_syn = str(raw.get("default_synthesizer", "claude")).strip() or "claude"
    default_without_or = str(raw.get("default_preset_without_openrouter", "3")).strip()
    default_with_or = str(raw.get("default_preset_with_openrouter", "5")).strip()
    for req_preset in (default_without_or, default_with_or):
        if req_preset not in seen_presets:
            raise ValueError(f"Default preset {req_preset!r} not defined in {path}")

    return Registry(
        models=tuple(models),
        presets=tuple(presets),
        effort_choices=effort_choices,
        ui_effort_choices=ui_effort_choices,
        openrouter_effort_map=or_effort_map,
        default_synthesizer=default_syn,
        default_preset_without_openrouter=default_without_or,
        default_preset_with_openrouter=default_with_or,
    )


REGISTRY = load_registry()

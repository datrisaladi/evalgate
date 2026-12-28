"""Config files (TOML, or YAML when PyYAML is installed)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .data import EvalGateError


@dataclass
class MetricConfig:
    name: str
    type: str = "auto"  # auto, binary, numeric
    higher_is_better: bool = True
    margin: float | None = None
    gate: bool = True


@dataclass
class Config:
    alpha: float = 0.05
    margin: float = 0.02
    resamples: int = 5000
    seed: int = 0
    min_examples: int = 20
    slices: list[str] = field(default_factory=list)
    metrics: list[MetricConfig] = field(default_factory=list)
    gate_slices: bool = False

    def validate(self) -> "Config":
        def number(v):
            return isinstance(v, (int, float)) and not isinstance(v, bool)

        def integer(v):
            return isinstance(v, int) and not isinstance(v, bool)

        if not number(self.alpha) or not 0 < self.alpha < 0.5:
            raise EvalGateError("alpha must be between 0 and 0.5")
        if not integer(self.resamples) or self.resamples < 1000:
            raise EvalGateError("resamples must be an integer of at least 1000")
        if not integer(self.seed) or self.seed < 0:
            raise EvalGateError("seed must be a non-negative integer")
        if not integer(self.min_examples) or self.min_examples < 2:
            raise EvalGateError("min_examples must be an integer of at least 2")
        if not isinstance(self.slices, list) or not all(isinstance(s, str) for s in self.slices):
            raise EvalGateError("slices must be a list of names")
        if not isinstance(self.gate_slices, bool) or (self.gate_slices and not self.slices):
            raise EvalGateError("gate_slices must be boolean and requires slices when enabled")
        if len(set(self.slices)) != len(self.slices):
            raise EvalGateError("a slice is listed twice in the config")
        names = [m.name for m in self.metrics]
        if len(names) != len(set(names)):
            raise EvalGateError("a metric is listed twice in the config")
        for m in self.metrics:
            if m.type not in ("auto", "binary", "numeric"):
                raise EvalGateError(f"metric '{m.name}': type must be auto, binary or numeric")
            if not isinstance(m.higher_is_better, bool) or not isinstance(m.gate, bool):
                raise EvalGateError(f"metric '{m.name}': higher_is_better and gate must be true or false")
        for margin in [self.margin] + [m.margin for m in self.metrics if m.margin is not None]:
            if not number(margin) or not 0 <= margin < float("inf"):
                raise EvalGateError("margin must be a finite number, zero or larger")
        if self.metrics and not any(m.gate for m in self.metrics):
            raise EvalGateError("at least one metric must have gate = true")
        return self


def _build(cls, raw, where):
    if not isinstance(raw, dict):
        raise EvalGateError(f"{where} must be a table of settings")
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise EvalGateError(f"unknown setting in {where}: {', '.join(sorted(map(str, unknown)))}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise EvalGateError(f"{where}: every metric needs a name") from exc


def load_config(path=None) -> Config:
    if path is None:
        return Config()
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalGateError(f"cannot read config {path}: {exc}") from exc
    suffix = path.suffix.lower()
    if suffix == ".toml":
        try:
            raw = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise EvalGateError(f"invalid TOML in {path}: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise EvalGateError("YAML config needs PyYAML (pip install 'evalgate[yaml]'); "
                                "TOML works without it") from exc
        try:
            raw = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            raise EvalGateError(f"invalid YAML in {path}: {exc}") from exc
    else:
        raise EvalGateError("config must be a .toml, .yaml or .yml file")
    if not isinstance(raw, dict):
        raise EvalGateError("config must be a table of settings")
    metrics = raw.pop("metrics", [])
    if not isinstance(metrics, list):
        raise EvalGateError("metrics must be a list ([[metrics]] in TOML)")
    cfg = _build(Config, raw, "config")
    cfg.metrics = [_build(MetricConfig, m, "metrics entry") for m in metrics]
    return cfg.validate()

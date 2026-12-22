"""Runtime configuration for the CropPulse API.

Every value can be overridden with an environment variable so the demo can be
rehearsed with different illustrative settings without code changes. The sensor
thresholds here are *illustrative software settings* and require local
agronomic validation before any real-world use.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(os.environ.get("CROPPULSE_ROOT", Path(__file__).resolve().parents[2]))


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class RuleSettings:
    humidity_high_pct: float = 85.0
    soil_low_pct: float = 25.0
    consecutive_to_raise: int = 3
    consecutive_to_clear: int = 3


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    db_path: Path
    uploads_dir: Path
    profile: str
    artifacts_dir: Path
    frontend_dist: Path
    sensor_source: str  # "simulated" or "device"
    sim_interval_s: float
    stale_after_s: float
    simulator_enabled: bool
    max_upload_bytes: int
    min_image_side: int
    max_image_side: int
    rules: RuleSettings = field(default_factory=RuleSettings)

    @property
    def demo_tray_dir(self) -> Path:
        return self.artifacts_dir / "demo_tray"


def load_settings() -> Settings:
    root = Path(os.environ.get("CROPPULSE_ROOT", REPO_ROOT)).resolve()
    data_dir = Path(os.environ.get("CROPPULSE_DATA_DIR", root / "data")).resolve()
    profile = os.environ.get("CROPPULSE_PROFILE", "quick")
    if profile not in ("quick", "full"):
        raise ValueError(f"CROPPULSE_PROFILE must be 'quick' or 'full', got {profile!r}")
    sensor_source = os.environ.get("CROPPULSE_SENSOR_SOURCE", "simulated")
    if sensor_source not in ("simulated", "device"):
        raise ValueError("CROPPULSE_SENSOR_SOURCE must be 'simulated' or 'device'")
    return Settings(
        root=root,
        data_dir=data_dir,
        db_path=Path(os.environ.get("CROPPULSE_DB", data_dir / "croppulse.db")),
        uploads_dir=data_dir / "uploads",
        profile=profile,
        artifacts_dir=Path(os.environ.get("CROPPULSE_ARTIFACTS", root / "artifacts" / profile)),
        frontend_dist=root / "frontend" / "dist",
        sensor_source=sensor_source,
        sim_interval_s=_env_float("CROPPULSE_SIM_INTERVAL", 2.0),
        stale_after_s=_env_float("CROPPULSE_STALE_SECONDS", 10.0),
        simulator_enabled=os.environ.get("CROPPULSE_SIMULATOR", "1") != "0",
        max_upload_bytes=_env_int("CROPPULSE_MAX_UPLOAD_MB", 8) * 1024 * 1024,
        min_image_side=_env_int("CROPPULSE_MIN_IMAGE_SIDE", 64),
        max_image_side=_env_int("CROPPULSE_MAX_IMAGE_SIDE", 6000),
        rules=RuleSettings(
            humidity_high_pct=_env_float("CROPPULSE_HUMIDITY_HIGH", 85.0),
            soil_low_pct=_env_float("CROPPULSE_SOIL_LOW", 25.0),
            consecutive_to_raise=_env_int("CROPPULSE_RULE_RAISE_COUNT", 3),
            consecutive_to_clear=_env_int("CROPPULSE_RULE_CLEAR_COUNT", 3),
        ),
    )

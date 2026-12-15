"""Run settings for one audit. Every field has a safe default; anything can be overridden from the CLI,
a JSON file, or the S3 object metadata of the uploaded file (see aws/lambda_handler.py)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Optional

DETECTORS = ('hybrid', 'model', 'statistical')
SENSITIVITIES = ('strict', 'balanced', 'sensitive')
READING_TYPES = ('auto', 'interval', 'cumulative')
DATE_ORDERS = ('auto', 'dmy', 'mdy')
# unit -> (kind, factor to kWh (energy) or kW (power))
UNITS = {'kwh': ('energy', 1.0), 'wh': ('energy', 1e-3), 'mwh': ('energy', 1e3),
         'kw': ('power', 1.0), 'w': ('power', 1e-3), 'mw': ('power', 1e3)}
Z_BY_SENSITIVITY = {'strict': 5.0, 'balanced': 4.0, 'sensitive': 3.0}


class ConfigError(ValueError):
    """A setting has a value the tool cannot use. The message is written for the person who set it."""


@dataclass
class AuditConfig:
    # --- how to read the file
    unit: str = 'kwh'                  # kwh|wh|mwh = energy per interval, kw|w|mw = average power
    reading_type: str = 'auto'         # auto|interval|cumulative (cumulative = meter register that only goes up)
    date_order: str = 'auto'           # auto|dmy|mdy, only used when dates are written like 03/04/2026
    timezone: str = 'Asia/Colombo'     # only used to convert timestamps that carry a UTC offset
    timestamp_col: str = ''            # optional explicit column names
    value_col: str = ''
    building_col: str = ''
    building_name: str = ''            # label for files that hold one building and no building column
    holiday_country: str = ''          # ISO code such as LK; '' = do not use a holiday calendar
    # --- detection
    detector: str = 'hybrid'           # hybrid = model OR strong deviation from the normal pattern
    sensitivity: str = 'balanced'      # strict|balanced|sensitive
    z_threshold: Optional[float] = None   # overrides the value implied by sensitivity
    stat_min_run_h: int = 2            # statistical flags need this many hours in a row ...
    stat_single_hour_z: float = 8.0    # ... unless one hour is at least this extreme
    merge_gap_h: int = 3               # flagged hours separated by <= this many hours form one period
    min_event_h: int = 1
    # --- normal pattern
    level_window_days: int = 28        # slow drift (season, new operating regime) is followed over this window
    band_k: float = 3.0                # width of the "normal range" in robust standard deviations
    min_days: int = 28                 # shorter series cannot give a trustworthy normal pattern
    level_shift_min_pct: float = 25.0  # report a regime change when the normal level moves by this much
    # --- reporting
    tariff_per_kwh: Optional[float] = None
    currency: str = 'LKR'
    weak_alert_max_z: float = 2.0
    weak_alert_ratio_tolerance: float = 0.10
    max_events_detail: int = 10        # detailed cards per building
    max_event_figures: int = 30        # detailed charts in the whole report
    max_buildings_detail: int = 12
    # --- guard rails
    max_rows: int = 6_000_000

    # ------------------------------------------------------------------ helpers
    @property
    def z_effective(self) -> float:
        return float(self.z_threshold) if self.z_threshold is not None else Z_BY_SENSITIVITY[self.sensitivity]

    def validate(self) -> 'AuditConfig':
        for n in ('unit', 'detector', 'sensitivity', 'reading_type', 'date_order'):      # forgive capitals and stray spaces
            setattr(self, n, str(getattr(self, n)).strip().lower())

        def one_of(name, allowed):
            v = getattr(self, name)
            if v not in allowed:
                raise ConfigError(f"'{name}' must be one of {', '.join(allowed)} (got '{v}').")
        for n, allowed in (('detector', DETECTORS), ('sensitivity', SENSITIVITIES),
                           ('reading_type', READING_TYPES), ('date_order', DATE_ORDERS), ('unit', tuple(UNITS))):
            one_of(n, allowed)
        if self.z_threshold is not None and not 1.5 <= self.z_threshold <= 20:
            raise ConfigError("'z_threshold' must be between 1.5 and 20.")
        if not 1.5 <= self.stat_single_hour_z <= 20:
            raise ConfigError("'stat_single_hour_z' must be between 1.5 and 20.")
        for n, lo, hi in (('stat_min_run_h', 1, 48), ('merge_gap_h', 0, 48), ('min_event_h', 1, 48),
                          ('level_window_days', 7, 120), ('min_days', 7, 365), ('max_events_detail', 1, 100),
                          ('max_event_figures', 0, 200), ('max_buildings_detail', 1, 200)):
            v = getattr(self, n)
            if not lo <= v <= hi:
                raise ConfigError(f"'{n}' must be between {lo} and {hi} (got {v}).")
        if not 1.0 <= self.band_k <= 6.0:
            raise ConfigError("'band_k' must be between 1 and 6.")
        if not 0.0 <= self.weak_alert_max_z <= 20.0:
            raise ConfigError("'weak_alert_max_z' must be between 0 and 20.")
        if not 0.0 <= self.weak_alert_ratio_tolerance <= 1.0:
            raise ConfigError("'weak_alert_ratio_tolerance' must be between 0 and 1.")
        if self.tariff_per_kwh is not None and self.tariff_per_kwh < 0:
            raise ConfigError("'tariff_per_kwh' cannot be negative.")
        self.holiday_country = (self.holiday_country or '').strip().upper()
        return self

    @classmethod
    def from_mapping(cls, mapping: Optional[Mapping[str, Any]] = None) -> 'AuditConfig':
        """Build from a dict whose keys may be written 'holiday-country', 'Holiday_Country' or 'holiday_country'
        (S3 metadata keys arrive lower-case with hyphens). Unknown keys are ignored. Values may be strings."""
        known = {f.name: f for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for raw_key, raw_val in (mapping or {}).items():
            key = str(raw_key).strip().lower().replace('-', '_')
            if key not in known or raw_val is None or str(raw_val).strip() == '':
                continue
            default = getattr(cls(), key)
            try:
                if isinstance(default, bool):
                    kwargs[key] = str(raw_val).strip().lower() in ('1', 'true', 'yes', 'y')
                elif isinstance(default, int) and not isinstance(default, bool):
                    kwargs[key] = int(float(raw_val))
                elif isinstance(default, float) or (default is None and key in ('tariff_per_kwh', 'z_threshold')):
                    kwargs[key] = float(raw_val)
                else:
                    kwargs[key] = str(raw_val).strip()
            except (TypeError, ValueError):
                raise ConfigError(f"'{key}' must be a number (got '{raw_val}').") from None
        return cls(**kwargs).validate()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

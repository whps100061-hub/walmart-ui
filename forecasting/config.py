from dataclasses import asdict, dataclass, field, fields
from collections.abc import Mapping
from datetime import date


@dataclass(frozen=True)
class HWConfig:
    period: int = 52
    seasonal: int = 7
    damped: bool = False
    moving_window: int = 12
    stl_trend: int = 79
    trend: str | None = None
    interval_scale: float = 2.0


@dataclass(frozen=True)
class LGBMConfig:
    grid_search: bool = False
    n_estimators: int | None = None
    learning_rate: float = .05
    num_leaves: int = 127
    max_depth: int = 6
    min_child_samples: int = 127
    stopping_rounds: int = 0
    min_delta: float = .5
    quantile_estimators: tuple[int, int, int] = (261, 617, 103)


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 26
    hidden_size: int = 512
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = .003
    num_layers: int = 2
    head_size: int = 32
    device: str = 'auto'
    gpu_microbatch: int = 64


@dataclass(frozen=True)
class TrainingConfig:
    cutoff: str = '2011-11-01'
    hw: HWConfig = field(default_factory=HWConfig)
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    alpha: float = .2

    def validate(self):
        date.fromisoformat(self.cutoff)
        from forecasting.intervals import quantiles
        quantiles(self.alpha)
        if self.hw.period < 2 or self.hw.seasonal < 7 or self.hw.seasonal % 2 != 1 or self.hw.moving_window < 1:
            raise ValueError('STL period 至少 2；平滑視窗須為 ≥7 的奇數；移動均值視窗至少 1。')
        if (self.hw.stl_trend <= self.hw.period or self.hw.stl_trend % 2 != 1
                or self.hw.trend not in (None, 'add') or self.hw.interval_scale <= 0):
            raise ValueError('STL trend 須為大於週期的奇數；趨勢限無／add；區間倍率須大於 0。')
        trees = (self.lgbm.n_estimators,)*3 if self.lgbm.n_estimators is not None else self.lgbm.quantile_estimators
        if not (len(trees) == 3 and all(1 <= n <= 10000 for n in trees) and 0 < self.lgbm.learning_rate <= 1
                and self.lgbm.num_leaves >= 2 and (self.lgbm.max_depth == -1 or self.lgbm.max_depth >= 1)
                and self.lgbm.min_child_samples >= 1 and self.lgbm.stopping_rounds >= 0 and self.lgbm.min_delta >= 0):
            raise ValueError('LightGBM 參數超出有效範圍。')
        if not (1 <= self.lstm.epochs <= 200 and 2 <= self.lstm.lookback <= 104
                and 1 <= self.lstm.hidden_size <= 1024 and self.lstm.batch_size >= 1
                and 1 <= self.lstm.num_layers <= 4 and 1 <= self.lstm.head_size <= 256
                and self.lstm.device in ('auto','cpu','cuda') and 1 <= self.lstm.gpu_microbatch <= 1024
                and 0 < self.lstm.learning_rate <= 1):
            raise ValueError('LSTM 參數超出有效範圍。')

    def to_dict(self):
        return asdict(self)


def normalize_config(value=None):
    """Rebuild stale session objects using today's schema, preserving existing values.

    Do not use isinstance: Streamlit reloads can retain objects of older classes.
    Missing fields receive current defaults; invalid supplied values still fail validation.
    """
    def read(source,name,default):
        return source.get(name,default) if isinstance(source,Mapping) else getattr(source,name,default)

    def rebuild(cls,source):
        default=cls()
        return cls(**{f.name:read(source,f.name,getattr(default,f.name)) for f in fields(cls)})

    default=TrainingConfig()
    hw_source=read(value,'hw',None)
    hw=rebuild(HWConfig,hw_source)
    if read(hw_source,'stl_trend',None) is None and hw.period>=hw.stl_trend:
        hw=HWConfig(**{**asdict(hw),'stl_trend':hw.period+1+(hw.period%2)})
    return TrainingConfig(cutoff=read(value,'cutoff',default.cutoff),hw=hw,
        lgbm=rebuild(LGBMConfig,read(value,'lgbm',None)),
        lstm=rebuild(LSTMConfig,read(value,'lstm',None)),alpha=read(value,'alpha',default.alpha))

from dataclasses import asdict, dataclass, field
from datetime import date


@dataclass(frozen=True)
class HWConfig:
    period: int = 52
    seasonal: int = 7
    damped: bool = False
    moving_window: int = 12


@dataclass(frozen=True)
class LGBMConfig:
    grid_search: bool = True
    n_estimators: int = 5000
    learning_rate: float = .05
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 20
    stopping_rounds: int = 100
    min_delta: float = .5


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 26
    hidden_size: int = 32
    epochs: int = 20
    batch_size: int = 1024
    learning_rate: float = .001


@dataclass(frozen=True)
class TrainingConfig:
    cutoff: str = '2011-11-01'
    hw: HWConfig = field(default_factory=HWConfig)
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)

    def validate(self):
        date.fromisoformat(self.cutoff)
        if self.hw.period < 2 or self.hw.seasonal < 7 or self.hw.seasonal % 2 != 1 or self.hw.moving_window < 1:
            raise ValueError('STL period 至少 2；平滑視窗須為 ≥7 的奇數；移動均值視窗至少 1。')
        if not (1 <= self.lgbm.n_estimators <= 10000 and 0 < self.lgbm.learning_rate <= 1
                and self.lgbm.num_leaves >= 2 and (self.lgbm.max_depth == -1 or self.lgbm.max_depth >= 1)
                and self.lgbm.min_child_samples >= 1 and self.lgbm.stopping_rounds >= 1 and self.lgbm.min_delta >= 0):
            raise ValueError('LightGBM 參數超出有效範圍。')
        if not (1 <= self.lstm.epochs <= 200 and 2 <= self.lstm.lookback <= 104
                and 1 <= self.lstm.hidden_size <= 256 and self.lstm.batch_size >= 1
                and 0 < self.lstm.learning_rate <= 1):
            raise ValueError('LSTM 參數超出有效範圍。')

    def to_dict(self):
        return asdict(self)

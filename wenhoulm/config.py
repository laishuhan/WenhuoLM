"""Model hyper-parameters."""
from dataclasses import dataclass, asdict, field


@dataclass
class GPTConfig:
    vocab_size: int = 0          # filled in from the tokenizer
    block_size: int = 128        # max context length T
    d_model: int = 64            # embedding / residual stream width C
    n_layers: int = 4            # number of decoder blocks
    n_heads: int = 4             # attention heads (d_model must be divisible)
    d_ff: int = 256              # hidden width of the MLP
    dropout: float = 0.0         # reserved; no dropout in the CPU teaching build
    tie_weights: bool = True     # share token embedding and lm_head weights
    seed: int = 1337

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

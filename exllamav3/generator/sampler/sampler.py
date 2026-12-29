from abc import abstractmethod
import torch
from ...tokenizer import Tokenizer

class Sampler:
    # A sampler may mutate state in forward(). Only an explicit False allows
    # speculative calls for positions that the verifier might reject.
    is_stateful = True

    def __init__(self):
        self.reqs_past_ids = False
        self.reqs_torch_seed = False
        self.is_greedy = False

    @abstractmethod
    def forward(
        self,
        logits,
        sequence_ids: torch.Tensor | None = None,
        rand_u32: int | None = None,
        tokenizer: Tokenizer | None = None,
        logit_mask: torch.Tensor | None = None,
        return_state: bool = False
    ):
        pass

import pytest
import torch

from ecg.models.cnn import BeatCNN, parameter_count


@pytest.mark.parametrize(("n_rr", "expected"), [(6, 28_564), (3, 28_516)])
def test_parameter_count_offline_and_causal(n_rr, expected):
    # Offline takes 6 RR inputs, causal 3; the RR layer is the only difference.
    count = parameter_count(BeatCNN(n_rr=n_rr, dropout=0.3))
    print(f"BeatCNN with {n_rr} RR inputs: {count} parameters")
    assert count == expected


def test_output_is_four_logits_per_beat():
    model = BeatCNN(n_rr=3, dropout=0.3).eval()
    logits = model(torch.zeros(5, 1, 252), torch.zeros(5, 3))
    assert logits.shape == (5, 4)

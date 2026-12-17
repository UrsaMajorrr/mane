import mlx.core as mx
import mlx.nn as nn
import pytest

import mane


def test_policy_flatten_unflatten_roundtrip():
    model = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2))
    policy = mane.Policy(model)

    expected_params = (4 * 16 + 16) + (16 * 2 + 2)
    assert policy.num_params == expected_params

    flat = policy.flatten()
    assert flat.shape == (expected_params,)

    x = mx.random.normal((5, 4))
    y_before = model(x)
    policy.load_params(flat)
    y_after = model(x)
    mx.eval(y_before, y_after)
    assert float(mx.max(mx.abs(y_before - y_after)).item()) == pytest.approx(0.0, abs=1e-6)


def test_policy_batched_forward_matches_loop():
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    policy = mane.Policy(model)

    popsize = 6
    params_batch = mx.random.normal((popsize, policy.num_params))
    obs_batch = mx.random.normal((popsize, 3, 4))

    vmapped_out = policy.batched_forward(params_batch, obs_batch)
    mx.eval(vmapped_out)
    assert vmapped_out.shape == (popsize, 3, 2)

    for i in range(popsize):
        policy.load_params(params_batch[i])
        expected_i = model(obs_batch[i])
        mx.eval(expected_i)
        diff = float(mx.max(mx.abs(vmapped_out[i] - expected_i)).item())
        assert diff == pytest.approx(0.0, abs=1e-5)

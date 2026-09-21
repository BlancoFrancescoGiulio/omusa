import runpy
from pathlib import Path
import numpy as np
import torch
import pytest
from omusa.categorical import CategoricalActorCritic, ppo_update

FIXTURE = runpy.run_path(str(Path(__file__).with_name("test_quantum_parallelism.py")))


def test_categorical_action_is_executed_without_rank_fallback():
    env = FIXTURE["_minimal_environment"](10, [4, 4])
    env.num_qcores = 2
    env.effective_capacities = [10, 10]
    env.qcore_busy_until = [0.0, 0.0]
    env.qcore_retained = [{}, {}]

    class Policy:
        def select_core(self, env, index, reservations, earliest, starts):
            return 1

    env.categorical_core_policy = Policy()
    env.step(np.array([[0, 1, 0], [1, 1, 0]], float))
    assert [sj.qcore_id for sj in env.old_rq] == [1, 1]


def test_categorical_action_rejects_invalid_core():
    env = FIXTURE["_minimal_environment"](10, [4, 4])

    class Policy:
        def select_core(self, *args):
            return 9

    env.categorical_core_policy = Policy()
    with pytest.raises(ValueError, match="infeasible"):
        env.step(np.array([[0, 1], [1, 1]], float))


def test_categorical_mask_and_policy_gradient():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    model = CategoricalActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    x = torch.randn(128, 9, 20)
    mask = torch.ones(128, 9, dtype=torch.bool)
    mask[:, 8] = False
    with torch.no_grad():
        dist, value = model(x, mask)
        a = dist.sample()
        lp = dist.log_prob(a)
    assert not (a == 8).any()
    records = [
        dict(
            x=x[i].numpy(),
            mask=mask[i].numpy(),
            action=a[i].item(),
            logp=lp[i].item(),
            value=value[i].item(),
            **{"return": float(x[i, a[i], 0])},
        )
        for i in range(128)
    ]
    before = model.actor[0].weight.detach().clone()
    logs = ppo_update(model, optimizer, records)
    assert logs["actor_gradient_norm"] > 0
    assert not torch.equal(before, model.actor[0].weight)


def test_priority_filters_future_candidates_and_updates_both_heads():
    from omusa.categorical import CorePolicy

    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = CategoricalActorCritic(learn_priority=True)
    policy = CorePolicy(model, stochastic=True)
    env = FIXTURE["_minimal_environment"](10, [4, 4])
    env._job_stats[1] = {"ideal_latency": 10}
    env.rq[0].arrival_time = 1000
    assert policy.select_subjob(env, 0) == 1
    assert policy.records[0]["kind"] == "priority"
    records = []
    for kind in ["core", "priority"]:
        for i in range(64):
            x = torch.randn(2 + i % 5, 20)
            mask = torch.ones(len(x), dtype=torch.bool)
            with torch.no_grad():
                dist, value = model(x, mask, kind=kind)
                action = dist.sample()
            records.append(
                dict(
                    x=x.numpy(),
                    mask=mask.numpy(),
                    action=action.item(),
                    logp=dist.log_prob(action).item(),
                    value=value.item(),
                    kind=kind,
                    **{"return": float(x[action, 0])},
                )
            )
    before = model.priority[0].weight.detach().clone()
    result = ppo_update(model, torch.optim.Adam(model.parameters(), lr=0.003), records)
    assert result["actor_gradient_norm"] > 0
    assert result["priority_actor_gradient_norm"] > 0
    assert not torch.equal(before, model.priority[0].weight)


def test_padding_does_not_change_policy_or_value():
    torch.manual_seed(8)
    model = CategoricalActorCritic(learn_priority=True)
    x = torch.randn(3, 20)
    padded = torch.cat([x, torch.full((7, 20), 999.0)])
    for kind in ["core", "priority"]:
        d1, v1 = model(x, torch.ones(3, dtype=torch.bool), kind)
        d2, v2 = model(padded, torch.arange(10) < 3, kind)
        assert torch.allclose(d1.probs, d2.probs[:3])
        assert torch.allclose(v1, v2)


def test_date_policy_uses_feedforward_networks():
    """The published policy must not depend on recurrent hidden state."""
    from torch import nn
    from omusa.categorical import CategoricalActorCritic

    for joint in (False, True):
        model = CategoricalActorCritic(learn_priority=joint)
        assert not any(isinstance(layer, nn.RNNBase) for layer in model.modules())
        assert sum(isinstance(layer, nn.Linear) for layer in model.actor) == 3
        if joint:
            assert sum(isinstance(layer, nn.Linear) for layer in model.priority) == 3

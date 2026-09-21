"""Sequential categorical core policy and clipped on-policy actor/critic update.

Core IDs are categorical. Shared per-core weights avoid learning an arbitrary
numeric ordering of core IDs. Features describe physical time/capacity and DAG
state; there are no locality, core-count, demonstration or imitation losses.
The EDF ordering is held fixed so this experiment isolates core placement.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

FEATURE_SIZE = 20


def core_features(env, index, reservations, earliest, starts):
    sj = env.rq[index]
    period = max(float(env.scheduling_period), 1.0)
    stats = env._job_stats[sj.job_instance_id]
    remaining = [
        s
        for s in env.rq
        if s.job_instance_id == sj.job_instance_id and s.qcore_id is None
    ]
    parents = []
    for d in sj.dependencies:
        p = env.rq[d]
        if p.qcore_id is not None:
            parents.append(
                (
                    p.qcore_id,
                    p.finish_time,
                    len(p.transferred_qubits_out.get(index, []))
                    or p.shared_qubits_out.get(index, 1),
                )
            )
    for key, core, qubits in env._orphan_retentions.get(
        (sj.job_instance_id, sj.subjob_id), []
    ):
        parents.append((core, earliest, len(qubits)))
    feats = []
    for core, start in enumerate(starts):
        capacity = env.effective_capacities[core]
        active = set()
        own = set()
        end = earliest
        for r in reservations[core]:
            if r["end"] > earliest:
                if r["start"] <= earliest:
                    active.update(r["qubits"])
                own.update(q for q in r["qubits"] if q[0] == sj.job_instance_id)
                if np.isfinite(r["end"]):
                    end = max(end, r["end"])
        comm = 0.0
        remote = 0.0
        shared = 0
        for src, finish, width in parents:
            hops = env.mesh.hop_count(src, core) if env.mesh else int(src != core)
            comm = max(
                comm, max(0.0, finish + width * hops * env.teledata_cost - earliest)
            )
            remote += width * hops
            shared += width if src == core else 0
        feats.append(
            [
                (start - earliest) / period if start is not None else 10.0,
                comm / period,
                len(active) / capacity,
                len(own) / capacity,
                (end - earliest) / period,
                capacity / 32.0,
                sj.estimated_exec_time / period,
                sj.num_qubits_used / 32.0,
                (sj.absolute_deadline - earliest) / period,
                (earliest - sj.arrival_time) / period,
                stats["ideal_latency"] / period,
                sum(s.estimated_exec_time for s in remaining) / period,
                len(remaining) / 40.0,
                len(parents) / 10.0,
                shared / 32.0,
                remote / 32.0,
                sj.comm_edges_out / 32.0,
                env.teledata_cost / period,
                len(env.rq) / 200.0,
                len(env.mesh.neighbors(core)) / 4.0 if env.mesh else 1.0,
            ]
        )
    # Signed logarithms retain information over the full timing range.
    x = np.asarray(feats, dtype=np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


class CategoricalActorCritic(nn.Module):
    def __init__(self, hidden=64, learn_priority=False):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(FEATURE_SIZE, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(2 * FEATURE_SIZE, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.learn_priority = learn_priority
        if learn_priority:
            self.priority = nn.Sequential(
                nn.Linear(FEATURE_SIZE, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )
            nn.init.orthogonal_(self.priority[-1].weight, gain=0.01)
            nn.init.zeros_(self.priority[-1].bias)

    def forward(self, x, mask, kind="core"):
        head = self.actor if kind == "core" else self.priority
        logits = head(x).squeeze(-1).masked_fill(~mask, -1e9)
        value = self.critic(
            torch.cat(
                (
                    (x * mask.unsqueeze(-1)).sum(-2)
                    / mask.sum(-1, keepdim=True).clamp_min(1),
                    x.masked_fill(~mask.unsqueeze(-1), -1e9).amax(-2),
                ),
                dim=-1,
            )
        ).squeeze(-1)
        return Categorical(logits=logits), value


class CorePolicy:
    def __init__(self, model, stochastic=False):
        self.model = model
        self.stochastic = stochastic
        self.records = []

    def select_subjob(self, env, window_start):
        indices = []
        features = []
        for index in sorted(env.imminents):
            sj = env.rq[index]
            earliest = max(
                window_start,
                sj.arrival_time,
                max(
                    (
                        env.rq[d].finish_time
                        for d in sj.dependencies
                        if env.rq[d].finish_time is not None
                    ),
                    default=window_start,
                ),
            )
            if earliest > env.current_time:
                continue
            stats = env._job_stats[sj.job_instance_id]
            remaining = [
                s
                for s in env.rq
                if s.job_instance_id == sj.job_instance_id and s.qcore_id is None
            ]
            period = env.scheduling_period
            feature = np.zeros(FEATURE_SIZE, dtype=np.float32)
            feature[[0, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18]] = [
                (earliest - window_start) / period,
                sj.estimated_exec_time / period,
                sj.num_qubits_used / 32.0,
                (sj.absolute_deadline - earliest) / period,
                (earliest - sj.arrival_time) / period,
                stats["ideal_latency"] / period,
                sum(s.estimated_exec_time for s in remaining) / period,
                len(remaining) / 40.0,
                len(sj.dependencies) / 10.0,
                sj.comm_edges_out / 32.0,
                env.teledata_cost / period,
                len(env.rq) / 200.0,
            ]
            features.append(np.sign(feature) * np.log1p(np.abs(feature)))
            indices.append(index)
        if not indices:
            return None
        x = np.stack(features)
        mask = np.ones(len(indices), dtype=bool)
        with torch.no_grad():
            dist, value = self.model(
                torch.from_numpy(x), torch.from_numpy(mask), kind="priority"
            )
            action = dist.sample() if self.stochastic else dist.logits.argmax()
        index = indices[action.item()]
        self.records.append(
            dict(
                x=x,
                mask=mask,
                action=action.item(),
                logp=dist.log_prob(action).item(),
                value=value.item(),
                job=env.rq[index].job_instance_id,
                subjob=env.rq[index].subjob_id,
                time=env.current_time,
                kind="priority",
            )
        )
        return index

    def select_core(self, env, index, reservations, earliest, starts):
        mask = np.array([s is not None for s in starts])
        if not mask.any():
            return None
        x = core_features(env, index, reservations, earliest, starts)
        with torch.no_grad():
            dist, value = self.model(torch.from_numpy(x), torch.from_numpy(mask))
            action = dist.sample() if self.stochastic else dist.logits.argmax()
        self.records.append(
            dict(
                x=x,
                mask=mask,
                action=action.item(),
                logp=dist.log_prob(action).item(),
                value=value.item(),
                job=env.rq[index].job_instance_id,
                subjob=env.rq[index].subjob_id,
                time=env.current_time,
            )
        )
        return action.item()


def ppo_update(model, optimizer, records, epochs=4, batch_size=512, entropy=0.01):
    if model.learn_priority:
        core_records = [r for r in records if r.get("kind", "core") == "core"]
        priority_records = [r for r in records if r.get("kind") == "priority"]
        core = _ppo_update(
            model, optimizer, core_records, epochs, batch_size, entropy, "core"
        )
        priority = _ppo_update(
            model, optimizer, priority_records, epochs, batch_size, entropy, "priority"
        )
        return {**core, **{"priority_" + k: v for k, v in priority.items()}}
    return _ppo_update(model, optimizer, records, epochs, batch_size, entropy, "core")


def _ppo_update(model, optimizer, records, epochs, batch_size, entropy, kind):
    from torch.nn.utils.rnn import pad_sequence

    x = pad_sequence([torch.from_numpy(r["x"]) for r in records], batch_first=True)
    mask = pad_sequence(
        [torch.from_numpy(r["mask"]) for r in records], batch_first=True
    )
    action = torch.tensor([r["action"] for r in records])
    old = torch.tensor([r["logp"] for r in records])
    target = torch.tensor([r["return"] for r in records], dtype=torch.float32)
    advantage = (
        torch.tensor([r["advantage"] for r in records])
        if "advantage" in records[0]
        else target - torch.tensor([r["value"] for r in records])
    )
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    logs = []
    for _ in range(epochs):
        for ids in torch.randperm(len(records)).split(batch_size):
            dist, value = model(x[ids], mask[ids], kind=kind)
            ratio = (dist.log_prob(action[ids]) - old[ids]).exp()
            actor_loss = -torch.minimum(
                ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
            ).mean()
            critic_loss = (value - target[ids]).square().mean()
            ent = dist.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - entropy * ent
            optimizer.zero_grad()
            loss.backward()
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    (model.actor if kind == "core" else model.priority).parameters(),
                    1.0,
                )
            )
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
            optimizer.step()
            logs.append([actor_loss.item(), critic_loss.item(), grad, ent.item()])
    return dict(
        zip(
            ("actor_loss", "critic_loss", "actor_gradient_norm", "entropy"),
            np.mean(logs, axis=0).tolist(),
        )
    )

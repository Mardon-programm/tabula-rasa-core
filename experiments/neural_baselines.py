"""
Neural-Symbolic Baselines for TR-Core (requires PyTorch).

Implements hybrid models that combine neural perception with symbolic reasoning:
  - Graph Neural Network (GNN) over attribute co-occurrence graphs
  - Differentiable ILP (∂ILP) — soft rule learning via gradient descent
  - Neural Theorem Prover (NTP) — soft unification + attention

These are run separately from the main experiment pipeline (which is numpy-only)
because they require PyTorch.

Usage:
  python -m experiments.neural_baselines --phase 4 --seeds 1-5
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from environment.attribute_tasks_v4 import (
    AttributeTaskGeneratorV4,
    ATTRIBUTE_DOMAINS_V4,
    V4_ATTRIBUTES,
    ACTIONS_V4,
    oracle_action_v4,
    is_success_v4,
    ContextV4,
)


# ---------------------------------------------------------------------------
# Graph Neural Network Baseline
# ---------------------------------------------------------------------------


class GNNBaseline:
    """
    Graph Neural Network over attribute co-occurrence graphs.

    Each context is encoded as a graph where:
      - Nodes = attribute values (one-hot)
      - Edges = co-occurrence (all pairs of attributes)
    Message passing aggregates neighbor features, then readout predicts
    P(success | context, action).

    Architecture:
      - Node embedding: one-hot → d-dim
      - 2 layers of message passing (mean aggregation)
      - Readout: global mean pool → MLP → action logits
    """

    name = "ValueGNN"

    def __init__(
        self,
        *,
        seed: int = 0,
        hidden_dim: int = 64,
        num_layers: int = 2,
        epochs: int = 200,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device)
        self.torch_seed = torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        # Attribute schema
        self.attributes = list(V4_ATTRIBUTES)
        self.domains = ATTRIBUTE_DOMAINS_V4
        self.actions = ACTIONS_V4
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}

        # Build adjacency (complete graph over attributes)
        self.num_attrs = len(self.attributes)
        self.adj = torch.ones(self.num_attrs, self.num_attrs) - torch.eye(self.num_attrs)

        # Model
        self.model = self._build_model()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _build_model(self) -> nn.Module:
        class GNNModel(nn.Module):
            def __init__(self, num_attrs, attr_dims, hidden_dim, num_layers, num_actions):
                super().__init__()
                self.num_attrs = num_attrs
                self.attr_dims = attr_dims
                self.hidden_dim = hidden_dim

                # Node embeddings (per attribute)
                self.node_embeds = nn.ModuleList([
                    nn.Embedding(dim, hidden_dim) for dim in attr_dims
                ])

                # Message passing layers
                self.mp_layers = nn.ModuleList([
                    nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
                ])

                # Readout
                self.readout = nn.Sequential(
                    nn.Linear(hidden_dim * num_attrs, hidden_dim * 2),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim * 2, num_actions),
                )

            def forward(self, attr_indices: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
                # attr_indices: [B, num_attrs] - index of value for each attribute
                B = attr_indices.size(0)

                # Node embeddings: [B, num_attrs, hidden_dim]
                node_feats = torch.stack([
                    self.node_embeds[i](attr_indices[:, i]) for i in range(self.num_attrs)
                ], dim=1)

                # Message passing
                for mp in self.mp_layers:
                    # Aggregate neighbors: [B, num_attrs, hidden_dim]
                    agg = torch.einsum("ij,bjd->bid", adj, node_feats) / (self.num_attrs - 1)
                    node_feats = F.relu(mp(agg) + node_feats)  # residual

                # Readout: flatten + MLP
                flat = node_feats.reshape(B, -1)
                logits = self.readout(flat)
                return logits

        attr_dims = [len(self.domains[a]) for a in self.attributes]
        return GNNModel(
            num_attrs=self.num_attrs,
            attr_dims=attr_dims,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_actions=len(self.actions),
        ).to(self.device)

    def _encode_context(self, ctx: dict) -> torch.Tensor:
        """Encode context dict to attribute index tensor."""
        indices = []
        for attr in self.attributes:
            val = ctx.get(attr, self.domains[attr][0])
            idx = self.domains[attr].index(val) if val in self.domains[attr] else 0
            indices.append(idx)
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def fit(self, trials: list) -> None:
        self.model.train()
        # Build dataset
        contexts = [t[0] for t in trials]
        actions = [t[1] for t in trials]
        labels = [1.0 if t[2] else 0.0 for t in trials]

        # Convert to tensors
        attr_indices = torch.stack([self._encode_context(c) for c in contexts])  # [N, num_attrs]
        action_indices = torch.tensor([self.action_to_idx[a] for a in actions], dtype=torch.long)
        y = torch.tensor(labels, dtype=torch.float32)

        dataset = torch.utils.data.TensorDataset(attr_indices, action_indices, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_attr, batch_action, batch_y in loader:
                batch_attr = batch_attr.to(self.device)
                batch_action = batch_action.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_attr, self.adj.to(self.device))  # [B, num_actions]
                # Get logit for the chosen action
                chosen_logits = logits.gather(1, batch_action.unsqueeze(1)).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(chosen_logits, batch_y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            if epoch % 50 == 0:
                print(f"  [GNN] Epoch {epoch}: loss={total_loss/len(loader):.4f}")

    def predict(self, context: dict) -> str:
        self.model.eval()
        with torch.no_grad():
            attr_idx = self._encode_context(context).unsqueeze(0)
            logits = self.model(attr_idx, self.adj.to(self.device))  # [1, num_actions]
            scores = logits.squeeze(0).cpu().numpy()
        return self.actions[int(np.argmax(scores))]


# ---------------------------------------------------------------------------
# Differentiable ILP (∂ILP) Baseline
# ---------------------------------------------------------------------------


class DifferentiableILPBaseline:
    """
    Differentiable Inductive Logic Programming (∂ILP).

    Learns soft rules via gradient descent. Each rule is a weighted
    combination of attribute-value conjunctions, with weights learned
    through backpropagation.

    Architecture:
      - Rule templates: conjunctions of up to K literals
      - Soft weights: sigmoid-activated (differentiable)
      - Forward: weighted sum of rule activations
      - Loss: binary cross-entropy on success
    """

    name = "ValueDiffILP"

    def __init__(
        self,
        *,
        seed: int = 0,
        max_arity: int = 3,
        num_rules: int = 50,
        epochs: int = 300,
        lr: float = 1e-2,
        device: str = "cpu",
    ) -> None:
        self.seed = seed
        self.max_arity = max_arity
        self.num_rules = num_rules
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device)
        torch.manual_seed(seed)

        self.attributes = list(V4_ATTRIBUTES)
        self.domains = ATTRIBUTE_DOMAINS_V4
        self.actions = ACTIONS_V4
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}

        # Generate all possible 1-literal and 2-literal conjunctions as rule templates
        self.templates = self._generate_templates()
        self.num_templates = len(self.templates)

        # Model: soft weights over templates
        self.weights = nn.Parameter(torch.randn(self.num_templates, len(self.actions)) * 0.01)
        self.bias = nn.Parameter(torch.zeros(len(self.actions)))
        self.optimizer = torch.optim.Adam([self.weights, self.bias], lr=lr)

    def _generate_templates(self) -> list:
        """Generate rule templates (conjunctions of literals)."""
        templates = []
        # 1-literal
        for attr in self.attributes:
            for val in self.domains[attr]:
                templates.append([(attr, val)])
        # 2-literal
        for i, a1 in enumerate(self.attributes):
            for a2 in self.attributes[i + 1:]:
                for v1 in self.domains[a1]:
                    for v2 in self.domains[a2]:
                        templates.append([(a1, v1), (a2, v2)])
        return templates

    def _match_template(self, ctx: dict, template: list) -> bool:
        """Check if context matches a template (all literals)."""
        return all(ctx.get(attr) == val for attr, val in template)

    def fit(self, trials: list) -> None:
        # Build feature matrix: [N, num_templates] (binary match)
        N = len(trials)
        X = torch.zeros(N, self.num_templates, device=self.device)
        for i, (ctx, action, success) in enumerate(trials):
            for j, template in enumerate(self.templates):
                if self._match_template(ctx, template):
                    X[i, j] = 1.0

        y_action = torch.tensor([self.action_to_idx[t[1]] for t in trials], dtype=torch.long, device=self.device)
        y_success = torch.tensor([1.0 if t[2] else 0.0 for t in trials], dtype=torch.float32, device=self.device)

        for epoch in range(self.epochs):
            self.optimizer.zero_grad()

            # Soft rule weights: [num_templates, num_actions]
            w = torch.sigmoid(self.weights)  # [T, A]

            # Rule activations: [N, T] (which templates match)
            # Weighted by action: [N, A] (sum over matching templates)
            rule_scores = X @ w  # [N, A]
            logits = rule_scores + self.bias  # [N, A]

            # Get logit for chosen action
            chosen_logits = logits.gather(1, y_action.unsqueeze(1)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(chosen_logits, y_success)

            # L1 regularization on weights (sparsity)
            loss += 0.01 * self.weights.abs().mean()

            loss.backward(retain_graph=True)
            self.optimizer.step()

            if epoch % 100 == 0:
                print(f"  [DiffILP] Epoch {epoch}: loss={loss.item():.4f}")

    def predict(self, context: dict) -> str:
        self.weights.requires_grad_(False)
        with torch.no_grad():
            x = torch.zeros(1, self.num_templates, device=self.device)
            for j, template in enumerate(self.templates):
                if self._match_template(context, template):
                    x[0, j] = 1.0
            w = torch.sigmoid(self.weights)
            rule_scores = x @ w  # [1, A]
            logits = rule_scores + self.bias
            scores = logits.squeeze(0).cpu().numpy()
        self.weights.requires_grad_(True)
        return self.actions[int(np.argmax(scores))]


# ---------------------------------------------------------------------------
# Neural Theorem Prover (NTP) Baseline
# ---------------------------------------------------------------------------


class NTPBaseline:
    """
    Neural Theorem Prover (Rocktäschel & Riedel, 2017).

    Uses soft unification and attention to prove goals from facts.
    In our setting: facts = (context, action, success) triples,
    goal = (context, ?action) → predict action.

    Simplified NTP: attention over training facts, weighted by similarity.
    """

    name = "ValueNTP"

    def __init__(
        self,
        *,
        seed: int = 0,
        hidden_dim: int = 64,
        epochs: int = 200,
        lr: float = 1e-3,
        temperature: float = 0.1,
        device: str = "cpu",
    ) -> None:
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.temperature = temperature
        self.device = torch.device(device)
        torch.manual_seed(seed)

        self.attributes = list(V4_ATTRIBUTES)
        self.domains = ATTRIBUTE_DOMAINS_V4
        self.actions = ACTIONS_V4
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}

        # Encoder: context → embedding
        self.encoder = self._build_encoder()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(self.actions)),
        )
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.attention.parameters()) + list(self.classifier.parameters()),
            lr=lr,
        )

        self.facts = None  # stored training facts

    def _build_encoder(self) -> nn.Module:
        """Encode context as a vector."""
        attr_dims = [len(self.domains[a]) for a in self.attributes]
        total_dim = sum(attr_dims)

        return nn.Sequential(
            nn.Linear(total_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )

    def _encode_context(self, ctx: dict) -> torch.Tensor:
        """One-hot encode context to vector."""
        vec = []
        for attr in self.attributes:
            val = ctx.get(attr, self.domains[attr][0])
            idx = self.domains[attr].index(val) if val in self.domains[attr] else 0
            one_hot = [0.0] * len(self.domains[attr])
            one_hot[idx] = 1.0
            vec.extend(one_hot)
        return torch.tensor(vec, dtype=torch.float32, device=self.device)

    def fit(self, trials: list) -> None:
        # Store facts
        self.facts = []
        for ctx, action, success in trials:
            if success:
                self.facts.append((ctx, action))

        # Encode all facts
        with torch.no_grad():
            fact_embeddings = torch.stack([
                self.encoder(self._encode_context(ctx)) for ctx, _ in self.facts
            ]) if self.facts else torch.zeros(0, self.hidden_dim, device=self.device)

        # Training: predict action from context using attention over facts
        contexts = [t[0] for t in trials]
        actions = [t[1] for t in trials]
        labels = [1.0 if t[2] else 0.0 for t in trials]

        X = torch.stack([self._encode_context(c) for c in contexts])
        y_action = torch.tensor([self.action_to_idx[a] for a in actions], dtype=torch.long)
        y_success = torch.tensor(labels, dtype=torch.float32)

        dataset = torch.utils.data.TensorDataset(X, y_action, y_success)
        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_X, batch_y_action, batch_y_success in loader:
                batch_X = batch_X.to(self.device)
                batch_y_action = batch_y_action.to(self.device)
                batch_y_success = batch_y_success.to(self.device)

                self.optimizer.zero_grad()

                # Encode query
                query_emb = self.encoder(batch_X)  # [B, D]

                # Attention over facts (if any)
                if len(self.facts) > 0:
                    fact_emb = fact_embeddings.to(self.device)  # [F, D]
                    # Soft unification: attention weights
                    attn_weights = torch.softmax(
                        (query_emb @ fact_emb.T) / self.temperature, dim=-1
                    )  # [B, F]
                    # Weighted sum of fact embeddings
                    attended = attn_weights @ fact_emb  # [B, D]
                    combined = query_emb + attended
                else:
                    combined = query_emb

                logits = self.classifier(combined)  # [B, num_actions]
                chosen_logits = logits.gather(1, batch_y_action.unsqueeze(1)).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(chosen_logits, batch_y_success)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            if epoch % 50 == 0:
                print(f"  [NTP] Epoch {epoch}: loss={total_loss/len(loader):.4f}")

    def predict(self, context: dict) -> str:
        self.encoder.eval()
        self.classifier.eval()
        with torch.no_grad():
            query_emb = self.encoder(self._encode_context(context).unsqueeze(0))
            if self.facts and len(self.facts) > 0:
                fact_emb = torch.stack([
                    self.encoder(self._encode_context(ctx)) for ctx, _ in self.facts
                ])
                attn_weights = torch.softmax(
                    (query_emb @ fact_emb.T) / self.temperature, dim=-1
                )
                attended = attn_weights @ fact_emb
                combined = query_emb + attended
            else:
                combined = query_emb
            logits = self.classifier(combined)
            scores = logits.squeeze(0).cpu().numpy()
        return self.actions[int(np.argmax(scores))]


# ---------------------------------------------------------------------------
# Evaluation harness for neural baselines
# ---------------------------------------------------------------------------


def run_neural_benchmark(
    phase: int = 4,
    seeds: list = None,
    device: str = "cpu",
) -> dict:
    """Run neural-symbolic baselines on Phase 3 or 4."""
    if seeds is None:
        seeds = [42, 123, 456]

    if phase == 4:
        from environment.attribute_tasks_v4 import (
            AttributeTaskGeneratorV4,
            ATTRIBUTE_DOMAINS_V4,
            V4_ATTRIBUTES,
            ACTIONS_V4,
            oracle_action_v4,
            is_success_v4,
        )
        gen_cls = AttributeTaskGeneratorV4
        domains = ATTRIBUTE_DOMAINS_V4
        attrs = list(V4_ATTRIBUTES)
        actions = ACTIONS_V4
        oracle = oracle_action_v4
        success_fn = is_success_v4
    else:
        from environment.attribute_tasks_v3 import (
            AttributeTaskGeneratorV3,
            ATTRIBUTE_DOMAINS_V3,
            V3_ATTRIBUTES,
            ACTIONS_V3,
            oracle_action_v3,
            is_success_v3,
        )
        gen_cls = AttributeTaskGeneratorV3
        domains = ATTRIBUTE_DOMAINS_V3
        attrs = list(V3_ATTRIBUTES)
        actions = ACTIONS_V3
        oracle = oracle_action_v3
        success_fn = is_success_v3

    results = {}
    models = {
        "GNN": lambda seed: GNNBaseline(seed=seed, device=device),
        "DiffILP": lambda seed: DifferentiableILPBaseline(seed=seed, device=device),
        "NTP": lambda seed: NTPBaseline(seed=seed, device=device),
    }

    for model_name, model_factory in models.items():
        print(f"\n=== {model_name} ===")
        model_results = []
        for seed in seeds:
            print(f"  Seed {seed}...")
            if phase == 4:
                gen = gen_cls(seed=seed)
                sets = gen.generate()
                train = sets.train
                test_heldout = sets.test_heldout
            else:
                gen = gen_cls(seed=seed, train_size=500, known_size=100, t1_size=50, t2_size=50, t3_size=50)
                sets = gen.generate()
                train = sets.train
                test_heldout = sets.t1 + sets.t2 + sets.t3

            # Build experience
            rng = random.Random(seed)
            experience = []
            for ctx in train:
                action = rng.choice(actions)
                experience.append((ctx, action, success_fn(ctx, action)))

            # Train model
            model = model_factory(seed)
            model.fit(experience)

            # Evaluate on held-out
            correct = 0
            for ctx in test_heldout:
                pred = model.predict(ctx)
                if success_fn(ctx, pred):
                    correct += 1
            acc = correct / len(test_heldout)

            model_results.append({"seed": seed, "heldout_acc": acc})
            print(f"    Held-out acc: {acc:.4f}")

        results[model_name] = {
            "seeds": model_results,
            "mean_acc": np.mean([r["heldout_acc"] for r in model_results]),
            "std_acc": np.std([r["heldout_acc"] for r in model_results]),
        }

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Neural-Symbolic Baselines for TR-Core")
    parser.add_argument("--phase", type=int, default=4, choices=[3, 4])
    parser.add_argument("--seeds", type=str, default="42,123,456")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    results = run_neural_benchmark(phase=args.phase, seeds=seeds, device=args.device)

    print("\n=== Summary ===")
    for name, res in results.items():
        print(f"  {name}: {res['mean_acc']:.4f} ± {res['std_acc']:.4f}")

    if args.output:
        import json
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {args.output}")
"""Exact four-qubit density matrices using the frozen circuit gate order."""

import math

import torch

from .neural_fusion import apply_gate, rotation


def conjugate(density, gate, qubit):
    """Apply a local unitary on both sides of each four-qubit density matrix."""
    batch = len(density)
    repeated = gate.expand(batch, -1, -1).repeat_interleave(16, dim=0)
    left = apply_gate(density.mT.reshape(-1, 16), repeated, qubit).reshape(batch, 16, 16).mT
    return apply_gate(left.reshape(-1, 16), repeated.conj(), qubit).reshape(batch, 16, 16)


def depolarize(density, qubit, rate):
    """Mix the identity, X, Y and Z actions on one qubit at the specified error rate."""
    bits = torch.arange(16, device=density.device)
    flip = bits ^ (1 << (3 - qubit))
    z = 1 - 2 * ((bits >> (3 - qubit)) & 1)
    sign = z[:, None] * z[None, :]
    flipped = density[:, flip][:, :, flip]
    return (1 - rate) * density + (rate / 3) * (flipped + sign * (density + flipped))


def noisy_quantum_features(model, features, rate):
    """Apply the Pauli-mixture channel after each rotation and on each CNOT leg."""
    if model.kind != "vqc" or not 0 <= rate <= 1:
        raise ValueError("expected a VQC and a valid Pauli error probability")
    density = torch.zeros((len(features), 16, 16), dtype=torch.complex128, device=features.device)
    density[:, 0, 0] = 1

    def rotate(density, axis, angles, qubit):
        return depolarize(conjugate(density, rotation(axis, angles), qubit), qubit, rate)

    config = model.config
    for block in range(config["depth"]):
        if block == 0 or config["reupload"]:
            for qubit in range(4):
                density = rotate(density, "y", math.pi / 4 + math.pi / 2 * features[:, qubit], qubit)
                density = rotate(density, "z", math.pi * features[:, qubit + 4], qubit)
        for qubit in range(4):
            for axis, angle in zip(("x", "z", "y"), model.angles[block, qubit]):
                density = rotate(density, axis, angle.reshape(1), qubit)
        edges = [(0, 1), (1, 2), (2, 3)]
        if config["layout"] == "ring":
            edges.append((3, 0))
        if config["layout"] != "none":
            for control, target in edges:
                permutation = getattr(model, f"cnot_{control}_{target}")
                density = density[:, permutation][:, :, permutation]
                density = depolarize(depolarize(density, control, rate), target, rate)
    return density.diagonal(dim1=-2, dim2=-1).real @ model.z_signs.T

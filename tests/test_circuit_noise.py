import pytest

torch = pytest.importorskip("torch")

from src.thesis_experiments.circuit_noise import depolarize, noisy_quantum_features
from src.thesis_experiments.neural_fusion import NeuralFusion


def test_channel_matches_dense_pauli_mixture():
    generator = torch.Generator().manual_seed(11)
    state = torch.randn(16, generator=generator, dtype=torch.complex128)
    state /= state.norm()
    density = state[:, None] @ state.conj()[None, :]
    identity = torch.eye(2, dtype=density.dtype)
    paulis = [torch.tensor(entries, dtype=density.dtype) for entries in
              ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    for qubit in range(4):
        expected = 0.99 * density
        for pauli in paulis:
            gate = torch.ones((1, 1), dtype=density.dtype)
            for wire in range(4):
                gate = torch.kron(gate, pauli if wire == qubit else identity)
            expected += (0.01 / 3) * (gate @ density @ gate.mH)
        torch.testing.assert_close(depolarize(density[None], qubit, 0.01)[0], expected,
                                   atol=1e-14, rtol=0)


@pytest.mark.parametrize("layout,reupload", [("ring", True), ("chain", True), ("none", False)])
def test_zero_noise_preserves_statevector_expectations(layout, reupload):
    model = NeuralFusion("vqc", depth=4, layout=layout, reupload=reupload)
    features = torch.rand((5, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        torch.testing.assert_close(noisy_quantum_features(model, features, 0),
                                   model.quantum_features(features), atol=1e-12, rtol=0)

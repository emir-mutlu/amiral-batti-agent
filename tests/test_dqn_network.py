"""Q-network board sizes, layer layout, and input contract."""

import pytest

from amiral_batti.config import CONFIGS
from amiral_batti.observation import Observation

torch = pytest.importorskip("torch")

from amiral_batti.rl.encoder import encode_observation  # noqa: E402
from amiral_batti.rl.network import QNetwork, count_parameters  # noqa: E402


@pytest.mark.parametrize(("name", "input_dim", "num_actions"), [
    ("6x6", 150, 36), ("8x8", 264, 64), ("10x10", 410, 100),
])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_network_matches_encoded_board_shapes(name, input_dim, num_actions, batch_size):
    config = CONFIGS[name]
    state, mask = encode_observation(Observation(config.size, config.ship_lengths))
    assert state.shape == (input_dim,)
    assert mask.shape == (num_actions,) == (config.num_cells,)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(10)
        network = QNetwork(input_dim, num_actions)

    q_values = network(state.repeat(batch_size, 1))
    assert q_values.shape == (batch_size, num_actions)
    assert q_values.dtype == torch.float32
    assert q_values.device == state.device == next(network.parameters()).device
    assert torch.isfinite(q_values).all().item()


def test_two_relu_layers_and_linear_output():
    network = QNetwork(150, 36)
    layers = list(network.layers)
    assert [type(layer) for layer in layers] == [
        torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear,
    ]
    assert [(layer.in_features, layer.out_features) for layer in layers if isinstance(layer, torch.nn.Linear)] == [
        (150, 64), (64, 64), (64, 36),
    ]
    assert sum(parameter.numel() for parameter in network.parameters()) == 16_164


def test_network_rejects_wrong_input_shape_and_dtype():
    network = QNetwork(150, 36)
    with pytest.raises(ValueError, match="Girdi şekli"):
        network(torch.zeros(150))
    with pytest.raises(ValueError, match="Girdi şekli"):
        network(torch.zeros(1, 149))
    with pytest.raises(TypeError, match="float32"):
        network(torch.zeros((1, 150), dtype=torch.float64))


@pytest.mark.parametrize("sizes, parameters", [((64, 64), 25280), ((128, 128), 58688), ((256, 256), 150080)])
def test_8x8_widths_support_forward_and_optimizer_step(sizes, parameters):
    network = QNetwork(264, 64, sizes)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0005)
    before = network.layers[-1].bias.detach().clone()
    output = network(torch.zeros((2, 264), dtype=torch.float32))
    assert network.hidden_sizes == sizes
    assert output.shape == (2, 64) and torch.isfinite(output).all().item()
    assert sum(p.numel() for p in network.parameters()) == count_parameters(264, 64, sizes) == parameters
    output.mean().backward()
    optimizer.step()
    assert not torch.equal(network.layers[-1].bias, before)


@pytest.mark.parametrize("sizes", [(64,), (64, 0), (True, 64), (64, 1.5), None])
def test_network_rejects_invalid_hidden_sizes(sizes):
    with pytest.raises(ValueError, match="hidden_sizes"):
        QNetwork(264, 64, sizes)

"""Names come from the hardware: hostnames, board models and GPU architectures."""

from tanukura_tensor import agent, discovery
from tanukura_tensor.discovery import Identity


def test_an_identity_line_parses_and_names_a_gb10_by_its_board():
    ident = discovery.parse_identity("I gb10-host-1|NVIDIA DGX Spark|NVIDIA GB10, 12.1")
    assert ident == Identity("gb10-host-1", "NVIDIA DGX Spark", "NVIDIA GB10", "12.1")
    assert ident.model == "GB10" and ident.arch == "Blackwell" and ident.device == "GB10 · Blackwell sm_121"
    assert discovery.parse_identity("T 1 2,3,4 5,6") is None


def test_a_desktop_blackwell_gpu_is_named_by_its_model():
    ident = Identity("desk", "", "NVIDIA GeForce RTX 5060 Ti", "12.0")
    assert ident.model == "RTX 5060 Ti" and ident.device == "RTX 5060 Ti · Blackwell sm_120"
    assert discovery.arch_of("8.9") == "Ada" and discovery.arch_of("9.0") == "Hopper" and discovery.arch_of("") == ""


def test_labels_use_hostnames_and_the_group_uses_the_board_model(settings):
    gb10 = lambda h: Identity(h, "NVIDIA DGX Spark", "NVIDIA GB10", "12.1")  # noqa: E731
    out = discovery.labels(settings, {"node-a": gb10("alpha"), "node-b": gb10("beta"),
                                      "local-gpu": Identity("desk", "", "NVIDIA GeForce RTX 5060 Ti", "12.0")})
    assert out["node-a"]["label"] == "alpha" and out["node-b"]["label"] == "beta"
    assert out["node-tp2"]["label"] == "GB10 TP2" and out["node-tp2"]["members"] == ["alpha", "beta"]
    assert out["local-gpu"]["label"] == "desk" and out["local-gpu"]["model"] == "RTX 5060 Ti"


def test_before_discovery_the_id_stands_in_and_a_label_overrides(settings):
    settings.targets["node-b"].label = "lab-rack-2"
    out = discovery.labels(settings, {})
    assert out["node-a"]["label"] == "node-a" and out["node-b"]["label"] == "lab-rack-2"
    assert out["node-tp2"]["label"] == "TP2"


def test_the_agent_reports_its_identity_once_per_session():
    script = agent.agent_script(3, 5)
    assert script.index('echo "I ') < script.index("while :")
    st = agent.AgentState("node-a")
    st.feed("I alpha|NVIDIA DGX Spark|NVIDIA GB10, 12.1\n")
    assert st.public(0, 10)["identity"]["hostname"] == "alpha"

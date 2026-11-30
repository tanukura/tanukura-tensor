"""Persistent ssh telemetry agent: wire format parsing and one session with a fake ssh."""

import io

from tanukura_tensor import agent

TICK = "T 1764540000 54,95,28.58 129922326528,6979321856\n"


def test_script_is_lf_only_loop():
    s = agent.agent_script(3, 5)
    assert "\r" not in s and "while :; do" in s and "sleep 3" in s and "% 5" in s
    assert "nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw" in s and "docker ps" in s


def test_parse_tick_and_bad_values():
    r = agent.parse_tick(TICK)
    assert r.temp_c == 54 and r.gpu_util == 95 and r.power_w == 28.58
    assert round(r.mem_total_gb) == 121 and round(r.mem_avail_gb, 1) == 6.5
    na = agent.parse_tick("T 1 [N/A],,  ,")
    assert na and na.temp_c is None and na.mem_total_gb is None
    assert agent.parse_tick("garbage") is None and agent.parse_tick("T x 1,2,3 4,5") is None


def test_container_lines_commit_on_end_marker():
    st = agent.AgentState("node-a")
    st.feed(TICK)
    st.feed("D tf-head|tensorfold-dsv41:exl3|\n")
    assert st.containers is None  # not committed until E
    st.feed("D tanukura-vllm|vllm:x|tanukura.target=node-a,tanukura.model=oss\n")
    st.feed("E\n")
    assert [c["name"] for c in st.containers] == ["tf-head", "tanukura-vllm"]
    assert st.containers[1]["labels"] == {"tanukura.target": "node-a", "tanukura.model": "oss"}
    st.feed("E\n")
    assert st.containers == []  # an empty listing is a real "nothing running"
    pub = st.public(now=1764540001, stale_after=14)
    assert pub["reading"]["temp_c"] == 54 and pub["stale"] is False
    assert st.public(now=1764540100, stale_after=14)["stale"] is True


class FakeProc:
    def __init__(self, out: bytes):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(out)
        self.killed = False
        self.stdin.close = lambda: None  # keep the buffer readable for the assertion

    def kill(self):
        self.killed = True


def test_one_session_with_fake_ssh():
    made = []

    def popen(argv, **kw):
        assert argv[0] == "ssh" and "BatchMode=yes" in argv and argv[-2:] == ["bash", "-s"]
        made.append(FakeProc((TICK + "D tf-head|img|\nE\n").encode()))
        return made[-1]

    a = agent.NodeAgent("node-a", "user@host", interval_s=3, docker_every=5, popen=popen)
    a.run_once()
    p = made[0]
    assert b"while :; do" in p.stdin.getvalue() and b"\r" not in p.stdin.getvalue()
    assert a.state.reading.temp_c == 54 and a.state.containers[0]["name"] == "tf-head"
    assert a.state.connected is False and p.killed  # session over -> process reaped
    assert len(made) == 1  # one ssh for the whole session, not one per tick

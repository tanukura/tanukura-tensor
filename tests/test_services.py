"""`services ensure` is idempotent, never kills a stranger, and launches with no console.

Every process here is fake: a spawned "service" is a PID the test remembers, and health is
whatever the test says. The only real I/O is the run files under the settings' state dir.
"""

import subprocess
import sys

import pytest
from conftest import free_port

from tanukura_tensor import probes, services
from tanukura_tensor.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(base_dir=tmp_path, status={"host": "127.0.0.1", "port": free_port()},
                    bridge={"host": "127.0.0.1", "port": free_port()})


@pytest.fixture
def fake_services(settings, monkeypatch):
    """Spawn records the PID in a run file; `alive` knows those PIDs; health follows the spawn."""
    spawned: list[int] = []
    state = {"healthy": set(), "conflict": False}

    def spawn(s, svc, *, mode):
        pid = 41000 + len(spawned) + 1
        spawned.append(pid)
        services._write_run(s, svc, pid=pid, mode=mode)
        state["healthy"].add(svc)
        return pid

    monkeypatch.setattr(services, "_spawn", spawn)
    monkeypatch.setattr(services, "alive", lambda pid: pid in spawned)
    monkeypatch.setattr(services, "healthy", lambda s, svc, **k: svc in state["healthy"])
    monkeypatch.setattr(probes, "port_listening", lambda *a, **k: state["conflict"])
    return {"spawned": spawned, "state": state}


def test_ensure_twice_starts_once(settings, fake_services):
    first = services.ensure(settings, timeout=0.3)
    second = services.ensure(settings, timeout=0.3)

    assert [e["pid"] for e in first.values()] == fake_services["spawned"]
    assert all(e["started_now"] and e["healthy"] for e in first.values())
    assert not any(e["started_now"] for e in second.values())
    assert all(e["healthy"] for e in second.values())
    assert second["serve-status"]["pid"] == first["serve-status"]["pid"]


def test_a_foreign_port_is_a_conflict_and_nothing_is_started(settings, fake_services, monkeypatch):
    fake_services["state"]["conflict"] = True
    monkeypatch.setattr(services, "stop_one", lambda *a, **k: pytest.fail("a stranger's port must not be touched"))

    out = services.ensure(settings, timeout=0.2)

    assert not fake_services["spawned"]
    assert all("held by another process" in e["error"] for e in out.values())
    assert not services._run_file(settings, "serve-status").exists()


def test_a_stale_run_file_is_cleared(settings, monkeypatch):
    services._write_run(settings, "serve-status", pid=999_999, mode="clients")
    monkeypatch.setattr(services, "alive", lambda pid: False)

    assert services.status(settings) == {"serve-status": None, "serve-bridge": None}
    assert not services._run_file(settings, "serve-status").exists()


def test_the_windows_launcher_is_pythonw_with_no_console(settings, tmp_path, monkeypatch):
    scripts = tmp_path / "venv" / "Scripts"
    scripts.mkdir(parents=True)
    quiet = scripts / "pythonw.exe"
    quiet.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(scripts / "python.exe"))
    monkeypatch.setattr(services, "IS_WINDOWS", True)
    monkeypatch.setattr(services, "_WINDOWS_FLAGS", 0x08000000 | 0x00000008 | 0x00000200)

    seen = {}

    class Proc:
        pid = 4321

    def popen(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return Proc()

    monkeypatch.setattr(services.subprocess, "Popen", popen)
    services._spawn(settings, "serve-status", mode="clients")

    assert seen["argv"] == [str(quiet), "-m", "tanukura_tensor.cli", "serve-status"]
    flags = seen["kw"]["creationflags"]
    assert flags & 0x08000000  # CREATE_NO_WINDOW
    assert flags & 0x00000008  # DETACHED_PROCESS
    assert flags & 0x00000200  # CREATE_NEW_PROCESS_GROUP
    assert seen["kw"]["stdin"] is subprocess.DEVNULL
    assert seen["kw"]["close_fds"] is True
    assert seen["kw"]["env"][services.MODE_ENV] == "clients"
    assert services.read_run(settings, "serve-status")["pid"] == 4321
    assert services.read_run(settings, "serve-status")["mode"] == "clients"


def test_the_posix_launcher_is_this_interpreter_in_its_own_session(settings, tmp_path, monkeypatch):
    python = tmp_path / "bin" / "python"
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setattr(services, "IS_WINDOWS", False)

    seen = {}

    class Proc:
        pid = 4322

    monkeypatch.setattr(services.subprocess, "Popen", lambda argv, **kw: seen.update(argv=argv, kw=kw) or Proc())
    services._spawn(settings, "serve-bridge", mode="persistent")

    assert seen["argv"][0] == str(python)
    assert seen["kw"]["start_new_session"] is True
    assert "creationflags" not in seen["kw"]
    assert seen["kw"]["env"][services.MODE_ENV] == "persistent"


def test_a_log_past_five_megabytes_becomes_log_1(settings):
    log = services.log_path(settings, "serve-status")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"x" * (services.LOG_MAX_BYTES + 1))

    services._rotate(log)

    assert not log.exists()
    assert log.with_suffix(".log.1").stat().st_size == services.LOG_MAX_BYTES + 1


def test_stop_ends_only_the_recorded_pid_and_forgets_it(settings, monkeypatch):
    services._write_run(settings, "serve-status", pid=555, mode="clients")
    killed: list[tuple[int, bool]] = []
    monkeypatch.setattr(services, "alive", lambda pid: pid == 555 and not killed)
    monkeypatch.setattr(services, "_signal", lambda pid, *, force: killed.append((pid, force)))

    out = services.stop(settings)

    assert out == {"serve-status": "stopped (pid 555)"}
    assert killed == [(555, False)]  # it bowed out; no kill was needed
    assert not services._run_file(settings, "serve-status").exists()


def test_a_service_that_ignores_the_graceful_stop_is_killed(settings, monkeypatch):
    services._write_run(settings, "serve-bridge", pid=777, mode="clients")
    killed: list[tuple[int, bool]] = []
    monkeypatch.setattr(services, "alive", lambda pid: pid == 777)
    monkeypatch.setattr(services, "_signal", lambda pid, *, force: killed.append((pid, force)))

    services.stop_one(settings, "serve-bridge", grace_s=0.0)

    assert killed == [(777, False), (777, True)]


def test_mode_comes_from_the_environment_then_the_run_file(settings, monkeypatch):
    monkeypatch.delenv(services.MODE_ENV, raising=False)
    assert services.mode_of(settings) == "clients"

    services._write_run(settings, "serve-status", pid=1, mode="persistent")
    assert services.mode_of(settings) == "persistent"

    monkeypatch.setenv(services.MODE_ENV, "clients")
    assert services.mode_of(settings) == "clients"


def test_persistent_is_what_ensure_passes_to_a_service_it_starts(settings, fake_services):
    services.ensure(settings, persistent=True, timeout=0.3)
    assert services.read_run(settings, "serve-status")["mode"] == "persistent"


# --------------------------------------------------------------------------- #
# Spark units: one registry, and it does not contain the engine
# --------------------------------------------------------------------------- #
@pytest.fixture
def spark_settings(tmp_path):
    return Settings(base_dir=tmp_path, targets={"spark-a": {
        "kind": "node", "api": "tensorfold", "port": 8888, "ssh": "user@spark-a.invalid"}})


def test_the_engine_is_not_a_registered_unit():
    """The registry is the guard rail: a config typo cannot name DeepSeek's engine."""
    assert list(services.UNITS) == ["easel-comfyui.service"]
    assert not any("dsv" in name.lower() or "deepseek" in name.lower() for name in services.UNITS)


def test_an_unknown_unit_is_refused_before_any_ssh_is_opened(spark_settings, monkeypatch):
    monkeypatch.setattr(probes, "ssh", lambda *a, **k: pytest.fail("ssh must not open for an unknown unit"))

    with pytest.raises(ValueError, match="not a registered Spark unit"):
        services.unit(spark_settings, "spark-a", "tensorfold.service")
    with pytest.raises(ValueError, match="not a registered Spark unit"):
        services.unit(spark_settings, "spark-a", "dsv41-1017-exl3-tf", action="stop")


def test_a_target_without_ssh_cannot_have_its_units_reached(tmp_path):
    settings = Settings(base_dir=tmp_path, targets={"spark-a": {
        "kind": "node", "api": "tensorfold", "port": 8888}})

    with pytest.raises(ValueError, match="no ssh address"):
        services.unit(settings, "spark-a", "easel-comfyui.service")


def test_an_unknown_target_is_refused(spark_settings):
    with pytest.raises(ValueError, match="not a target in tensor.toml"):
        services.unit(spark_settings, "spark-b", "easel-comfyui.service")


def test_start_asks_systemctl_and_reads_the_unit_back(spark_settings, monkeypatch):
    """`systemctl --user start` only queues the job, so the answer is read back, not assumed."""
    seen: list[str] = []

    def fake_ssh(ssh, script, timeout=0):
        seen.append(script)
        return "active" if "is-active" in script else ""

    monkeypatch.setattr(probes, "ssh", fake_ssh)

    out = services.unit(spark_settings, "spark-a", "easel-comfyui.service", action="start")

    assert seen == ["systemctl --user start easel-comfyui.service",
                    "systemctl --user is-active easel-comfyui.service"]
    assert out == {"target": "spark-a", "ssh": "user@spark-a.invalid",
                   "unit": "easel-comfyui.service", "action": "start", "active": True}


def test_status_opens_no_systemctl_verb(spark_settings, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(probes, "ssh", lambda ssh, script, timeout=0: (seen.append(script), "inactive")[1])

    out = services.unit(spark_settings, "spark-a", "easel-comfyui.service")

    assert seen == ["systemctl --user is-active easel-comfyui.service"]
    assert out["active"] is False


def test_a_refused_ssh_is_an_error_not_a_silent_success(spark_settings, monkeypatch):
    monkeypatch.setattr(probes, "ssh", lambda *a, **k: None)

    with pytest.raises(RuntimeError, match="ssh refused"):
        services.unit(spark_settings, "spark-a", "easel-comfyui.service", action="stop")


def test_an_unknown_unit_action_is_refused(spark_settings, monkeypatch):
    monkeypatch.setattr(probes, "ssh", lambda *a, **k: pytest.fail("no ssh for a bad action"))

    with pytest.raises(ValueError, match="is not a unit action"):
        services.unit(spark_settings, "spark-a", "easel-comfyui.service", action="restart")


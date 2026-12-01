"""`install.py --autostart` renders the logon artifact for this OS, and uninstall undoes it.

Nothing here touches the real scheduler: `FakeOS` records the schtasks / systemctl /
launchctl calls, and every path is under tmp_path (the "scratch HOME").
"""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from tanukura_tensor import autostart, installer, services

EXAMPLE = Path(__file__).resolve().parents[1] / "tensor.example.toml"
FLAVORS = ("scheduled-task", "systemd-user", "launch-agent")


class FakeOS:
    """The OS calls, recorded. `task_xml` is what `schtasks /Query /XML` hands back."""

    def __init__(self, task_xml: str | None = None):
        self.calls: list[list[str]] = []
        self.task_xml = task_xml

    def __call__(self, argv, **kw):
        self.calls.append([str(a) for a in argv])
        if argv[:2] == ["schtasks", "/Query"]:
            return SimpleNamespace(returncode=0 if self.task_xml else 1, stdout=self.task_xml or "", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def ran(self, *prefix: str) -> bool:
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


@pytest.fixture
def root(tmp_path):
    shutil.copyfile(EXAMPLE, tmp_path / "tensor.example.toml")
    return tmp_path


@pytest.fixture
def home(root, monkeypatch):
    h = root / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))  # Path.home() on Windows reads this one
    return h


def test_each_os_artifact_runs_ensure_persistent_hidden(root, home):
    task = autostart.render(root, flavor="scheduled-task")
    unit = autostart.render(root, flavor="systemd-user")
    agent = autostart.render(root, flavor="launch-agent")

    assert task.path == root / "state" / "autostart" / "tanukura-tensor-services.xml"
    assert "<LogonTrigger>" in task.content and "IgnoreNew" in task.content
    assert "services ensure --persistent" in task.content
    assert task.content.count(services.launcher()) == 1

    assert unit.path == home / ".config" / "systemd" / "user" / "tanukura-tensor.service"
    assert "Restart=on-failure" in unit.content and "WantedBy=default.target" in unit.content
    assert "services ensure --persistent" in unit.content

    assert agent.path == home / "Library" / "LaunchAgents" / "dev.tanukura.tensor.plist"
    assert "<key>RunAtLoad</key>" in agent.content and "<key>KeepAlive</key>" in agent.content
    for arg in ("services", "ensure", "--persistent"):  # one <string> per argument
        assert f"<string>{arg}</string>" in agent.content


@pytest.mark.parametrize("flavor", ("scheduled-task", "launch-agent"))
def test_the_xml_artifacts_are_well_formed(root, home, flavor):
    ET.fromstring(autostart.render(root, flavor=flavor).content)  # schtasks / launchd parse these


@pytest.mark.parametrize("flavor", FLAVORS)
def test_install_then_uninstall_removes_the_artifact(root, home, flavor):
    os_ = FakeOS()
    step = autostart.AutostartStep(flavor=flavor, path=str(autostart.render(root, flavor=flavor).path),
                                   content=autostart.render(root, flavor=flavor).content,
                                   prior=autostart.prior_bytes(flavor, autostart.render(root, flavor=flavor).path, os_))
    autostart.apply(step, os_)
    assert Path(step.path).is_file()
    assert step.prior is None  # nothing was there before

    assert autostart.revert(step, os_) == "autostart: logon service removed"
    assert not Path(step.path).exists()
    if flavor == "scheduled-task":
        assert os_.ran("schtasks", "/Delete", "/TN", autostart.TASK_NAME)
    elif flavor == "systemd-user":
        assert os_.ran("systemctl", "--user", "disable", "--now", autostart.UNIT)
    else:
        assert os_.ran("launchctl", "bootout")


@pytest.mark.parametrize("flavor", ("scheduled-task", "systemd-user", "launch-agent"))
def test_a_prior_artifact_comes_back_byte_for_byte(root, home, flavor):
    art = autostart.render(root, flavor=flavor)
    art.path.parent.mkdir(parents=True, exist_ok=True)
    original = "<Task>someone else's</Task>\n" if flavor == "scheduled-task" else "prior content\n"
    art.path.write_text(original, encoding=autostart._encoding(flavor))
    before = art.path.read_bytes()
    os_ = FakeOS(task_xml=original)

    step = autostart.AutostartStep(flavor=flavor, path=str(art.path), content=art.content,
                                   prior=autostart.prior_bytes(flavor, art.path, os_))
    assert step.prior == original
    autostart.apply(step, os_)
    assert art.path.read_text(encoding=autostart._encoding(flavor)) != original

    autostart.revert(step, os_)
    assert art.path.read_bytes() == before  # restored, not deleted


def test_installing_twice_keeps_the_first_before(root, home):
    os_ = FakeOS(task_xml="<Task>original</Task>\n")
    man = installer.Manifest()
    autostart.install(root, man, os_)
    first = man.find("autostart")
    autostart.install(root, man, os_)
    assert [s.kind for s in man.steps] == ["autostart"]
    assert man.find("autostart").prior == first.prior == "<Task>original</Task>\n"


def test_the_manifest_round_trips_the_logon_service(root, home):
    os_ = FakeOS()
    installer.install(root, code_puppy="skip", autostart_at_logon=True, runner=os_)
    man = installer.load_manifest(root)
    assert [s.kind for s in man.steps] == ["file", "autostart"]
    step = man.find("autostart")
    assert Path(step.path).is_file()
    assert step.flavor == autostart.flavor_for()

    installer.install(root, code_puppy="skip", autostart_at_logon=True, runner=os_)  # idempotent
    assert [s.kind for s in installer.load_manifest(root).steps] == ["file", "autostart"]

    installer.uninstall(root, runner=os_)
    assert not Path(step.path).exists()
    assert not installer.manifest_path(root).exists()
    assert not (root / "tensor.toml").exists()

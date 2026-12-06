"""Load tensor.toml into typed, validated settings (pydantic-settings).

File lookup: explicit path -> $TANUKURA_TENSOR_CONFIG -> <project>/tensor.toml
-> <project>/tensor.example.toml. Relative paths inside the file resolve
against the file's own folder, so the tool works from any cwd.

Precedence (pydantic-settings sources): constructor arguments, then environment
variables `TANUKURA_TENSOR_<SECTION>__<FIELD>` (e.g. `TANUKURA_TENSOR_STATUS__PORT=9000`),
then the TOML file.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LocalCfg(BaseModel):
    lmstudio_url: str = "http://127.0.0.1:1234/v1"
    lms_exe: str = "lms"
    lmstudio_models_dir: str = ""
    """Where LM Studio keeps its GGUFs (catalog scans it on disk; `lms` is never spawned for that)."""
    executor_model: str = "prism-ml/bonsai-27b"
    request_params: dict = Field(default_factory=dict)
    """Extra body for executor calls, e.g. reasoning_effort="none" to keep a thinking model fast."""
    min_commit_headroom_gb: float = 12.0
    min_free_ram_gb: float = 4.0
    vram_margin_gb: float = 1.5
    comfyui_url: str = "http://127.0.0.1:8188"


class ServeCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class BridgeCfg(ServeCfg):
    port: int = 8766
    model_id: str = "tanukura-tensor"
    repo_root: str = ""


class CompilerCfg(BaseModel):
    model: str = "DeepSeek-V4.1-Flash-1017"
    concurrency: int = Field(4, ge=1, le=32)
    max_tokens: int = 1024
    retry_max_tokens: int = 2048
    pack_token_budget: int = 2500
    slice_token_budget: int = 12000
    chunk_token_budget: int = 24000
    timeout_s: float = 600
    structured_output: bool = True
    """Send response_format=json_schema. False for engines that reject it (TensorFold 400s)."""
    request_params: dict = Field(default_factory=dict)
    """Extra body for every map call, e.g. chat_template_kwargs={thinking=false}."""
    rust_repo_map: bool = False
    """Enrich REPOSITORY MAP with deterministic Rust `tanukura-map` AST symbol hints."""


class RouterCfg(BaseModel):
    threshold_tokens: int = 24000
    cross_file_min_tokens: int = 12000
    cross_file_min_files: int = 3
    threshold_file: str = "eval/results/threshold.json"


class IndexCfg(BaseModel):
    path: str = "state/index.sqlite"
    max_rows: int = 20000
    request_params: dict = Field(default_factory=dict)
    """Extra body for the one-line summaries, e.g. chat_template_kwargs={thinking=false}."""


class LeaseCfg(BaseModel):
    dir: str = "state/leases"
    ttl_s: int = 7200


class TensorCfg(BaseModel):
    """How Code Puppy treats the add-on (read by `tanukura_tui`, not by this package)."""

    autostart_with_tui: bool = True
    """Start the two local services when the drawer opens. False: start them by hand."""


class ServicesCfg(BaseModel):
    """The two local services' lifecycle: who keeps them alive, and how they bow out.

    Idle shutdown stops them once the last Code Puppy window is gone (see `clients.py`);
    it is off for `services start --persistent` and for a logon service (`install.py --autostart`).
    """

    idle_shutdown: bool = True
    idle_grace_s: float = Field(120, ge=0)
    """How long the last client's departure waits for another one before shutting down."""
    lease_ttl_s: float = Field(30, ge=1)
    """A client lease expires this long after its last heartbeat (or when its PID dies)."""
    drain_s: float = Field(30, ge=0)
    """The bridge finishes in-flight requests for this long before it exits."""


class TelemetryCfg(BaseModel):
    """The status service's per-GB10 node agent: ONE long-lived ssh per node, not one per tick."""

    interval_s: float = Field(3.0, ge=2.0, le=5.0)
    docker_every: int = Field(5, ge=1)
    """Container list every N agent ticks (it changes rarely; nvidia-smi/free run every tick)."""
    history: int = Field(60, ge=8, le=600)
    """Samples kept per engine for the drawer's decode/prefill graphs."""
    local_procs_every_s: float = 30.0
    """The PowerShell process probe (vmmem/ComfyUI/LM Studio) is slow, so it is cached this long."""


class ClusterCfg(BaseModel):
    master_addr: str = "127.0.0.1"
    master_port: int = 25000
    nccl_env: dict[str, str] = Field(default_factory=dict)
    serve_flags: list[str] = Field(default_factory=list)
    """vLLM flags every model gets; model-specific ones live on the model (ModelCfg.serve_flags)."""


class EngineCfg(BaseModel):
    """How one inference engine is started/stopped on the GB10 nodes (all through docker).

    tensorfold: the containers already exist (inspected with `docker inspect`), so a swap
    only `docker stop`s / `docker start`s them; their exact args are kept by docker itself.
    vllm: a fresh `docker run` of `image` named `container`, labelled with the target and
    model so the monitor can tell what is deployed where.
    """

    kind: Literal["tensorfold", "vllm"]
    image: str = ""
    containers: dict[str, str] = Field(default_factory=dict)
    """tensorfold: target -> existing container name, in start order (head first)."""
    group: str = ""
    """tensorfold: the node-tp target these containers form."""
    model: str = ""
    """tensorfold: the only model key this image serves."""
    head: str = ""
    """tensorfold: the target (rank 0) whose ssh runs `start_cmd` / `stop_cmd`."""
    start_cmd: str = ""
    """tensorfold: launches every rank (worker first), refuses without enough free memory,
    and returns once the server answers, e.g. `cd ~/dsv41 && ./start.sh`."""
    stop_cmd: str = ""
    """tensorfold: stops and REMOVES every rank (the launcher uses --rm), e.g. `cd ~/dsv41 && ./stop.sh`."""
    start_log: str = "$HOME/.cache/tanukura-tensor/tensorfold-start.log"
    """tensorfold: start_cmd's full output on the head (only its tail comes back over ssh)."""
    container: str = "tanukura-vllm"
    docker_args: list[str] = Field(default_factory=list)
    mounts: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    stop_timeout_s: int = 60
    ready_timeout_s: int = 1800


class TargetCfg(BaseModel):
    """One place a model can run. The key is only an id; what is shown comes from discovery
    (the node's hostname, its board model), unless `label` overrides it."""

    kind: Literal["node", "node-tp", "lmstudio"]
    label: str = ""
    api: str
    port: int
    host: str = ""
    ssh: str = ""
    members: list[str] = Field(default_factory=list)
    mem_total_gb: float = 0
    vram_total_gb: float = 0


class ModelCfg(BaseModel):
    served_name: str
    path: str
    size_gb: float
    license: str
    kv_overhead_gb: float = 4
    runtimes: list[str] = Field(default_factory=lambda: ["vllm"])
    """Engines that can load this checkpoint (e.g. EXL3 -> tensorfold only)."""
    nodes: list[str] = Field(default_factory=list)
    """GB10 node targets that have the weights on disk; empty = not tracked (config-defined)."""
    serve_flags: list[str] = Field(default_factory=list)
    """vLLM flags for this model only (parsers, max-model-len), harvested from old containers."""


_TOML_FILE: ContextVar[Path | None] = ContextVar("tanukura_tensor_toml", default=None)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TANUKURA_TENSOR_", env_nested_delimiter="__", extra="forbid")

    base_dir: Path = PROJECT_ROOT
    local: LocalCfg = LocalCfg()
    status: ServeCfg = ServeCfg()
    bridge: BridgeCfg = BridgeCfg()
    compiler: CompilerCfg = CompilerCfg()
    router: RouterCfg = RouterCfg()
    index: IndexCfg = IndexCfg()
    leases: LeaseCfg = LeaseCfg()
    services: ServicesCfg = ServicesCfg()
    tensor: TensorCfg = TensorCfg()
    telemetry: TelemetryCfg = TelemetryCfg()
    cluster: ClusterCfg = ClusterCfg()
    engines: dict[str, EngineCfg] = Field(default_factory=dict)
    targets: dict[str, TargetCfg] = Field(default_factory=dict)
    models: dict[str, ModelCfg] = Field(default_factory=dict)

    def path(self, rel: str) -> Path:
        """Resolve a config-relative path."""
        p = Path(rel)
        return p if p.is_absolute() else self.base_dir / p

    @property
    def state_dir(self) -> Path:
        return self.path("state")

    @classmethod
    def settings_customise_sources(cls, settings_cls: type[BaseSettings], init_settings: PydanticBaseSettingsSource,
                                   env_settings: PydanticBaseSettingsSource, dotenv_settings: PydanticBaseSettingsSource,
                                   file_secret_settings: PydanticBaseSettingsSource) -> tuple[PydanticBaseSettingsSource, ...]:
        return init_settings, env_settings, TomlConfigSettingsSource(settings_cls, toml_file=_TOML_FILE.get())


def find_config(explicit: str | Path | None = None) -> Path:
    candidates = [explicit, os.environ.get("TANUKURA_TENSOR_CONFIG"),
                  PROJECT_ROOT / "tensor.toml", PROJECT_ROOT / "tensor.example.toml"]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    raise FileNotFoundError("no tensor.toml found (set TANUKURA_TENSOR_CONFIG)")


def load_settings(explicit: str | Path | None = None) -> Settings:
    path = find_config(explicit)
    token = _TOML_FILE.set(path)
    try:
        return Settings(base_dir=path.resolve().parent)
    finally:
        _TOML_FILE.reset(token)

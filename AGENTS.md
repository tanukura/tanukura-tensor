# tanukura-tensor — Agent Guardrails

Read the root `../AGENTS.md` first. `tanukura-tensor` manages model placement on GB10/Spark nodes and local GPUs, ContextPack compilation, OpenAI/TensorFold bridges, and cluster status services.

## Guardrails
- **Surgical edits only:** Do not overhaul `tensor.toml`, SSH/cluster placement logic, status service schemas, or bridge endpoints unless explicitly requested.
- **Preserve status & config contracts:** Downstream consumers (including `tanukura-bento-suite`) read `tensor.toml` (`[targets.*]` with `kind`, `api`, `members`, `mem_total_gb`) and the local status service (`gpu_util`, `power_w`, `temp_c`, `mem_total_gb`, `mem_avail_gb`, `decode`, `models`). Do not rename or remove fields without coordinating across repos.
- **Do not kill or reconfigure running GB10/Spark inference services** unless the user explicitly instructs you to restart or redeploy them.
- **Respect concurrent agents:** Check `git status` before editing and never revert uncommitted changes made by other agents.

## Verification
```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/
```
Never weaken or delete passing tests to make an edit succeed.

# FlagGems — AGENTS.md

Multi-backend Triton operator library (`src/flag_gems/`).

## Rules

1. **No torch compute fallback**: Operator kernels must launch device kernels; only allocation/init/view/metadata helpers and other `flag_gems` ops are allowed (`tools/ci_checks/check_no_torch_fallback.py`).
2. **Generic baseline vs vendor**: Generic ops in `src/flag_gems/{ops,fused,experimental_ops}/<op>.py` must run on official upstream Triton on NVIDIA Ampere (A100). Put vendor-specific code under `src/flag_gems/runtime/backend/_<vendor>/`.
3. **vLLM ops migrated**: Submit vLLM-specific fused ops to `FlagGems-vllm`, not `src/flag_gems/fused/` (`deprecated/` is legacy compatibility only).
4. **Exports & metadata**: Export in `src/flag_gems/__init__.py` (`_FULL_CONFIG` + sorted `__all__` via `python tools/ci_checks/sort_exports.py`) and register in `conf/operators.yaml`. Mark tests with `@pytest.mark.<op>`.

## Commands

- Static CI: `python tools/ci_checks/check_init_exports.py` and `--operators '["<op>"]'` for `check_operators_yaml.py`, `check_operator_markers.py`, `check_aten_operators.py` (or workspace `run_local_ci.py` if present).
- Format: `pre-commit run --all-files`.
- Env/build: `[COMPILER=flagtree|triton] [ENABLE_CPP=1] ./setup.sh <backend>` (`export USE_C_EXTENSION=1` when built with C++).
- Test/bench: `pytest tests/test_<op>.py [--ref cpu] [--quick]` and `pytest benchmark/test_<op>_perf.py -s`. Isolate shared GPUs (`CUDA_VISIBLE_DEVICES`, `ASCEND_RT_VISIBLE_DEVICES`, `TOPS_VISIBLE_DEVICES`).

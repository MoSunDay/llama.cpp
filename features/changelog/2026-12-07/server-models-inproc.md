Commit: 随本次提交入库（hash 见 git log）

# server : 进程内多模型服务器（--models-inproc）

## Context

`llama-server` 的多模型模式此前只有 router（父进程为每个模型 spawn 一个子进程）。需求：在同一进程内服务多个模型（每模型一个 `llama_context`），复用 router 模式的 `--models-dir` / `--models-preset` / `--models-max` / `--models-autoload` 配置以及 `/models`、`/models/load`、`/models/unload` 的接口语义。

## Change Summary

- `common/arg.cpp` / `common.h`：新增 `--models-inproc`（env `LLAMA_ARG_MODELS_INPROC`）；`--models-dir` / `--models-preset` / `--models-max` / `--models-autoload` 的帮助文本改为同时覆盖两种模式。
- `tools/server/server-context.cpp` 拆为 pimpl 外壳 + `server-context-impl.h`（单模型 server_context 实现）+ `server-slot.h`。
- `tools/server/multi/`（新增）：
  - `server-model-presets.{h,cpp}`：从 CLI、`--models-dir`、HF 缓存、`--models-preset` INI 收集 preset；`[*]` 全局节 cascade 到全部来源（含 INI 内定义的模型），优先级 preset > models_dir > cache，CLI 参数叠加在最上层。
  - `server-model-registry.{h,cpp}` + `server-model-registry-loop.cpp`：模型注册表与主线程事件循环，按需加载、LRU 驱逐、睡眠/恢复；所有已加载模型都忙时请求排队等待驱逐，客户端断开后 CANCEL 通过 `drop_pending_task` 丢弃排队任务，不再为已离开的客户端加载模型。
  - `server-model-routes.cpp`：按 `model` 参数把请求路由到对应模型组；`/models` 报告每模型状态与有效 preset，剔除别名、tags 与凭证（`HF_TOKEN`、`LLAMA_API_KEY`）。
- `server-queue.{h,cpp}` / `server-task.{h,cpp}` / `server-common.{h,cpp}`：任务携带 `id_model`（模型组索引），新增 `SERVER_TASK_TYPE_MODEL_UNLOAD`，`pop_deferred_task` 支持按模型组优先，指标按模型聚合。
- `server.cpp`：`--models-inproc` 时调用 `load_models()`；启动配置错误（如启动加载数超过 `--models-max`、别名冲突、`-m` 不匹配任何 preset）捕获为普通错误并以退出码 1 结束，而非未捕获异常终止。单模型路径不变。
- 测试：`tests/unit/test_multi_inproc.py`（12 个测试：端点、props/health/models、加载与驱逐、`[*]` 全局节、凭证不外泄等）、`tests/unit/test_multi_inproc_lifecycle.py`（取消到达模型、忙模型不可卸载、加载失败隔离、断开客户端的排队任务被丢弃）；`tests/utils.py` 增加 inproc preset 与 CANCEL 任务的 `id_model` 盖章。
- `tools/server/README.md`：`--models-inproc` 条目与 Loading / Memory 说明（默认模型选择、启动加载上限、按需加载在主线程阻塞其他模型且不因客户端断开而中断）。

## Impact Surface

- 默认行为不变：未加 `--models-inproc` 时走原单模型路径。
- 共享代码的多模型扩展均带默认值（`id_model = -1`），单模型路径语义不变。
- 带有 `[*]` 全局节的 `--models-preset` 文件：此前 `[*]` 对文件内定义的模型被静默忽略，现在生效（与 router 模式一致）。

## 验证（无空闲 GPU，`N_GPU_LAYERS=0`，模型 stories260K）

- 编译：`cmake --build build --config Release --target llama-server`（CUDA 构建）成功，无警告。
- `pytest unit/test_multi_inproc.py unit/test_multi_inproc_lifecycle.py`：17/17 通过。
- 回归子集 `test_basic` / `test_slot_save` / `test_infill` / `test_router::test_router_props`：16 通过、1 跳过（慢测）；`test_load_split_model` 需从 HF 下载切分模型，本环境无网络而失败，与改动前基线一致。
- 负向验证：去掉 `drop_pending_task` 调用后 `test_inproc_cancel_parked_request` 3/3 失败（`inproc-story is 'loaded', expected 'unloaded'`），恢复后 3/3 通过；去掉 `[*]` cascade 后 `test_inproc_preset_global_section` 失败（`assert 2048 == 1024`）。

## Notes / Compatibility

- 已知限制（上游既有）：`recv_with_timeout` 每次被唤醒都会重置 1 s 等待，而流式请求每个 token 都会通知结果队列，因此流式生成期间排队请求的断开检测会被推迟到流结束。`test_inproc_cancel_parked_request` 用非流式请求占住模型以避免该时序依赖。彻底修复需改为绝对 deadline，涉及共享队列代码，不在本次范围。
- 行数：`server-context-impl.h`（3239 行）、`server-slot.h`（853 行）由原 `server-context.cpp` 拆出，`test_multi_inproc.py` 410 行，均超出新增文件 400 行的约定，待后续按职责再拆分。

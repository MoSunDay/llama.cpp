Commit: fa6c72c7521327a6c2c1ffdef3ba6fc4232fdd4f（fork 基线 3fc4e10，server-cache 工作已入库）

# 能力地图

## 推理服务

- [server 提示缓存复用](server-prompt-cache/index.md) - `llama-server` 跨请求 KV 复用（`--cache-ram`），radix 前缀匹配 + 真 LRU + 无碎片 arena。

## 变更记录

入口：[`changelog/`](changelog/)。

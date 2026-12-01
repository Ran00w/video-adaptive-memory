# STATUS — GPU 端回传（每次收工必须更新）

    run_date: YYYY-MM-DD
    operator: <模型或人名>
    gpu: <型号> / <显存GB> / CUDA <版本> / 驱动 <版本>
    shared_root_on_this_machine: <实际挂载前缀>
    branch: gpu/video-adaptive-infer-<YYYYMMDD>
    head_commit: <sha>

## 1. 完成的 run

| run_id | 方法 | 预算 | 样本数 | R_micro | R_macro | score(Overall) | score(Navigation) | TTFT ms | E2E ms | budget_ms |
|---|---|---|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  |  |  |  |

## 2. 失败与阻塞

| 项 | 现象 | 已尝试 | 建议 |
|---|---|---|---|
|  |  |  |  |

## 3. 与 PROTOCOL 的偏差

（没有就写"无"。任何降级——帧数、max_pixels、子集抽样——都必须写在这里）

## 4. 资源变更

（新增或替换了哪个资源、为什么、sha256 是多少；没有就写"无"）

## 5. 下一步建议

1.

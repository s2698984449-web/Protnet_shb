# 测试文件与产物清单

路径以项目根目录为起点。实验开始前登记脚本、配置、输入依赖和预计写入路径。每次完成、中止或复测后，在本次任务结束前同步实际产物、状态和保留理由。统一清理前核对依赖和真实路径，只有明确列为「待统一清理」且已获删除授权的条目才进入清理范围。

## 2026-11-21 手工删除清单

B0-V3 已完成正式训练并作为后续模块对照，三域性能差距记录在 `doc/实验记录.md`，θ₀ 折内训练与四模块 Δ 按现有冻结协议推进。2026-11-21 已执行「待统一清理」21 项删除；「停用对应复跑后可人工删除」的 9 项未动。

### 待统一清理

| 对象 | 路径 | 删除理由 |
| --- | --- | --- |
| 三组中止短跑目录 | `output/baseline/short_runs/anchor-ab-v1-default/`、`output/baseline/short_runs/anchor-ab-offline-default/`、`output/baseline/short_runs/anchor-ab-maml-default/` | 已清理（2026-11-21） |
| 三组中止队列目录 | `output/baseline/short_runs/queues/anchor-ab-v1/`、`output/baseline/short_runs/queues/anchor-ab-offline/`、`output/baseline/short_runs/queues/anchor-ab-maml/` | 已清理（2026-11-21） |
| 首次尺度对照失败目录 | `output/baseline/short_runs/b0-scale-comparison-20261120/` | 已清理（2026-11-21）；成功复跑仍在 `b0-scale-comparison-20261120-r1` |
| V3 试跑权重 | `output/baseline/runs/b0-v3-pilot-20261120/best.pt`、`output/baseline/runs/b0-v3-pilot-20261120/last.pt` | 已清理（2026-11-21）；保留同目录 `metrics.json` |
| 两份独立冒烟小结 | `doc/baseline_smoke.md`、`doc/baseline_smoke_v3.md` | 已清理（2026-11-21） |
| 一次性冒烟及初始化预检结果 | `output/baseline/smoke_metrics.json`、`output/baseline/smoke_v3_metrics.json`、`output/baseline/short_runs/b0-imagenet-v2-preflight.json` | 已清理（2026-11-21） |
| 专用冒烟脚本 | `scripts/smoke_detector.py`、`training/baseline.py` | 已清理（2026-11-21） |
| Python 字节码缓存目录 | `common/__pycache__/`、`data_proc/__pycache__/`、`models/__pycache__/`、`scripts/__pycache__/`、`training/__pycache__/` | 已清理（2026-11-21） |
| 首次 fold 0 留出配对评估目录 | `output/meta_transfer/holdout/fold_0/fold0-paired-01/` | 已清理（2026-11-23）。成功复跑仍在 `fold0-paired-02/` |

`config/baseline.yaml` 中的冒烟输出字段属于正式 V3 的配置快照。保留该文件，避免改变检查点记录的配置哈希。旧冒烟文档和历史实验记录中的入口路径用于追溯。

### 停用对应复跑后可人工删除

| 对象 | 路径 | 删除条件与影响 |
| --- | --- | --- |
| 锚框短跑命令入口 | `scripts/test_b0_short.py`、`scripts/run_b0_short_queue.py` | 已清理（2026-11-21）；保留 `training/b0_short.py` 与 `config/b0_short.yaml` |
| 已退役尺度对照的脚本及配置快照 | `doc/archive/b0_scale_comparison/*.txt` | 已清理（2026-11-21）；保留尺度对照 `metrics.json` |
| 旧正式版续训断点与最佳权重 | `output/baseline/runs/b0-v1/{best,last}.pt`、`output/baseline/runs/b0-imagenet-v2/{best,last}.pt` | 已清理（2026-11-21）；保留各自 `metrics.json` 与诊断报告 |
| FOMAML 独立验收权重 | `output/meta_transfer/**/verify-fomaml-20261121/*.pt` | 新运行名复测通过后可删。三份 `metrics.json` 和 `parameter_manifest.json` 留作验收证据 |

### 继续使用的文件

- 正式 V3 对照的 `output/baseline/runs/b0-v3/best.pt`、`output/baseline/runs/b0-v3/last.pt`、`output/baseline/runs/b0-v3/metrics.json`。
- `scripts/train_theta0.py`、`training/theta0.py`、`config/theta0.yaml` 与 `scripts/train_transfer_delta.py`、`training/transfer_delta.py`、`config/transfer_delta.yaml`，以及它们复用的 B0、评估与检查点代码。
- `scripts/train_theta0_fomaml.py`、`training/theta0_fomaml.py`、`training/fomaml_roi.py`、`data_proc/fomaml_episodes.py` 和 `config/fomaml.yaml`。折内元训练直接复用 B0-V3 检测器。
- `scripts/eval_meta_holdout.py`、`training/holdout_evaluation.py`、`training/holdout_inputs.py`、`training/holdout_features.py` 和 `config/holdout_eval.yaml`，以及 `output/meta_transfer/holdout/fold_0/fold0-paired-02/metrics.json`。留作同折配对复跑和结果溯源。
- 冻结的 `output/splits/`、`output/episodes/v1/`、`output/audit/` 和 `.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`。需清理的缓存仅限上表指定的 `__pycache__` 目录。
- `training/b0_short.py` 和 `config/b0_short.yaml`。RPN 分段诊断依赖短跑采样和样本解码，RoI 诊断和 RPN 预算对照也依赖短跑配置。保留相应诊断脚本和已完成的锚框对照样本 `output/baseline/short_runs/anchor-ab-local-default/metrics.json`、`output/baseline/short_runs/anchor-ab-local-small/metrics.json`。
- `tests/test_b0_*.py` 的回归测试、已完成的历史指标与诊断报告、`doc/test.md` 和 `doc/实验记录.md`。

## 文件与运行产物

| 测试 | 文件、目录或输出 | 状态与处理 |
| --- | --- | --- |
| B0 冒烟 | `scripts/smoke_detector.py`、`training/baseline.py` | 已清理（2026-11-21） |
| B0 冒烟 | `output/baseline/smoke_metrics.json` | 已清理（2026-11-21） |
| 有限标注审计 | `scripts/audit_annotations.py`、`output/audit/annotation_audit_report.csv`、`doc/annotation_audit.md` | 已完成，保留复用和审计证据 |
| 随机初始化 B0 正式运行 | `output/baseline/runs/b0-v1/best.pt`、`output/baseline/runs/b0-v1/last.pt`、`output/baseline/runs/b0-v1/metrics.json` | 权重已清理（2026-11-21）；`metrics.json` 保留作历史对照 |
| 锚框短跑与队列 | `scripts/test_b0_short.py`、`scripts/run_b0_short_queue.py`、`training/b0_short.py`、`config/b0_short.yaml` | 两个命令入口已清理（2026-11-21）；模块与配置仍供诊断复用 |
| 已完成的锚框对照 | `output/baseline/short_runs/anchor-ab-local-default/metrics.json`、`output/baseline/short_runs/anchor-ab-local-small/metrics.json`、`output/baseline/short_runs/queues/anchor-ab-local/comparison.json` | 保留，样本清单和对照指标用于后续诊断 |
| 中止的短跑队列 | `output/baseline/short_runs/anchor-ab-v1-default/`、`output/baseline/short_runs/anchor-ab-offline-default/`、`output/baseline/short_runs/anchor-ab-maml-default/` | 已清理（2026-11-21） |
| 中止的队列状态文件 | `output/baseline/short_runs/queues/anchor-ab-v1/`、`output/baseline/short_runs/queues/anchor-ab-offline/`、`output/baseline/short_runs/queues/anchor-ab-maml/` | 已清理（2026-11-21） |
| RPN 分段筛选 | `scripts/diagnose_b0_rpn.py`、`training/b0_rpn_diagnostic.py` | 已完成，保留复用 |
| RPN 分段结果 | `output/baseline/short_runs/anchor-ab-local-default/rpn-b0-v1-best.json`、`output/baseline/short_runs/anchor-ab-local-default/rpn-b0-v1-best-screening.json` | 已完成，保留对照证据 |
| RPN 候选预算对照 | `scripts/sweep_b0_rpn_budget.py`、`training/b0_rpn_budget.py`、`output/baseline/short_runs/anchor-ab-local-default/rpn-budget-local.json` | 已完成，保留复用和对照证据 |
| B0 回归测试 | `tests/test_b0_checkpoints.py`、`tests/test_b0_data.py`、`tests/test_b0_evaluation.py` | 保留，覆盖断点、划分和评价流程 |
| RoI 真值框诊断 | `scripts/diagnose_b0_roi.py`、`training/b0_roi_diagnostic.py` | 已生成，72 张真实样本验证通过，保留复用 |
| RoI 真值框诊断结果 | `output/baseline/short_runs/anchor-ab-local-default/roi-b0-v1-best.json` | 已完成，含逐图分数和 IoU，保留诊断证据 |
| 预训练 B0 接入验证 | `config/b0_pretrained.yaml`、`models/detector.py`、`scripts/train_b0.py`、`training/train_b0.py` | 已验证来源、主干加载和检测头反向更新，保留复用 |
| 预训练 B0 初始化权重 | `.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth` | 已下载并校验，保留为新训练的输入 |
| 预训练 B0 真实样本验证 | `output/baseline/short_runs/b0-imagenet-v2-preflight.json` | 已清理（2026-11-21）；结论保留在实验记录 |
| 预训练 B0 正式运行 | `output/baseline/runs/b0-imagenet-v2/` | `best.pt/last.pt` 已清理（2026-11-21）；保留指标和诊断报告 |
| 预训练 B0 RoI 对照诊断 | `scripts/diagnose_b0_roi.py`、`output/baseline/runs/b0-imagenet-v2/roi-meta-val.json` | 已完成，逐图确认与旧 RoI 诊断为同一批 72 张样本，保留 |
| VisA 分辨率与 RoI 对照 | `scripts/diagnose_b0_roi.py`、`training/b0_roi_diagnostic.py`、`output/baseline/runs/b0-imagenet-v2/roi-visa-resolution.json` | 已完成，保留固定 B0 权重和 Top-50 下 `256/512` 与 `320/640` 的对照结果 |
| VisA 分辨率反序复测 | `output/baseline/runs/b0-imagenet-v2/roi-visa-resolution-reverse.json` | 已完成，检测及 RoI 汇总指标重复一致，保留两次计时 |
| B0 共享几何预处理回归 | `data_proc/detection_geometry.py`、`models/detector.py`、`tests/test_b0_geometry.py` | 13 项 B0 回归通过，其中 4 项覆盖等比缩小、右下填充、坐标还原及旧配置兼容性。保留复用 |
| 历史 B0 共享预处理入口检查 | `scripts/train_b0.py`、`training/train_b0.py` | 旧版只读验证通过，核对了预处理配置、34 个 Meta-Train 产品族、18 条 Meta-Val Episode 及首轮抽样 |
| B0 输入尺度 GPU 实测与配对短训 | `doc/archive/b0_scale_comparison/`、`output/baseline/short_runs/b0-scale-comparison-20261120-r1/metrics.json` | 已完成。`1024/1536` 通过真实 VisA 图预检，两组各训练 192 步，均评价同一批 837 张 Query。保留结果，旧入口和配置快照按历史复现需求处理 |
| B0 输入尺度实测首次启动 | `output/baseline/short_runs/b0-scale-comparison-20261120/metrics.json` | 已清理（2026-11-21） |
| B0-V3 协议与 RPN 匹配回归 | `config/b0_v3.yaml`、`models/detector.py`、`tests/test_b0_geometry.py`、`tests/test_b0_matching.py` | 18 项通过，覆盖几何、混合相似度、实际 RPN 标签和旧配置拒绝。保留复用 |
| B0-V3 正式入口和 GPU 试跑 | `scripts/train_b0.py`、`training/train_b0.py`、`output/baseline/runs/b0-v3-pilot-20261120/` | 试跑权重已清理（2026-11-21）；保留 `metrics.json` 与正式入口代码 |
| B0-V3 冒烟入口 | `scripts/smoke_detector.py`、`training/baseline.py`、`output/baseline/smoke_v3_metrics.json`、`doc/baseline_smoke_v3.md` | 已清理（2026-11-21）；结论保留在实验记录 |
| B0-V3 正式训练与结果评审 | `output/baseline/runs/b0-v3/best.pt`、`output/baseline/runs/b0-v3/last.pt`、`output/baseline/runs/b0-v3/metrics.json` | 已完成 12 轮、18,429 步，第 12 轮的六产品宏平均 AP50 为 20.36%。保留正式对照权重、续训断点和评估记录 |
| θ₀ 折内入口检查 | `scripts/train_theta0.py`、`training/theta0.py`、`config/theta0.yaml` | 五折及 fold 0 小跑的只读检查通过。各折训练族数为 27、27、27、27、28，与 OOF 目标、Meta-Val、Outer Test 分离。后续小跑预计写入 `output/meta_transfer/theta0/fold_0/pilot-20261121/` |
| 四模块 Δ 隔离检查 | `scripts/train_transfer_delta.py`、`training/transfer_delta.py`、`config/transfer_delta.yaml` | CPU 校验通过，83 个参数张量均有唯一归属，差分可重放。单源 GPU 小跑依赖 fold 0 的 θ₀，预计写入 `output/meta_transfer/delta/fold_0/mvtec-bottle/pilot-20261121/` |
| FOMAML RoI 与 fold 0 联通试验 | `scripts/train_theta0_fomaml.py`、`training/theta0_fomaml.py`、`training/fomaml_roi.py`、`data_proc/fomaml_episodes.py`、`config/fomaml.yaml` | 已完成真实 GPU 验收。监督 θ₀ 6 步，FOMAML 1 步内更新和 1 步外更新，四个 Δ 各 2 步。确认 FOMAML 权重只改动 RoI 预测头的四个张量，83 个张量在 Δ 四模块中互斥。结果在 `output/meta_transfer/theta0/fold_0/verify-fomaml-20261121/`、`output/meta_transfer/theta0_fomaml/fold_0/verify-fomaml-20261121/`、`output/meta_transfer/delta/fold_0/mvtec-bottle/verify-fomaml-20261121/` |
| fold 0 用户复跑与正式训练结果核查 | `output/meta_transfer/theta0/fold_0/fold0-pilot-01/`、`output/meta_transfer/theta0_fomaml/fold_0/fold0-pilot-01/`、`output/meta_transfer/delta/fold_0/mvtec-bottle/fold0-pilot-01/` | 用户小跑完成。6 步监督、1 次元更新及四模块各 2 步，可复现前次联通验收 |
| fold 0 正式监督 θ₀、FOMAML 与单源 Δ | `output/meta_transfer/theta0/fold_0/fold0-1w5s-01/`、`output/meta_transfer/theta0_fomaml/fold_0/fold0-1w5s-01/`、`output/meta_transfer/delta/fold_0/mvtec-bottle/fold0-1w5s-01/` | 已核对两份初始化与四份 Δ 的权重、冻结折和文件哈希。监督 12 轮 18,432 步，FOMAML 3 轮 243 次外更新，单源验证每模块 2 步。保留作为留出评价输入 |
| fold 0 留出配对评估首次运行 | `output/meta_transfer/holdout/fold_0/fold0-paired-01/metrics.json` | 已清理（2026-11-23）。成功复跑在 `fold0-paired-02/` |
| fold 0 留出配对评估 | `scripts/eval_meta_holdout.py`、`training/holdout_evaluation.py`、`training/holdout_inputs.py`、`training/holdout_features.py`、`config/holdout_eval.yaml` | 2026-11-21 GPU 评估完成。7 个留出产品族、21 条固定 `1w5s` Episode、6 个权重方案均完成适配前后评分，四模块各有 21 条有效 (U) 配对。已核对源代码与权重哈希、Query 统计量和缓存推理一致性。保留 `output/meta_transfer/holdout/fold_0/fold0-paired-02/metrics.json` |
| fold 0 `mvtec:bottle` Δ 步数对照 | `scripts/train_transfer_delta.py --steps`、`scripts/eval_meta_holdout.py`、`fold0-1w5s-01` 的监督与 FOMAML `last.pt` | 已完成。2 步沿用 `fold0-paired-02`；5 步结果在 `output/meta_transfer/holdout/fold_0/fold0-steps-5b/metrics.json`；10 步结果在 `output/meta_transfer/holdout/fold_0/fold0-steps-10/metrics.json`。空目录 `fold0-steps-5/` 已清理（2026-11-23） |
| 检测对齐损失多框定位 | `tests/test_fomaml_loss.py`、`training/fomaml_roi.py` | 已覆盖两个真实框的 GIoU。失败空目录 `output/meta_transfer/theta0_fomaml/fold_0/fold0-detloss-v1/` 已清理（2026-11-23）。成功权重在 `fold0-detloss-v1b/` |
| fold 0 固定 Null proposal 评价 | `scripts/eval_meta_holdout.py`、`fold0-detloss-v1` 监督权重、`fold0-detloss-v1b` 的 FOMAML 与 `realiad:audiojack`、`visa:candle` 两步 Δ | 已完成。audiojack 固定候选在 `output/meta_transfer/holdout/fold_0/fold0-detloss-v1b-audiojack-fixed/metrics.json`，candle 在 `fold0-detloss-v1b-candle-fixed-r1/metrics.json`。空目录 `fold0-detloss-v1b-candle-fixed/` 已清理（2026-11-23） |
| 缺陷分数口径与源产品采样 | `tests/test_fomaml_loss.py`、`tests/test_b0_evaluation.py`、`config/delta_sampling.yaml`、`training/fomaml_roi.py`、`training/transfer_delta.py`、`training/holdout_evaluation.py` | 已完成，未写权重。9 项损失与抽样测试、4 项评价测试通过。`realiad:audiojack` 只读核对：成对配置 2 个实物组、2 张图；`source_groups` 为 504 个实物组、2904 张图、0 次重复 |
| 效用协议低秩适配与指定模块 Δ | `config/utility.yaml`、`training/lora_adapt.py`、`training/holdout_evaluation.py`、`training/transfer_delta.py`、`tests/test_fomaml_loss.py` | 单产品两模块试跑已作废。耳机孔与蜡烛的 `fold0-u-*` 权重和评价在 2026-11-23 删除。完整任务改为四模块 |
| 创新点一完整任务入口 | `scripts/train.py innovation1`、`scripts/prepare.py`、`training/meta_transfer.py`、`training/theta0.py`、`training/b0_diagnostic.py` | 2026-11-23 收拢入口。第 0 折训练仍用运行名 `fold0-utility-m4`，结果写到 `output/meta_transfer/innovation1/fold_0/fold0-utility-m4/` |

## 主要输入依赖

| 测试 | 配置与输入 |
| --- | --- |
| B0 冒烟、有限标注审计 | `config/baseline.yaml`、`output/episodes/v1/episode_bank_meta_val.jsonl` |
| 锚框短跑 | `config/baseline.yaml`、`config/b0_short.yaml`、`output/splits/episode_group_assignment.csv` |
| 历史 V1 RPN 分段筛选 | 原运行使用 `output/baseline/runs/b0-v1/best.pt`、`output/baseline/short_runs/anchor-ab-local-default/metrics.json` |
| 历史 V1 候选预算对照、RoI 真值框诊断 | 原运行使用旧版 `config/baseline.yaml`、`output/baseline/runs/b0-v1/best.pt`、`output/episodes/v1/episode_bank_meta_val.jsonl` |
| 预训练 B0 | `config/baseline.yaml`、`config/b0_pretrained.yaml`、现有冻结 Meta-Train 和 Meta-Val |
| 预训练 B0 RoI 对照诊断 | `output/baseline/runs/b0-imagenet-v2/best.pt`、`output/episodes/v1/episode_bank_meta_val.jsonl`、旧 RoI 诊断 JSON |
| VisA 分辨率与 RoI 对照及反序复测 | `output/baseline/runs/b0-imagenet-v2/best.pt`、`output/episodes/v1/episode_bank_meta_val.jsonl`。使用与 `roi-meta-val.json` 中一致的 VisA 诊断样本 |
| B0 正式训练入口检查 | `config/baseline.yaml`、`config/b0_pretrained.yaml`、本地 ImageNet 初始化权重、冻结 Meta-Train 和 Meta-Val |
| 历史 B0 输入尺度 GPU 实测与配对短训 | `doc/archive/b0_scale_comparison/b0_scale_comparison.yaml.txt`、固定权重和数据划分哈希见历史报告 |
| B0-V3 正式入口和 GPU 试跑 | `config/baseline.yaml`、`config/b0_v3.yaml`、`config/b0_pretrained.yaml`、`.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth`、冻结 Meta-Train 索引和 `output/episodes/v1/episode_bank_meta_val.jsonl` |
| B0-V3 正式训练与结果评审 | 与 V3 试跑共用检测协议及冻结划分，正式训练覆盖 34 个 Meta-Train 产品族。比较使用 `output/baseline/runs/b0-imagenet-v2/metrics.json` |
| θ₀ 折内入口检查 | `output/splits/inner_oof_folds.json`、`config/b0_v3.yaml`、`config/b0_pretrained.yaml`、本地 ImageNet 初始化权重 |
| 四模块 Δ 隔离检查 | 同折 θ₀ 权重、冻结 Δ 源任务名单和物理组索引 |
| FOMAML RoI 与 fold 0 联通试验 | 同折监督 θ₀、本地初始化权重、`output/splits/inner_oof_folds.json`、`output/episodes/v1/episode_bank_oof.jsonl` 中允许训练族的子集、`config/b0_v3.yaml` |
| fold 0 正式监督 θ₀、FOMAML 与单源 Δ | `config/theta0.yaml`、`config/fomaml.yaml`、`config/transfer_delta.yaml`、`output/splits/inner_oof_folds.json`、`output/episodes/v1/episode_bank_oof.jsonl`。本折 7 个留出产品族的 21 条 Episode 用于后续独立评价 |
| fold 0 留出配对评估 | 使用 `fold0-1w5s-01` 的两份 `last.pt`、四份 `*.pt` 差分、其参数清单与指标文件，以及冻结的 fold 0 OOF Episode Bank |
| fold 0 `mvtec:bottle` Δ 步数对照 | `config/transfer_delta.yaml`、`fold0-1w5s-01` 的两份 `last.pt` 与已完成的 2 步 Δ、冻结 fold 0 OOF Episode Bank。新运行只增加 5 步和 10 步，样本仍是该配置抽出的一张正常图和一张缺陷图 |

分辨率更换前后的指标可用于描述整套基线的变化。检验分辨率或匹配方法的影响时，应固定权重做推理对照，或固定训练样本、初始化和步数做配对训练。模块增益使用同一检测协议下的新 B0 作对照。`doc/实验记录.md` 维护实验结论。清理完成后在本清单把对应条目标记为「已清理」，并登记日期。


| Feature 共同候选评价 | training/holdout_features.py、training/holdout_evaluation.py、scripts/eval_meta_holdout.py | 已完成 audiojack 和 candle。结果写入各自 holdout metrics.json，Feature 选择使用 common_proposal_delta_vs_null，Where 使用 proposal_summary 和最终 AP50 |
| 四模块加权 FOMAML | `config/fomaml.yaml`、`training/theta0.py`、`training/fomaml_roi.py`、`tests/test_fomaml_loss.py`、监督权重 `fold0-detloss-v1/last.pt` | 2026-11-23 已接通并验证。15 项测试通过，干运行 81 条任务、243 步。正式权重尚未训练，运行名 `fold0-fomaml-modules` |
| 在线条件化 FOMAML 评分复用 | `training/fomaml_roi.py`、`training/theta0.py`、`tests/test_fomaml_loss.py` | 2026-11-24 完成。MAML 环境 17 项测试通过，含分层缓存与原评分对照。未启动训练，未写 `output/meta_transfer` |
| 梯度草图预筛选与四模块留出加载 | `training/fomaml_roi.py`、`training/theta0.py`、`training/meta_transfer.py`、`scripts/train.py`、`tests/test_fomaml_loss.py` | 2026-11-24 完成。MAML 环境 20 项测试通过。`--prescreen-k` 默认 0，Feature/Where 才预筛。留出加载按四个模块的参数名核对。未启动训练，没有测速数字 |
| Meta-Val AP50 选模、预筛抽样审计和留出加载演练 | `training/theta0.py`、`training/fomaml_roi.py`、`scripts/train.py`、`tests/test_fomaml_loss.py` | 2026-11-24 完成。MAML 环境 26 项测试通过。新开关默认关闭或等于原行为。未启动训练，未做 GPU 评估 |
| FOMAML 阶段日志 | `training/theta0.py`、`tests/test_fomaml_loss.py` | 2026-11-24 完成。MAML 环境 27 项测试通过。每条任务打印进入和阶段。未启动训练 |
| FOMAML 外更新断点 | `training/theta0.py`、`scripts/train.py`、`tests/test_fomaml_loss.py` | 2026-11-24。`--resume` 从 `resume.pt` 的下一条任务继续。未启动训练 |
| 检索式记忆运算 | `config/retrieval_fomaml.yaml`、`training/retrieval_memory.py`、`tests/test_retrieval_memory.py` | 2026-11-24。签名、PCA、球面 K-means、TIES、动态 Top-K 和 γ 代理已单测。未接入训练循环，未启动训练 |
| 检索式经验库最小建库 | `training/experience_bank.py`、`scripts/train.py experience-bank`、`tests/test_experience_bank.py`、监督权重 `output/meta_transfer/theta0/fold_0/fold0-detloss-v1/last.pt` | 2026-11-24 完成。19 项单测通过。最小库在 `output/meta_transfer/experience_bank/fold_0/fold0-bank-min/`，4 条任务、16 张卡、θ 最大差 0。未接入 FOMAML 训练 |
| 检索式 FOMAML 接线 | `training/theta0.py`、`training/experience_bank.py`、`training/retrieval_memory.py`、`training/meta_transfer.py`、`scripts/train.py`、`tests/test_experience_bank.py`、`tests/test_retrieval_memory.py`、最小库 `fold0-bank-min` | 2026-11-24 完成接线检查。25 项单测通过，其中原记忆运算 12 项。一条真实 Episode 和一次卡片刷新通过；刷新目录已删除。未启动完整 FOMAML 训练 |
| FOMAML 默认检索 | `training/theta0.py`、`training/experience_bank.py`、`scripts/train.py`、`tests/test_experience_bank.py` | 2026-11-24。`fomaml` 默认读取当前折最新经验库，不再单独指定，启动不打印配置。当前最新库是 `fold0-bank-min`。未启动训练 |
| 缺陷模式采样、模块学习率和留出适应 | `config/mode_episode.yaml`、`data_proc/mode_episodes.py`、`scripts/prepare.py`、`config/retrieval_fomaml.yaml`、`training/experience_bank.py`、`training/theta0.py`、`training/meta_transfer.py`、`tests/test_mode_episodes.py`、`tests/test_experience_bank.py` | 2026-11-24。35 项单测通过。MVTec 清单 103 条，其中 57 条恰好 60/40。一条真实 Episode 的 α、γ、θ 分开更新，峰值显存 1681 MiB，适应耗时 13.53 秒。未启动完整训练，未计算留出 AP50 |
| epoch2 经验卡刷新 OOM 修复 | `training/experience_bank.py`、`training/retrieval_memory.py`、`training/theta0.py`、`tests/test_experience_bank.py`、运行目录 `output/meta_transfer/theta0_fomaml/fold_0/fold0-fomaml-mvtec-mode-e10/` | 2026-11-24。根因是刷新阶段 library Feature Δ、assemble/sketch 全量 unpack 与卡片单位向量同时驻留。已改为 spill library、packed trim/sketch、按 bin 拼卡落盘、增量续跑。单测 20+12 通过；复用已有 30 个 `experience_epoch_2/task_deltas` 完成拼卡，写出 `module_memory.pt`（49 卡，215s）。后续 `--resume` 已继续训练 |
| MVTec 模式检索 FOMAML 正式训练 | `scripts/train.py fomaml`、`fold0-fomaml-mvtec-mode-e10/`、`fold0-detloss-v1/last.pt`、`fold0-bank-mvtec-mode` | 2026-11-24 完成。早停于第 8 轮，恢复第 7 轮；best mean_query **0.304**（相对 e1 降约 64%）。464 步、约 2.61h、峰值显存 2205 MiB |
| 检索式留出（mvtec-mode-e10） | `scripts/train.py holdout`、`query_best.pt`+`experience_epoch_7`、监督 `fold0-detloss-v1/last.pt`、`output/meta_transfer/holdout/fold_0/fold0-mvtec-mode-e10-holdout/` | 2026-11-24 完成。Null AP50 0.1617，Borrow 0.1573，Δ -0.0045；7/21 条正、13/21 负 |
| 模块效用门控与留出读数 | `config/retrieval_fomaml.yaml`、`training/experience_bank.py`、`training/meta_transfer.py`、`tests/test_experience_bank.py` | 2026-11-25。相似度低于 s0 不注入；Support 一阶点积非负的块不注入。留出记录每块 γ、s_max、s0、⟨g,B⟩、‖αg‖ 与借用幅度。单测 23+12+4+5 通过。`--dry-run` 确认仍是 mvtec_mode_v1、每轮 58 条、8 族、库 `fold0-bank-mvtec-mode`。正式训练写入 `output/meta_transfer/theta0_fomaml/fold_0/fold0-fomaml-utility-e10/` |
| 训练结束后自动留出 | `config/fomaml.yaml` 的 `holdout_after_train`、`training/theta0.py`、`scripts/train.py fomaml` | 2026-11-25。正式训练在释放运行锁并写完 `last.pt` 后调用已有 `run_holdout`。留出目录为 `output/meta_transfer/holdout/fold_0/<训练名>-holdout/`。试跑和 `--dry-run` 不触发 |
| 拼卡后删除全量任务差 | `training/experience_bank.py` 的 `_discard_task_deltas`、`tests/test_experience_bank.py` | 2026-11-25。建库和刷新在卡片核对通过后删除 `task_deltas/`。已删试建库 `fold0-bank-min`，以及续跑种子库 `fold0-bank-mvtec-mode/task_deltas`。保留该种子库的 `cards/` 与 `module_memory.pt` |
| 效用训练早停与衰减留出 | `fold0-fomaml-utility-e10/`、`training/checkpoints.py` 原子写重试、`training/experience_bank.py` 的 `attach_first_order_ratio`、`training/meta_transfer.py` 留出 K=0/K=1/R | 2026-11-25。训练早停 e8→恢复 e7（best query 0.2828）；终写 metrics 曾 WinError 5，已加重试并补字段。留出运行名 `fold0-fomaml-utility-e10-holdout`，产物 `output/meta_transfer/holdout/fold_0/fold0-fomaml-utility-e10-holdout/metrics.json`。成员 Δ 范数因 `task_deltas` 已删标未测 |
| 强制注入强度扫描（单次诊断） | `scripts/diagnose_borrow_strength.py`、`output/meta_transfer/holdout/fold_0/_tmp_borrow_strength/` | 2026-11-25 **已清理**。结论见 `doc/实验记录.md` |
| 条件化知识诊断（拆分/兼容/效用） | `scripts/_force_borrow_lib.py`、`diagnose_feature_split.py`、`diagnose_module_compat.py`、`diagnose_utility_record.py`；`output/meta_transfer/holdout/fold_0/_tmp_knowledge/` | 2026-11-25 **已清理**（脚本+产物）。结论见 `doc/实验记录.md`。`evaluation.py` 保留 `ap75` 字段 |
| 计算图依赖感知条件化迁移 | `training/transfer_policy.py`、`training/experience_bank.py`、`training/fomaml_roi.py`、`training/retrieval_memory.py`、`training/theta0.py`、`training/meta_transfer.py`、`config/fomaml.yaml`、`config/retrieval_fomaml.yaml`、相关单测 | 2026-11-25。五功能组；软 Null；上游条件化；显式 `--experience-bank`；验收见 `tests/test_conditional_transfer.py`。旧库已清理 |
| 条件化迁移验收与建库冒烟 | `tests/test_conditional_transfer.py`；建库 `fold0-bank-5module-smoke` | 2026-11-25 **已清理**。验收单测、冒烟库与产物已删；结论见实验记录 |
| 上游卡片签名嵌入 v2 | `training/transfer_policy.py`、`experience_bank.plan_module_borrow` | 2026-11-25。上游为软混合簇中心嵌入 + ρ + Null（`conditional_transfer_v2`）。旧 γ/β/s0、整任务不借与 v1 兼容分支已从代码剔除 |
| 条件化迁移决策优化 v3 | `training/transfer_policy.py`、`experience_bank.py`、`fomaml_roi.live_detection_loss_parts`、`config/retrieval_fomaml.yaml`、`tests/test_transfer_policy_v3.py` | 2026-11-25。历史效用进选卡；Null/ρ 分离；Backbone/RoiFeature ρ∈[0.1,0.3]；职责分项+整体代理；单卡/组合效用分账。正式训 `fold0-fomaml-conditional-v3-e10` |
| v3 收尾覆盖断言 | `training/theta0.py` | 2026-11-26。e10 训完后误用整折 θ₀ 27 族做覆盖检查；已改为本轮 `episodes` 任务族。`--resume` 已写出 `last.pt` |
| 留出 Null 对照开关 | `scripts/train.py holdout`、`meta_transfer.run_retrieval_holdout`、`holdout_borrow_plan` | 2026-11-26。`--soft-null`、`--null-eval-threshold`；用于 v3 无借用对照，不改权重 |
| v3 正式 soft Null 留出 | `config/retrieval_fomaml.yaml` `holdout_null_mode: soft`；`holdout --discrete-null` 仅诊断；产物 `fold0-v3-holdout-soft-official` | 2026-11-26。默认 soft；记录 Null/卡片权重/ρ/注入范数；补 AP75；按 episode 固定种子核对 K1 |
| 条件化迁移 v4 反事实效用 | `POLICY_KIND=conditional_transfer_v4`；`apply_counterfactual_policy`；删 FO `apply_gamma_proxy`；`tests/test_transfer_policy_v4.py` | 2026-11-26。U=L_null-L_borrow 更新 ψ；不兼容 v3 决策权重；新 run-name 重训。**已被 v5 取代** |
| 条件化迁移 v5 模块信用/硬拒借 | `POLICY_KIND=conditional_transfer_v5`；`module_leave_one_out_utilities`；硬 z+STE；去 rho_floor/strength_boost；`ApUtilityHead`；`tests/test_transfer_policy_v5.py`；`config/retrieval_fomaml.yaml` | 2026-11-26。正式训 `fold0-fomaml-conditional-v5-e10`（B−K1=+0.0067）。**已被 v5.1 取代**。2026-11-27 磁盘清理：删 v3/v4/utility/conditional-e10 整目录及 v5 的 `experience_epoch_1..9`、`module_memory_parts`、`resume.pt`；保留 `last.pt`/`query_best.pt`/`metrics.json`/`experience_epoch_10`。`theta0_fomaml/fold_0` 约 97GB→1.9GB |
| FOMAML 落盘只留当前经验库 | `training/theta0.py`：`_prune_old_experience_epochs`、`_discard_module_memory_parts` | 2026-11-27。每轮刷新后删旧 `experience_epoch_*`；检索式结束后不保留 `module_memory_parts`/`resume.pt`。检测器仍只写 `last.pt`+`query_best.pt` |
| 条件化迁移 v5.1 任务条件 Null / Add-One | `POLICY_KIND=conditional_transfer_v51`；Null mask-mean+task∥module∥upstream；`force_close_prob`+下游重规划；`tests/test_transfer_policy.py` | 2026-11-27。正式 run-name：`fold0-fomaml-conditional-v51-e10`。留出 B−K1=+0.0102。**已被 v5.2 取代** |
| v5.1 轻量化清理 | 删 soft-null CLI/死职责分项/`rho_floor`；合并策略单测；holdout 只留 v5 基线 | 2026-11-27 **已清理**：`test_transfer_policy_v5.py`/`v51.py`；15 个过期 holdout 目录（保留 `fold0-fomaml-conditional-v5-e10-holdout`）。结论见实验记录 |
| v5.1 ρ/卡条件效用探针 | `module_loo.rho_probes`/`card_probe`；`module_rho_and_card_probes`；`rho_probe_policy_loss`/`card_probe_policy_loss`；`tests/test_transfer_policy.py` | 2026-11-27。每步对 LOO 目标模块轮换 1 档 ρ + 1 张卡；不重建经验库、不改检测器 |
| v5.1 ρ/卡相对排序 + AP 隔离 | `rho_pairwise`/`card_pairwise`；`rho_pair_policy_loss`/`card_pair_policy_loss`；`utility_ap_sign_agreement`；`ap_utility.every_n_steps=0` | 2026-11-27。同任务配对+噪声死区；双向排序单测；AP 不进主损失 |
| 条件化迁移 v5.2 Null 校准 / 卡锐化 | `POLICY_KIND=conditional_transfer_v52`；`null_sign_policy_loss`；`card_temperature`/`card_pair_loss_weight`；`tests/test_transfer_policy.py` | 2026-11-27。针对留出 null_p≈0.49 全注入；不重建经验库。正式 run-name：`fold0-fomaml-conditional-v52-e10`。**已被 v5.3 取代** |
| 条件化迁移 v5.3 一阶对齐 / 日志闸门 | `POLICY_KIND=conditional_transfer_v53`；`first_order.*`；`card_support_align_features`；`attach_dense_first_order_labels`；`first_order_gate_report`；监督默认关 | 2026-11-28。不重建经验库；先 1 epoch 日志闸门 `fold0-fomaml-conditional-v53-e1-loggate` |
| v5.3 模块白名单一阶监督 | `supervise_modules`；`corr_min_cards`；`fo_supervises` | 2026-11-28。闸门后仅 Backbone/RoiFeature 开稠密监督；正式 `fold0-fomaml-conditional-v53-e10` |
| 条件化迁移 v5.4 Backbone 分项一阶/注入否决 | `POLICY_KIND=conditional_transfer_v54`；`first_order.label_parts`/`inject_parts_gate`；`gate_inject_by_parts_fo`；兼容加载 v53 | 2026-11-29。留出分项否决误用 Query 梯度属协议泄漏，已被 v5.5 废止 |
| 条件化迁移 v5.5 精确门控 / 卡效用回写 / Meta-Val 选模 | `POLICY_KIND=conditional_transfer_v55`；`exact_gate.*`；`support_parts_gate`；`credit_card_utilities`/`persist_card_utilities`；`retrieval_val_arms`；`--no-borrow`；兼容加载 v53/v54 | 2026-11-29 已跑 `fold0-fomaml-conditional-v55-e10`（patience=1 误早停于 e3，选中 e2）：K0=0.1646 / K1=0.2290 / Borrow=0.2344（B−K1=+0.0054，AP75 −0.0025），三臂绝对值新高但 `p_null` 退化为常数（std=0.0005） |
| 条件化迁移 v5.6 轻量化双路门控架构 / 分模块 ρ 上限 / θ-ψ 步调解耦 | `POLICY_KIND=conditional_transfer_v56`；`ConditionalTransferMLP` 低维归一化直通 + 压缩上下文；`rho_max_by_module`（Backbone=0.12）；`outer_lr_min_ratio=0.2` 余弦衰减；`early_stopping_patience=3`；`exact_gate.loss_weight=2.0`、`fo_gate=0`、`policy_adam_lr=0.003`；拆出 `bank_storage.py`/`bank_plan.py` | 2026-11-30 已跑 `fold0-fomaml-conditional-v56-e10`（e3 因 `borrow_rate=0.017` 早停，选 e2：K0=0.1548 / K1=0.2076 / Borrow=0.2076，21/21 全拒）与公平对照 `fold0-fomaml-noborrow-v56-e10`（选 e1，e4 早停：K0=0.1773 / **K1=0.2734** 创历史新高）。证明联训噪声污染底座，下一步改为两阶段解耦 `--freeze-theta` |
| 条件化迁移 v5.7 分项门控扩展 / 分模块 null / 稀疏选卡 / ψ 累积 | `POLICY_KIND=conditional_transfer_v57`；`label_parts` 扩 Class/Roi/Box；`null_head` 每模块独立输出；`card_sparse_top_k=2`；`policy_grad_accum_steps=5`；冻结模式关卡效用回写+跳过 FO 反传；兼容加载 v56 | 2026-11-30。针对 freeze-v56-e8：B−K1=+0.0040 但非 capsule 净亏、loss↓AP↓=9/21。正式 run-name：`fold0-fomaml-freeze-v57-e8` |
| 固定 θ 析因诊断 | `training/factorial_diag.py`；`holdout --factorial --eval-split meta_val|holdout --factorial-temperature`；`tests/test_factorial_diag.py` | 2026-12-01。用检查点 logits/ρ 重算增量，不乘 z。20 变体：头模块子集、浅层单开、ρ×0.5/×2、Top-1。Meta-Val 决策，留出只报告。结果见实验记录：两边排序相反，不按留出打开 Backbone |
| 条件化迁移 v5.8 锁浅层 / 幅度只学 ρ / 退回 4 卡 | `POLICY_KIND=conditional_transfer_v58`；`locked_modules`；幅度项 `rho` 停门控；`card_sparse_top_k=0`；`borrow_rate_max=1`；加载 v56/v57 时卸锁 | 2026-12-01。`fold0-fomaml-freeze-v58-e8` 第 1 轮 `borrow_rate=0.075` 早停。留出 K0=0.1773 / K1=0.2734 / Borrow=0.2738（B−K1=+0.0003），21/21 只注入 Box |
| 旧检索权重清理 | `output/meta_transfer/theta0_fomaml/fold_0/` 中 v5–v5.8 的 `experience_epoch_*`、`module_memory_parts`、`resume.pt` 和除 noborrow 外的 `last.pt`/`query_best.pt`；`delta/` 下旧 `.pt` | 2026-12-01 已清理约 32.9 GB。保留各目录 `metrics.json`、共享库 `fold0-bank-5module-v1`、监督 `fold0-detloss-v1/last.pt`、初始化 `fold0-fomaml-noborrow-v56-e10` 的 `last.pt`/`query_best.pt` |
| P0 坐标探针 | `training/coordinate_probe.py`；`holdout --coordinate-probe`；`tests/test_coordinate_probe.py` | 2026-12-01。Meta-Val 18 条：直接相加约 0，只翻译分类头 +0.0173。Support 留一 AUC 与「翻译是否高于 K1」同序 0.769，臂之间同序 0.200。求解函数已并入 `coordinate_translate.py` |
| 条件化迁移 v6 坐标转换 | `POLICY_KIND=conditional_transfer_v6`；`training/coordinate_translate.py`；`translate.*`；`prior_modules: [Class]`；`locked_modules: [Where, Box]`；留出四臂；`tests/test_coordinate_translate.py` | 2026-12-01。不加载 v5.6–v5.8 决策权重。门控标签改为翻译后 Query ΔAP50，死区 0.005，负类再乘 3。φ 用 Query 间隔损失更新。正式训练尚未开始 |
| v6 训练前核对 | `--freeze-theta` 强制 `--init-checkpoint`；Class 固定 top-1 先验、β 初值 0.5、φ 第 1 轮暖身；K1+仅对称化；中性经验库特征；φ 延后 step；`--v6-diagnose` | 2026-12-01。底座为 `noborrow-v56-e10/query_best.pt`（α≈0.0098–0.010）。单测通过。未跑 8 轮。P0 翻译回归仍走 `holdout --coordinate-probe` |
| v6 ψ 初值 / 借用率警告 / R 负框对比 | `null_p_init=0.40`；`borrow_rate_stop=false`；`policy_grad_accum_steps=2`；`translate.negative_keep`；`holdout --compare-negative-keep` | 2026-12-01。训练默认 random 截断。未跑 8 轮。先复现 P0 再对比 hard_first。**已被当日后续梳理取代：0.50 / accum=5 / 等量替换** |
| v6 ψ 学机会 / 等量替换 / 流程梳理 | `null_p_init=0.50`；`policy_grad_accum_steps=5`；`next_probe_kinds` 按模块交替；`epoch_borrow_report` 只计 BB/Roi 自主决策；`--compare-negative-keep` → `trans_equal` | 2026-12-01。① P0 三个数复现。② 族宏 B−A=+0.0035。训练仍 random。未开 8 轮 |
| V6 首轮第 2 轮 / Class 先验核对 | `query_best` epoch=2；留出 K1+Trans 与 Borrow 共用 Class Top-1 | 2026-12-02。早停于第 5 轮。留出上游 0/21，两臂 AP 相同是因为都读了 Class 卡。`--phi-pair-ablation` 再拆仅 Class 与强制上游 |
| H1 冻结 P0 φ + 对称幅度门控（阶段 0–2） | `training/coordinate_translate.py`、`transfer_policy.py`、`experience_bank.py`、`meta_transfer.py`、`theta0.py`、`scripts/train.py`、`config/retrieval_fomaml.yaml`；单测 `test_coordinate_translate` / `test_transfer_policy` / `test_experience_bank` / `test_coordinate_probe` | 2026-12-02。`learn_phi=false` 精确端点表达（λ=1/β=1/pos_w=1/hard_frac=0/random）；`exact_gate.weight_mode=magnitude`（`min(|U|,0.10)/0.02`，正负对称、去 3× 拒借）；Meta-Val 与留出补齐固定 Top-1 BB 四臂、5 族 bootstrap/LOO 与固定三臂缓存复用；`--patience` 支持。95 个单测（15+46+25+9）全部通过 |
| H2 联合配对探针（前置核对） | `holdout --joint-pair-probe`；`joint_pair_arm_specs` / `summarize_joint_pair`；`tests/test_coordinate_probe.py` | 2026-12-02。9 格完整方案（BB×Roi 前两张+不借），固定 Class+Trans/ρ=0.1。门槛：产品宏 `oracle_joint−oracle_single≥0.01` + Roi 名次反转。单测 11 项通过。v2 口径对齐后 `worth=False` |
| H2 五选一单模块方案 | `package_select`；`package_log_probs` / `package_select_loss` / `apply_package_choice`；训练跳过 LOO/exact_gate；Meta-Val/留出硬选一套 | 2026-12-03。配置已开。单测 47+11 通过；dry-run 通过。正式 run-name：`fold0-h2-package5-e8` |


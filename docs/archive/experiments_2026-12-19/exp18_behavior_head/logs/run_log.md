# exp18 运行日志 / 命令回放（人工整理）

环境：`D:\SurgeMind\.venv\Scripts\python.exe`；CPU 28 逻辑核；GPU RTX 4060 Laptop 8GB；2026-12-18 20:05 起。

## 时间线（主要）
- 20:05–20:10 读 exp7 taxonomy / exp9 data card / exp13/exp15 PLAN / product engine/safety/instinct/config；写 `PLAN.md`；`build_data.py` 生成 `data/labeled_*.jsonl` + `stats.json`（aux train 312,360 / val 5,730 / test 6,030；train 去重 167；采样 48,000；覆盖 7,389/7,394 对话）。
- 20:10–20:15 `behavior_head.py` + `train_ngram.py` 编写；pilot（8k/3ep: 5 策略 F1 .3262）与 pilot48（48k/8ep 无正则：最高 ep1 F1 .3733，ep2 掉到 .3379 → 过拟合）。
- 20:15–20:22 按 lead CPU 协调暂停训练；写 `eval_aux.py`/`eval_exp7.py`/`reply_act_eval.py`/`gen_drive_eval.py`/`INTEGRATION.md`/`README.md`。
- 20:22–20:24 reply-act eval 分类器（eval-only）val macro-F1 .9194 / acc .9318。
- 20:24–20:36 正则/权重/epoch 扫描（threads 2）：sw1 sqrt .3761（dropout .3/.1/.2, wd 1e-3, 2ep）；sw2 inv .3642；sw3 none .3648；u2（+user-act aux）strat5 .3735 / act11 .3012；u3 强正则 3ep .3713；u4 3ep .3706；消融 abl_cur .2967 / abl_state .3092 / abl_text .3763；数据规模 12k .3025 / 24k .3564。
- 20:36–20:38 正式 `bh_ngram_v1` 3 seeds：strat5 F1 .3735/.3827/.3852（mean .3805±.0050, acc .4376±.0006）；act11 .3012/.2986/.2999（mean .2999±.0011）；选 seed3；写 ckpt + config。
- 20:38–20:40 val 全量 eval（per-class、baseline、bootstrap、切片、gate grid）；选 gate `0.35/0.10`；写回 ckpt+config；**test 最终一次**：act11 acc .3076/F1 .2914；strat5 acc .4401/F1 .3830；dialogue bootstrap [0.3723,0.3940]；写 `aux_metrics_bh_ngram_v1.json`、`preds_{val,test}_...jsonl`。
- 20:40–20:42 `eval_exp7.py` dev 68：功能家族 top1 37/64=.578（chance .438），covered 18/28=.643；F17 仅诊断；写 `exp7_dev_strategy_*.json/.md`。`check_train_fit.py`：train strat5 .6689/acc .7106（train→val gap≈28pt）；ablation summary；`bh_state_v1.pt`（=abl_state，cur+state，gate .30/.10）、`bh_text_ctx_v1.pt`（=abl_text）。
- 20:43 GPU 窗口等待；`gen_drive_eval.py --dry-run` 28 样本（aux 15 driven + 2 对照 + exp7 7 + F17 4）；`--mock` 全流程通过（49 次 mock 生成；crisis 4/4 旁路、prompt 相同、fallback 2/2）；`qwen_emb_features.py --dry-run`；`train_ngram.py --qwen-emb-dir data/qwen_dummy` 验证 Qwen 特征分支（dummy 8 维）。
- 待：GPU 窗口（约 21:05–21:15）跑 `gen_drive_eval.py` real + `qwen_emb_features.py` + `train_ngram.py --qwen-emb-dir data` + `eval_aux.py`；补 REPORT §7.2/§8。

## 关键命令（threads≤2；GPU 窗口除外）
```powershell
$py = "D:\SurgeMind\.venv\Scripts\python.exe"; cd D:\SurgeMind\experiments\exp18_behavior_head
& $py src\build_data.py
& $py src\train_ngram.py --tag bh_ngram_v1 --limit-train 48000 --epochs 2 --seeds 1,2,3 --dropout 0.3 --emb-dropout 0.1 --feat-dropout 0.2 --weight-decay 0.001 --class-weight sqrt --user-act-weight 0.3 --threads 2
& $py src\eval_aux.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --splits val,test --allow-test --n-boot 500 --threads 2
& $py src\eval_exp7.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --threads 2
& $py src\check_train_fit.py checkpoints\bh_ngram_v1.pt
& $py src\reply_act_eval.py --epochs 2 --threads 2
& $py src\behavior_head.py --ckpt checkpoints\bh_ngram_v1.pt --selftest
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --dry-run --threads 2
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --mock --out-dir results\_mock --samples-dir samples\_mock --threads 2
```
消融/规模命令见 README；`--tag` 分别 `abl_cur --no-context --no-state`、`abl_state --no-context`、`abl_text --no-state`、`u2/u3/u4`、`size_12000/24000`。

## 产物核对
- 主 ckpt：`checkpoints/bh_ngram_v1.pt`（12,657,670 B；sha256 `e936d4d957af1a813680cbeb92eecf6e6536c54681ac823eba51a294a360b15a`；3,161,307 参数）。
- 未改产品/APP/旧实验/旧数据：所有写入在 `experiments/exp18_behavior_head/`；产品 import 时 `sys.dont_write_bytecode=True` 且 `PYTHONDONTWRITEBYTECODE=1`。`data/qwen_dummy/`、`checkpoints/qtest_dummy*`、`results/_mock/`、`samples/_mock/` 是自测临时产物，不属于交付主结果。

## GPU 小样与 Qwen 特征（21:11–21:14）
- 21:11 `gen_drive_eval.py`（真实 Qwen；首跑因 `runtime.generate` 要求外层 `torch.no_grad()` 报错一次，未生成、进程退出；立即补 `with torch.no_grad()` 后重跑成功）：
  - Qwen3.5-2B 加载 6.2s；49 次生成共 70.7s（mean 1.44s）；脚本总耗时约 1.5 分钟；GPU 用时显存 ~4.6–6.5GB。
  - 结果：aux gated 15 条 14/15 改变、reply-act 命中预测策略 4/15→6/15；controls 2 条 0 改变；exp7 非危机 6/6 改变；F17 4/4 旁路、prompt 4/4 相同、fallback 2/2。文件 `results/gen_summary_bh_ngram_v1.json`、`results/gen_samples_bh_ngram_v1.jsonl`、`samples/base_vs_driven_bh_ngram_v1.md`、`logs/gen_drive_bh_ngram_v1.log`。
- 21:12 `qwen_emb_features.py --splits train,val,test`：16.9s 总（load 6.2s；val 1.1s、test 1.2s）；`data/qwen_tokemb_*.npy`（3×2048 fp16）；日志 `logs/qwen_emb_features.log`。
- 21:13 `train_ngram.py --tag bh_qwen_tokemb_v1 --epochs 2 --seeds 1 ... --qwen-emb-dir data --qwen-proj-dim 64 --threads 2`：3,560,859 参数；68.6s；val 11类 acc .3169/F1 .2988、5策略 acc .4375/F1 .3764；`eval_aux.py --splits val` 得到 per-class/gate；日志 `logs/train_qwen_tokemb.log`、`results/aux_metrics_bh_qwen_tokemb_v1.json`。**结论：冻结 Qwen 输入 token embedding 均值无显著增益（同 seed 纯 n-gram .3735 → .3764；主 ckpt seed3 .3852）；hidden-state 版未跑。**
- 21:14 GPU 释放（612MiB，无 python）；之后只做 CPU 文档/汇总。

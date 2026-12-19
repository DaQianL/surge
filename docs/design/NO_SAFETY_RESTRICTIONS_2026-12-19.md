# 安全限制关闭 + 新建会话行为（2026-12-19 19:50）

> 用户口径：“新建对话会怎么样，还有那个限制模式删掉吧，暂时不做任何安全限制，要想要限制的让后续开发者自己看着加”。

## 1) 新建对话会怎么样
- 点「＋ 新会话」或托盘右键「新建会话」（仅空闲时）：旧会话先走正常关闭/保存（history、coupled 快慢弦状态、self_talk、会话文件都留在 `product/surge_chat_v0/state/<旧会话id>/`），随后生成新的会话 id（`gui-YYYYMMDD-HHMMSS`）。
- 新会话：聊天区清空、独白区清空；**快弦/慢弦从零开始**（新场、新慢状态、tick 0；不是接着上一段弦）；历史为空、无旧记忆；self-talk 计数/冷却/候选清空。
- **新会话在你发出第一句话之前保持安静**（冷启动门控 `require_user_message=true`）：不会独白、不会主动开口；但弦在后台照常涨落。
- 你发出第一句话后：fast 开始从这段新对话记事实；self-talk 按弦涨落候选触发（想说就说；无需等 8s/无冷却/不限次数/命中即主动气泡）。
- 旧会话不会删：想回到旧会话，用 `start_surgemind.bat --conversation <旧会话id>` 启动（当前 APP 没有会话列表切换 UI；旧会话目录名就是 id）。
- 清空 APP 数据后，旧会话也不存在；新启动是 `gui_main` 全新会话。
- 新建时若正在生成/加载：按钮忽略；托盘“新建会话”会等空闲后再建（忙时提示）。

## 2) 关闭安全限制（自用实验版默认）
用户要求暂时不做任何安全限制，由后续开发者按需加回。**安全代码保留**（`surge_chat/safety.py` 未改），仅默认关闭：
- `product/surge_chat_v0/config/default.json`：`safety.enabled=false`、`humanlike.safety_enabled=false`、`string_core.safety_enabled=false`。
- 代码默认值：`smoke`/`HumanlikeConfig.safety_enabled=False`；legacy `ChatEngine` 的 `safety_cfg.get("enabled", False)`；harmful/健康缓冲门控改为 `safety_enabled and ...`；humanlike 后检 `elif safety_enabled:`；self-talk 的 crisis 跳过与有害建议后检由 `safety_enabled` 关闭；旧 `--string` 的 harmful 后检也加 `cfg.safety_enabled` 门控。
- 行为变化：不做危机识别/安全固定回复、不做第三方安全提示、不做健康主题缓冲/有害建议后检/替换、不因安全跳过记忆或 FiLM、不弹安全 notice；界面 pill 从「PRODUCT · 产品保守档」改为「SurgeMind · 实时档（无安全限制）」，并注明“当前自用实验版未启用安全护栏/内容限制；后续开发者可按需加回”。
- **冷启动自言自语门控仍保留**（它不是安全限制）：用户说第一句前不独白；其余“想说就说”设置不变（`warmup_s=0,min_interval_s=0,max_per_minute=0,proactive_prob=1.0,trigger_boost=1.5,require_user_message=true`）。
- 未改：`surge_chat/safety.py`、产品旧安全测试文件（已随 product tests 清理）；app 里旧 safety UI 测试不再适用当前默认，保留为未来开发参考。

### 后续开发者如何加回（清单）
1. `config/default.json`：`safety.enabled=true`、`humanlike.safety_enabled=true`、`string_core.safety_enabled=true`。
2. 如需更强规则：在 `surge_chat/safety.py` 设计/更新规则与测试；代码里已保留 `detect_crisis`、`detect_harmful_advice`、`safe_crisis_reply`、`audit_crisis_reply`、`HEALTH_TOPIC_RE` 等入口与 safety record 输出；被 `safety_enabled` 门控的 4 处：humanlike turn 的 `harlmful_guard_mode/buffered`、humanlike 后检 `elif safety_enabled`、legacy ChatEngine 同名门控、old --string harmful 后检、self-talk crisis skip / harmful 后检。
3. 重新加回时请明确：是否绕过记忆/FiLM、是否缓冲流式、是否主动气泡也审、UI 如何提示；同步改 APP 欢迎语/边界说明与文档；不要默认把“安全固定回复”记成慢弦机制。
4. 测试：在 product/app 恢复安全专项 mock 测试（crisis/third_party/caution/健康建议/自伤）；真实安全触发未验证，不宣称安全保证。

## 验证（mock，隔离环境）
- 冷启动静置 9s：无 `self_talk.jsonl`、无独白；正常关闭 exit 0（门控保留）。
- 自动 2 条用户消息后静置：生成 1 条 `[独白 mock]`；`self_talk` 参数 `proactive_prob=1.0,min_interval_s=0.0,max_per_minute=0,warmup_s=0.0,trigger_boost=1.5,require_user_message=true`；`errors=[]`。
- 安全关闭后的记录：`safety.enabled=false`/`humanlike.safety_enabled=false`；无安全 notice/固定回复/后检替换（mock 下检查 session/auto 的 safety record；真实 Qwen 下由用户试）。
- 测试数据已再次清空（APP data 仅干净 gui_state；APP logs、product state/logs 空；无进程）；需重新双击 SurgeMind 加载新配置/新标签。

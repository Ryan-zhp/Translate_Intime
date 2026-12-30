# 设置架构与变动生命周期

## 目标

设置项必须只有一个配置模型、一个持久化入口和一个运行时变动登记表。新增设置时，默认只持久化、不自动碰正在运行的通道；只有明确登记运行时效果，才允许触发重建、重载或界面刷新。

## 分层

1. **模型层**：`src/models/config.py` 的 `AppConfigModel` 是唯一默认值、类型和范围校验来源。不要在 Qt 控件或业务模块重复定义默认值。
2. **登记层**：`src/core/settings.py` 的 `SETTING_REGISTRY` 为每个顶层字段登记分组、密钥属性和 `SettingEffect`。密钥字段由同一登记表提供给 keyring 持久化，未登记特殊效果的字段安全地按 `PERSIST_ONLY` 处理。
3. **映射层**：`src/gui/setting_bindings.py` 的 `SettingBinding` 显式描述“一个配置字段如何从控件读取、如何写回控件”。目前先覆盖字幕外观、音频设备和翻译模式；颜色选择器、模型、密钥、短语等保留专用编辑器，不强行表单化。
4. **草稿层**：设置页和快速设置只编辑界面草稿，不直接修改已生效配置。UI 通过 `read_fields()` 收集绑定字段，再用 `merge_config_updates()` 合并到完整配置，避免未显示字段被重置。
5. **差异层**：保存前通过 `config_changes(before, after)` 生成 `SettingsChangeSet`。脏状态、保存校验和运行时应用都使用同一份差异，不再各自比较字段。
6. **持久化层**：`save_config()` 负责密钥环、脱敏 JSON 和原子写入。任何保存失败都不能替换内存中的已生效配置。
7. **应用层**：`MainWindow._apply_saved_changes()` 根据登记的效果集合执行动作；具体动作仍由通道、字幕、快捷键和音乐模块负责，不能在设置模型中调用 Qt 或音频对象。

## 当前效果类型

- `PERSIST_ONLY`：只保存，适合暂未接入运行时的设置。
- `APPLY_LIVE`：保存后立即更新当前对象，例如转录记录开关。
- `RESTART_CHANNEL`：停止或丢弃当前引擎，让下次开启使用新设置。
- `RECONFIGURE_MIC`：使麦克风路由失效并要求重新开启。
- `REOPEN_OVERLAY` / `APPLY_OVERLAY_LOOK`：重建字幕窗口或更新外观。
- `APPLY_THEME`、`RELOAD_HOTKEYS`、`RECONFIGURE_MUSIC`、`SYNC_PHRASES`、`REFRESH_MODEL_STORAGE`：分别更新对应运行时模块。

## 新增设置项流程

1. 在 `AppConfigModel` 增加字段、默认值、校验和必要的旧配置迁移。
2. 在 `src/core/settings.py` 将字段加入合适的分组；如果保存后需要运行时行为，再加入对应 `SettingEffect` 组。
3. 在 `setting_bindings.py` 增加明确的 `SettingBinding`（若控件有特殊语义，使用自定义 `read/write`，不要依赖控件反射）。
4. 在 `_build_setting_bindings()` 的对应分组登记后，接入 `_load_config_into_ui()` 和 `_collect_config_from_ui()`；颜色、模型、密钥等专用编辑器继续走专用路径。
5. 如果字段需要立即生效，在 `_apply_saved_changes()` 增加一个小而明确的 effect 分支；不要再新增散落的字段集合。
6. 增加模型校验、脏状态、保存失败和运行时应用回归测试。

## 变动规则

- 页面切换、进入快速设置、关闭窗口前：统一走未保存决策（保存/丢弃/取消）。
- 保存顺序：收集草稿 → Pydantic 校验 → 业务校验 → 写入密钥环和 JSON → 替换内存配置 → 应用已登记效果。
- 运行时状态（例如字幕窗口可见性、设备重新枚举后的索引）可以即时保存，但不能把临时 UI 状态混入普通草稿。
- 新字段未登记运行时效果时，不得自动重启通道；这是一种有意的安全默认值。

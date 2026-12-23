# 本地识别和翻译：CPU 对照（2026-12-22）

**这是小样本工程测试，不是游戏实录榜单。** 测了 6 个识别型号和 3 个翻译型号，分别调用项目的识别和翻译后端，不经过声卡、VAD 分句、字幕窗口或扬声器。没有把两段耗时相加当作字幕延迟。没有测试 CUDA、显存、游戏帧率、双路争用、Hy-MT 7B、Qwen3-ASR 1.7B 或安装包。

## 选择建议

- **CPU 实时字幕先试 SenseVoice**。主测中文短句错误较少，英文也比双语 Zipformer 少漏句。只在意磁盘、内存和英文响应速度时可对照纯英 Zipformer。中英混说、有热词、要标点时可试 X-ASR，不能据此断言它更适合纯英文。
- **英文错词优先试 Qwen3-ASR 0.6B**，但要接受约 5 GiB 的进程峰值及更长加载时间。Whisper Turbo 在这台 CPU 上明显慢于实时，不适合一边打游戏一边反复识别半句话。
- **本地翻译**：资源紧张选 NLLB；在意游戏短句语义，先试 Hy-MT2 1.8B，再和 Hy-MT3 1.8B 对照。两者各有误译，样本不足以按版本淘汰上一代。严格离线应用模式仍用 NLLB；下文直接测试 Hy-MT 后端，不改变应用的离线策略。

## 方法

Linux，Intel i7-8700，Python 3.12，`OMP_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=1`，保留各后端自己的线程设置。sherpa-onnx 1.13.4、faster-whisper 1.2.1、CTranslate2 4.8.1、Transformers 5.14.1、PyTorch 2.9.1+cpu（Qwen）、llama-cpp-python 0.3.38（Hy-MT）。模型在隔离目录按清单核对大小和 SHA-256，推理进程禁网。逐个型号单独启动，按英文、中文依次各预热首句一次，随后每句各测一次。模型之间不并发，未隔离整机其他负载。对照值取同一轮串行复测，非多次挑最优值。详细计数和输入摘要见 [JSON](local-model-cpu.json)。

[自编语料](../tests/fixtures/local_dialogue.jsonl) 每个方向 10 句。主测用项目 MeloTTS 单一音色生成一份 WAV，所有可比型号共享同一份音频，未加噪、未开热词。识别以**合成前文字**为参考，合成器的误读、口音和分词都可能影响结果。英文本身只有 50 词，中文 62 字，一个词就改变英文错误率 2 个百分点。没有参考用户私有音频、历史字幕或配置。

## 识别结果

按每句编辑距离求和，再除以该语言的总参考词数 / 字数；错误越少越好。保留空结果，按整句删除计。统一全半角和大小写，忽略标点（保留英文词内撇号）；不做简繁、同音、数字等价替换，例如 `ten` → `10` 也算一次编辑。英文错语种的汉字不抹掉。RTF 为推理时间除以输入音频时间，小于 1 仅表示这一批整句解码快于播放。峰值是整个独立进程的 Linux 最大 RSS，包含运行库和加载峰值，不是仅模型权重或显存。

| 型号 | 英文 WER | 中文 CER | 英/中空句 | 英/中单句中位数 ms | 英/中 RTF | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| Zipformer 纯英 | 29/50 | — | 1/— | 121/— | 0.08/— | 203 |
| Zipformer 双语 | 43/50 | 20/62 | 5/0 | 141/122 | 0.10/0.10 | 336 |
| X-ASR | 29/50 | 5/62 | 0/0 | 405/353 | 0.27/0.28 | 338 |
| SenseVoice | 18/50 | 4/62 | 0/0 | 140/125 | 0.09/0.10 | 438 |
| Qwen3-ASR 0.6B | 11/50 | 10/62 | 0/0 | 815/766 | 0.57/0.61 | 4988 |
| Whisper large-v3 turbo | 11/50 | 16/62 | 0/0 | 6540/6477 | 4.38/5.27 | 2107 |

**不要只看均分。** `zh10` 的“别扔烟雾弹”在 X-ASR 和 SenseVoice 都丢了否定；`en02` 的两个敌人被 Turbo 识别为三个。另一套 eSpeak NG 合成音色（en-us / cmn，语速 155）下，Qwen 和 Turbo 的英文错误数分别变为 2 和 1，SenseVoice 中文变为 48/62，X-ASR（修复后）为 20/62。这说明音源对结论影响很大。调整默认路由前应换成经许可的多人录音和带游戏背景声的样本再测。

### 复测后修改

- X-ASR 每句话结束时向识别器补入零样本，不额外等待采集。MeloTTS 同批音频补 0.66 / 1.00 / 1.40 秒时，英文错误数为 31 / 29 / 29，中文为 10 / 5 / 5；eSpeak NG 分别为 23 / 18 / 18 和 25 / 20 / 20。1.00 秒能补回“队友”“炸弹”等句尾，代价为 MeloTTS 这次对照中约 50 ms 的额外解码中位耗时。另用 X-ASR 包内四段混说音频复查，三种设置输出一致，未将它们计入错误率。仅改 X-ASR，旧 Zipformer 仍补 0.66 秒。
- CPU 上的 Turbo 跳过未说完时的重复预识别，保留正常识别；按通道和实际选中的推理设备判断。这里只计整句推理，预览策略由回归测试覆盖，未测真实字幕收益。
- Qwen 在 CPU 不再传 `device_map`，避免只用 CPU 时依然需要 Accelerate。MeloTTS 的解压前校验更新为 [sherpa-onnx 发布页](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) 中 `vits-melo-tts-zh_en.tar.bz2` 的 SHA-256（167,218,472 字节，GitHub API 记录 2026-12-22 更新）；原有已解压目录仍可使用。

## 翻译结果

直接输入文字，不用识别结果、术语表、缓存或回退。每句要求 `checks` 中各组至少命中一个候选子串。**这是关键词检查，不是翻译准确率**；同义表达可能被扣分，反义或时态错误也可能通过。每方向仅 10 次，JSON 中的 P95 按最近秩取值，实际为该组最大值。Hy-MT 使用应用的采样参数，输出可能波动。

| 型号 | 英→中命中 | 中→英命中 | 英→中 / 中→英中位数 ms | 峰值 MiB |
|---|---:|---:|---:|---:|
| NLLB 600M INT8 | 9/10 | 6/10 | 284 / 341 | 1060 |
| Hy-MT2 1.8B Q4_K_M | 10/10 | 9/10 | 384 / 474 | 2062 |
| Hy-MT3 1.8B Q4_K_M | 9/10 | 9/10 | 379 / 537 | 1988 |

- NLLB 把“我们从左边绕过去”译成从左到右；“还有五秒就爆炸了”变成过去时，后一句仍通过了关键词检查。运行时 Transformers 提示分词器正则警告，本轮按应用原配置记录，未针对测试修改分词器。
- Hy-MT2 把“拆炸弹”译成移走炸弹；Hy-MT3 把“红桶”译成红色炮管，且“别扔烟雾弹”变成了不要布设烟雾弹。两代 1.8B 均未出现空译文。

## 在自己的机器复测

在仓库根目录的项目环境执行。先按需要在应用中准备模型，脚本不下载、不会读 GUI 配置，不会自动切换备选型号。非默认目录请先指定 `SOUNDFERRY_RESOURCE_DIR`。可直接提供自己录制的同句 WAV（16 kHz、单声道、PCM16，按 ID 命名，例如 `en01.wav`）；或仅生成一次合成语料。不要提交录音或逐句日志。

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
# 需要本地 MeloTTS；目标目录必须不存在。所有 ASR 复用同一目录。
python -m scripts.benchmark_local make-audio --audio /tmp/soundferry-dialogue
python -m scripts.benchmark_local zip-en --lang en --audio /tmp/soundferry-dialogue
for model in zip-zh-en x-asr sensevoice qwen-06 turbo; do
  python -m scripts.benchmark_local "$model" --audio /tmp/soundferry-dialogue
done
for model in nllb hy-mt2-1.8b hy-mt3-1.8b; do
  python -m scripts.benchmark_local "$model"
done
```

模型报告默认只输出摘要、计数、失败 ID、加载和推理耗时；显式加 `--show-outputs` 才在标准输出列出逐句结果。即使参数相同，MeloTTS 重新合成的波形也可能变化；本轮第二次生成的 20 段 PCM 均与首批不完全相同。应保留同一份 WAV，且仅比较同语言 `sha256` 相同的报告，摘要覆盖规范化的语料行与原始 PCM。加载计时从启动后端到就绪，不含脚本导入和前置清单检查。退出码 0 表示完成且无空结果，不代表零错误；1 表示有空结果；参数、文件或模型就绪检查失败为 2。游戏实录与配对帧时间另见[游戏报点评测](game-quality.md)。

## 补测：英文短句、双音色与合成干扰（2026-12-23）

[新增英文语料](../tests/fixtures/english_routes.jsonl) 不复用原 20 条，含否定、方向、人数、地点等 10 句，共 51 个参考词。用 FFmpeg 的 flite 合成 slt、awb 两种声音，各自复制一份叠加 5 dB 干扰。干扰为调幅和弦及三次衰减噪声脉冲，用整段 RMS 配平并防削波，不是真实枪声或游戏音乐。每种条件合计 102 个参考词，WER 按前文同一算法，未将数字词换成数字。每个模型一个进程，以第一条 slt 预热，再依次测四组；下方 CLI 便于按组复查，分进程复跑时各组会单独预热。没有经过 VAD、翻译或实时调度。

```bash
# 需要带 flite 的 FFmpeg。仅生成到不存在的新目录，不连接麦克风或下载模型。
python -m scripts.make_route_audio --out /tmp/soundferry-routes
for model in zip-en sensevoice qwen-06 turbo; do
  for voice in slt awb slt-mixed awb-mixed; do
    python -m scripts.benchmark_local "$model" --lang en \
      --corpus tests/fixtures/english_routes.jsonl --audio "/tmp/soundferry-routes/$voice"
  done
done
```

| 型号 | 干净 slt + awb | 加噪 slt + awb | 四组整句 RTF 范围 |
|---|---:|---:|---:|
| Zipformer EN | 13 + 2 = 15/102 | 18 + 5 = 23/102 | 0.088–0.093 |
| SenseVoice | 12 + 2 = 14/102 | 10 + 5 = 15/102 | 0.101–0.106 |
| Qwen3-ASR 0.6B | 4 + 0 = 4/102 | 4 + 0 = 4/102 | 0.546–0.563 |
| Whisper large-v3-turbo | 2 + 0 = 2/102 | 4 + 0 = 4/102 | 3.895–4.330 |

四组各自的输入摘要在四个模型间一致，均无空识别。Turbo 整句识别与全量应用回归有并行，RTF 只说明本次运行速度，不作受控速度排名；另一次没有并行回归的[双路实时测试](game-quality.md)也未能在窗口内给出英文定稿。Qwen 的两个 4/102 均来自 slt；例如加噪后把 guards 听成 bars。SenseVoice 和 Zipformer EN 在 awb 加噪时都把 three 听成 free。音色、合成器和短句选择会显著影响结果，不能外推到真人口音。参见[各组摘要与双路回放数据](english-routes-cpu.json)。

# pet_factory · 一张图生成 Q 版桌宠（Q版桌宠工坊）

输入一张二次元立绘 → 本地 SD 或图像大模型 API 生成 Q 版形象 → 派生动作帧（挥手 / 闭眼睡眠 / 跳跃 / 拖拽）→ 可交互的桌面宠物。

> **仓库范围**：本仓库只包含源码、文档与成果截图。`models/`（约 8 GB 权重）、`.venv/`、`data/`（生成产物与含 API Key 的 `data/settings/llm.json`）、`_work/` 已在 `.gitignore` 中排除，请按下方「模型」表自行下载权重并在界面中配置自己的 API Key。

## 效果截图

| 工坊总览 | 姿势挑选 |
| --- | --- |
| ![工坊总览](成果_桌宠工坊_界面总览.png) | ![姿势挑选](成果_工坊_姿势挑选页.png) |

| 框选眼睛（闭眼预览） | AI 姿势生成（wave / drag） |
| --- | --- |
| ![框选眼睛](成果_框选眼睛界面.png) | ![wave_drag](成果_桌宠wave_drag实测.png) |

| 桌宠对话 | AI 姿势候选对比 |
| --- | --- |
| ![对话](成果_桌宠对话窗口.png) | ![对比](成果_AI姿势_m3对比.png) |

## 快速开始

1. 准备 Python 3.11 与支持 CUDA 的 PyTorch，执行 `pip install -r requirements.txt`。
2. 按下方「模型」表把权重放到 `models/` 对应位置（默认从 hf-mirror 拉取）。
3. 双击 `启动桌宠工坊.bat`（或 `.\.venv\Scripts\python.exe app.py`）；如需 API 通道 / 对话，在右上角「API 设置」填入自己的 Base URL 与 API Key（仅保存到本机 `data/settings/llm.json`）。

## 打包成品：Q版桌宠工坊（`app.py`）

**启动**：双击 `启动桌宠工坊.bat`，或 `.\.venv\Scripts\python.exe app.py`。启动后当前 Q 版成品 `exusiai_stand` 会先出现在桌面右下角。

**一条完整流程**（界面里四步）：

1. **输入**：点击虚线框或把立绘拖进去；填角色名（可选：补充特征词、候选数 2–6、生成模式）。
2. **生成候选**：本地 chibi 底模出 2–4 张 Q 版图（默认「站立骨架锁定」= OpenPose stand + IP-Adapter，手臂垂在身侧；也可切「自由姿态」）。
3. **挑锚帧**：人工点选最像原图的一张（双击直接进下一步）——这一步决定「是不是同一个角色」。
4. **框眼睛 / 生成**：拖两个矩形框住左右眼 → 实时闭眼预览；点「生成桌宠并显示」即把五动作资产写进 `data/pets/<名字>/` 并在桌面弹出桌宠。不想闭眼可点「不闭眼，直接生成」。

所有动作仍是一张锚帧 + 程序化形变（idle 呼吸 / wave 摆动 / hop 六阶段 / sleep 闭眼慢呼吸 / drag 悬挂），一致性 100%。
也可以从右侧「已有桌宠」列表直接启动旧桌宠（含 `exusiai_stand`、`exusiai6` 等）。

**大模型对话 + 形象特征**：

- 右上角「API 设置」：填任意 **OpenAI 兼容**服务的 Base URL / API Key / 对话模型；要「看图提取形象特征」再填视觉模型（留空复用对话模型）。内置 OpenAI、DeepSeek、通义千问、智谱、Kimi、硅基流动、本地 Ollama 预设，可点「测试连接」。
- 生成桌宠后：若视觉模型可用，会用**原始立绘**自动提取形象特征档案 `character.json`（称呼 / 外形 / 性格 / 口吻 / 口头禅，保存到宠物目录）；不可用时用本地发色标签兜底，可在界面里手改。
- **右键点桌宠 →「和 XX 聊天…」**（或完成页「和 TA 聊天」）：独立聊天窗口，流式输出，人设由 `character.json` 注入。问它「你的头发/眼睛/衣服是什么样」会按档案里的形象特征用角色第一人称回答。聊天记录存 `chat.json`，可「清空」；「特征档案」可随时编辑，改完立即生效。
- 未配置 API 时也能生成桌宠，只是聊天窗口会提示去配置。

**新增文件**：`app.py`、`启动桌宠工坊.bat`、`pipeline/petbuild.py`（锚帧→五动作）、`pipeline/petgen.py`（任意图→Q 版候选 + 完整画幅抠图）、`pipeline/llm.py`（OpenAI 兼容流式对话 / 视觉特征 / 档案存取）、`player/workshop.py`（工坊向导）、`player/chat_window.py`（聊天窗）、`player/dialogs.py`（API 设置 / 特征档案编辑）、`player/ui_common.py`。
`player/pet_window.py` 的 `PetWindow` 新增可选参数 `on_chat=None`：传入回调后右键/托盘菜单顶部出现「和 XX 聊天…」；命令行 `main.py --pet ...` 用法不变。

**自测**：`.\.venv\Scripts\python.exe tools\selftest_app.py`（mock 大模型 + 离屏 GUI 全流程）；加 `--real` 会用 `C:\Users\lenovo\Downloads\1752992458778.jpeg` 真跑一遍 SD 出图→建桌宠→对话。API 配置保存在 `data/settings/llm.json`（含 Key，勿外传）。

**挥手 / 拖拽动作（2026-12-17 修正）**：旧版 wave 只是绕脚底 ±6° 摆 10 帧、drag 只是 -4° 上移 8px，在 200px 桌面上几乎看不出变化（尤其是手抱在胸前、长发宽的立绘）。现在改为：wave = 绕脚底 ±10° 摆 16 帧 + 3px 上浮（fps 12），drag = 绕上身倾斜 8~12°、缩到 94%、悬空上移的 4 帧轻晃（fps 4），并在 `to_canvas` 里预留左右各 64px 让摆动不被裁边。已生成的旧桌宠可用 `tools/remotion_pet.py --pet data/pets/<id>` 重做（`m3` 与 `exusiai_stand` 已更新）。
为什么不直接让 AI 重画一张"抬手挥手/被拎起"的姿势图：实测 txt2img 会换衣服换发型（割裂），ControlNet img2img 又抬不起手（姿势锁死），所以保持"单锚帧 + 明显几何形变"，角色 100% 一致。

```
D:\desktop\炼丹房\人工智能实践\pet_factory
├─ config.py              路径与参数（模型、画布尺寸、出图尺寸）
├─ main.py                播放器入口
├─ pipeline/
│   ├─ matting.py         isnet-anime 抠图 + 边缘修正
│   ├─ preprocess.py      校验、归一化画布（768×1024，脚底对齐）
│   ├─ generate.py        SD1.5 + IP-Adapter 出图
│   ├─ scoring.py         CLIP 相似度 + 主色匹配 + Q 版体态打分
│   ├─ tags.py            从定稿提取发色标签
│   ├─ actions.py         6 组动作帧（按姿势重出图 + 择优 + 眨眼局部改写）
│   ├─ assets.py          统一画布、抠图、meta.json
│   └─ colorfix.py        Lab 配色迁移（实验性，默认未启用）
├─ player/pet_window.py   透明窗口 / 帧动画 / 交互状态机 / 托盘
├─ tools/build_pet.py     端到端命令行：一张图 → data/pets/<id>
├─ models/                权重（见下表，共约 4.7GB）
└─ data/pets/mypet/       产物：frames/*.png + meta.json
```

## 环境

`.venv` 用系统 Python 3.11 建（`--system-site-packages`），复用已有的 `torch 2.5.1+cu121`，其余装在 venv 里：

| 包 | 版本 |
| --- | --- |
| torch | 2.5.1+cu121（系统环境，4060 可用） |
| diffusers | 0.31.0 |
| transformers | 4.46.3 |
| huggingface_hub | 0.26.2 |
| onnxruntime | 1.20.1（CPU） |
| PyQt6 | 6.7.1 |

> 注意：不要升 transformers ≥5，它会把 torch 顶到 CPU 版；diffusers 0.31 与 hub 2.x 也不兼容。

## 模型（全部从 hf-mirror 拉取，HF_ENDPOINT=https://hf-mirror.com）

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `models/lora/chibi_pxol.safetensors` | 2.0 GB | chibi 专用 SD1.5 底模（决定比例） |
| `models/ip-adapter/ip-adapter_sd15.safetensors` | 44 MB | 身份/配色参考 |
| `models/ip-adapter/image_encoder/model.safetensors` | 2.5 GB | CLIP ViT-H 图像编码器（IP-Adapter 与相似度评分共用） |
| `models/lora/chibi_noneiq.safetensors` | 144 MB | 备用 chibi LoRA（可叠在通用底模上） |
| `models/isnet-anime.onnx` | 168 MB | 二次元抠图 |
| `models/counterfeit/…` | 2.0 GB | 通用二次元底模（备用，不参与默认流程） |

## 用法

```powershell
# 一张图 → 桌宠资产（第一次会加载模型，约 3 秒）
.\.venv\Scripts\python.exe tools\build_pet.py -i 你的图.png --id mypet --n 3

# 补充提示词（用来修正自动标签漏掉的特征，比如瞳色、发饰）
.\.venv\Scripts\python.exe tools\build_pet.py -i 你的图.png --id mypet --n 3 --extra "amber eyes, gold eyes"

# 播放
.\.venv\Scripts\python.exe main.py --pet data\pets\mypet                        # 默认 200px 高
.\.venv\Scripts\python.exe main.py --pet data\pets\mypet --height 150          # 更小：按像素给
.\.venv\Scripts\python.exe main.py --pet data\pets\mypet --stats                # 秒级打印 fps/dt 抖动

# 补帧（把已有定稿扩成更密的关键帧：idle 6 / hop 3 / wave 3 / sleep 2 / blink 2）
.\.venv\Scripts\python.exe tools\add_frames.py --src mypet --id mypet_v2 --extra "amber eyes, gold eyes"

# 动作帧总览 / 资产体检
.\.venv\Scripts\python.exe tools\preview_frames.py --pet data\pets\mypet
.\.venv\Scripts\python.exe tools\selfcheck.py --pet data\pets\mypet
```

交互：**左键按住即进入拖拽姿态并跟手移动，松手回常态站立；右键在宠物上弹出动作菜单**（idle / wave / hop / sleep / blink / drag，当前动作前带 `▶`），一次性动作播完自动回 idle。托盘菜单仍可用。

产物 `data/pets/mypet/`：

```
meta.json      canvas / actions{帧序列, fps, 是否循环} / anchors / default
frames/        idle_0..1, blink_0, wave_0, hop_0, sleep_0, drag_0
```

## 管线的关键取舍（都是实测踩出来的）

1. **底模决定 Q 版化成败**。Counterfeit-V2.5 这类通用二次元模型，即使提示词写死 `chibi, 2-head-tall`，出图仍是六头身；换 chibi 专用底模后一次成型。这一步省不掉。
2. **图片里的"角色表"策略在本模型上不可行**。要求一次画 2×2 四个姿势，模型只会画一个角色 + 换个背景色，所以动作改成"逐姿势重出图 + 2 候选择优"。
3. **img2img 改不动姿势**。以定稿为 init 做 0.55–0.7 强度改写，姿势几乎不变（结构被锁死），因此动作帧必须走 txt2img + IP-Adapter。
4. **提示词要短**。CLIP 上限 77 token，颜色标签必须放在最前面，否则被截断后颜色直接丢失。
5. **颜色标签自动识别不可靠**。白裙在阴影下会被读成"light purple"，进而把裙子画成紫色；现在只保留发色标签，服色交给 IP-Adapter + 择优环节。

## 实测指标

| 项 | 数值 |
| --- | --- |
| 端到端（3 张 Q 版候选 + 6 组动作 ×2 候选 + 7 帧抠图/对齐） | 137 s |
| 单张 512×768 / 24 步 | ≈ 4 s（4060 8G，fp16，峰值显存 ≈ 3 GB） |
| 抠图（isnet-anime，CPU） | 2.5 s / 张 |
| 播放器待机 | 30 fps 定时器，静态帧 + 正弦浮动/呼吸缩放 |
| 产物 | 7 帧 675×640，约 2.4 MB |

## 已知问题（下一版的活）

1. **动作帧配色漂移**：`hop`、`sleep` 的裙子从白色偏成藏蓝，原因是逐姿势重出图会重画服装。三种可选修法：Chibi LoRA 微调（最稳）、Q 版骨架 ControlNet 模板（锁姿态不锁配色）、按服装区域做颜色约束。
2. **抬手动作容易被画框裁掉**（`wave` 的手指贴边），生成时把画幅改宽或在提示词里加 `arms inside frame`。
3. **眨眼是"整块头部重绘再贴回"**，头部与身体交界有极轻微色差，24px 渐变融合后基本看不出。
4. **播放器还没有导入向导**：目前是命令行生成 + 命令行启动，GUI 向导（选图→进度→预览→微调锚点→保存）是下一步。
5. **半身/截断图**：`validate()` 现在会报「底部很宽，疑似半身」，但流程不中止，模型会自动"脑补"腿和鞋——补出来的下半身不可控，只能当应急。
6. **瞳色等细节不会自动识别**：自动标签只取发色；瞳色、发饰、纹样用 `--extra "amber eyes, gold eyes"` 手动补，实测有效。
7. **模型会给动态姿势自画披风/阴影/渐变背景**，抠图算法按主体轮廓切，就会把这块深色区域一起留下（`drag` 帧曾出现背景残影）。现在的两道闸：生成端默认负向词里已固化 `cape, cloak, coat tail, wings, shadow, gradient background, grey background, dark background, floor, ground`；`tools/build_cnet_pet.py::pick` 增加 `bg_clean()` 门槛（边框均值 ≥225 且标准差 ≤12），背景不干净的候选直接淘汰，不进入抠图。
8. **"手总贴在脸上/抱在胸前" 的根因是骨架比例，不是提示词**。chibi 头占身高约 40%，原来的腕点 y≈0.55、x≈0.34/0.66 实际落在下巴正前方，模型自然把手画到脸边。改成肩 0.36 / 肘 0.50 / 腕 0.64（x 0.30 与 0.70）后手才真的垂在身侧；提示词再补 `arms hanging down at sides, arms away from body`，负向词补 `praying hands, hands together, hand on face, hand near chin`。
9. **闭眼不要整头贴回**：头部 img2img 的尺寸必须和裁剪区同比例（512×320），否则眼位整体错开、蒙版对不上，脸会被切出方块缝；正确做法是同比例重绘 + 眼睛横带羽化蒙版（`eye_band_mask()`），只替换眼周。另外 `sleeping` 这个词会把床/枕头一起画出来，睡眠帧只写 `closed eyes, eyes shut` 就够。
10. **"sleep 看着没闭眼"多半是循环里混了半睁帧**：`sleep` 只有 2fps，只要其中一帧是 60% 强度的半闭（眼睑下还能看到瞳色），循环起来就等于一半时间在睁眼。两帧都要用完全闭眼的脸，只靠不同的纵向压缩（0.955 / 0.935+2px）制造起伏。
11. **闭嘴不能靠 img2img，也不能"填平"**：实测 `mouth closed, lips together` 配 strength 0.34~0.42 六个 seed 全部原样保留张口（这张脸的"惊讶小嘴"是模型的强先验）。手工修时的关键坑：任何**常数/均值/拉普拉斯填补**都会在边界留一圈比周围亮或暗的色块（用户看到的"嘴边黑圈"就是它）；高斯模糊保均值但 2px 描边会残留成一圈灰影。可行做法在 `tools/rebuild_sleep_mouth.py`：取嘴椭圆外 1.5~2.6 倍半径的纯肤色环（`lum>205`），对 R/G/B 各拟合一个二次曲面（含 xy、x²、y²、xy²、x²y 项），把椭圆内按曲面重绘 —— 颜色与四周梯度天然连续，没有边界；唇线用 4× 超采样画再降采样，避免 1px 白边。嘴部坐标要用刻度尺图量准（本例 512×768 上张嘴椭圆约 x 242–263 / y 224–239），估偏 10px 就会把腮红、刘海、领口拖进修补区。
12. **挥手要单手**——单写 `waving` 这个标签，模型基本都会给两只手（它更接近"双手欢呼"的语义）。三处一起改才稳：骨架把抬起那只手的腕点抬到 y≈0.19（`pose.py::wave_*`，另一只手显式写在身侧）；提示词写成 `waving hello, one hand raised beside head, other arm at side, calm smile`；负向词固化 `both hands up, two hands raised`。三帧之间不要再各自重出（容易换手换衣），用同一张帧做形变出动态：现在的做法是**一张挥手帧 + 以脚底为支点的小角度旋转**，10 帧一个来回（0→-6°→0→+6°→0，`fps=10`、`loop=true`），既是"先左后右晃"，也不会出现换手换衣。
13. **叠化只对"同一姿势的连续帧"有效，跨形变的帧不能叠化**：`sleep` 原来是两张不同压缩比的帧（0.955 / 0.935+2px），2fps 下每 0.5s 叠化一次，120ms 里两条错位的眼睑线同时半透明地画出来 → 看起来就是"睡眠帧在闪、脸在抖"，抓帧能看到双嘴双眉。修法与挥手一致：**单帧 + 程序呼吸**。`meta` 里 `sleep` 现在只有 `sleep_0.png`、`"fade": false`，再给动作加 `breath_period: 4.8` / `breath_amp: 1.15`（`player/pet_window.py::paintEvent` 会读这两个键，睡姿比站立呼吸得更慢更深）。量化对比（`tools/ab_sleep_flicker.py`，连续帧边缘能量差）：改前 max 2.31 / mean 1.23，改后 max 1.07 / mean 0.67，剩下的差值是呼吸缩放本身，不是双影。


14. **逐姿势重生成在"复杂/笔触松的立绘"上必然漂移，这不是参数能救的**：用 4358×5638 的黑绿猫耳坐姿图跑 `tools/build_cnet_pet.py`（ip 0.9 / cnet 0.75，17 帧 508s），四张 idle 的发型、裙型、配色各不相同，甚至有一张长出尾巴 —— 17 帧看起来像 5 个不同角色。IP-Adapter 0.9 只能锁住"绿发猫耳少女"这个抽象层，锁不住"这件衣服、这个发型"。**结论：多姿势重生成只适合配色/廓形简单的角色（白衬衫+黑裤的 exusiai 就稳），复杂立绘不要走这条路**。

15. **通用解是"一张锚帧 + 程序化形变"**（`data/pets/green_anchor` 为实测样本）：只生成一张站立帧，其余动作全部由它几何派生 —— 挥手=`pipeline/sway.py` 绕脚底 ±6° 摆动 10 帧，跳=整体上移+轻微压扁 3 帧，拖拽=倾斜 2px 偏移 1 帧，站立/睡眠=单帧 + `paintEvent` 程序呼吸。优点：一致性 100%（同一张像素）、成本从 17 张图降到 1 张图、任意画风都成立；代价：动作幅度受限于刚体形变（不能真的"抬右手"，只能整体摆动）。
16. **闭眼是唯一还不能通用的一步**：`build_cnet_pet` 的眼带 img2img（strength 0.62）对 exusiai 有效，对这张"超大绿眼+深色刘海"完全无效（blink、sleep 都还是睁眼）；试过用虹膜饱和度定位再涂眼睑（`find_eyes`），绿发=绿眼，色块分不开，填出来的眼眶会把刘海一起抹掉，已放弃该脚本。目前只能：① 给每个角色手工做一张闭眼帧（约 5 分钟），或 ② 保留睁眼的睡眠帧并在动作上只做"轻微低头+慢呼吸"。
17. **自动找嘴（`pipeline/mouthfix.py::find_mouth`）对深色刘海压脸的角色会误命中**：本图 sleep 帧返回 `(224,209,9,12)`，那是刘海高光而非嘴（第一次甚至用 23×21 半轴把鼻到下巴抹平）。已加三道闸（尺寸 6–34/4–26、肤色环亮度、内部亮度 ≥0.65），exusiai 仍稳定返回 `(252,231,13,10)`、本图 idle 正确返回 None，但本图 sleep 仍误判 —— 定为已知局限，`tools/finalize_pet.py` 提供 `--skip-mouth` 与 `--mouth "cx,cy,rx,ry"` 两个出口。

18. **跳跃（hop）同样要单帧化，而且它受"画布顶部空间"硬约束**：hop 原来是 3 张逐帧生成的姿势帧，落地高度和姿势都会漂。改成 `pipeline/hop.py`：拿一张 `idle_0`，出 6 帧——原地 → 上移 → 顶点纵向收缩 → 下落纵向伸长 → 落地压扁 → 回正，`fps=10`、`loop=false`、`fade=false`，并在 meta 里标 `"grounded": false`（`selfcheck.py` 据此跳过脚底基线检查；拖拽同理，脚底本来不固定）。
    坑在这里：**素材普遍贴顶（build 时 PAD=8），所以"上移"和"纵向收缩"必须联立求解**，`sy ≤ (底边 + dy) / sprite高`，否则抬底会让头顶（呆毛/猫耳）被画布切掉。现方案是抬底 40px + 压缩到 95%（`dy=-0.0625·h`、`sy=0.95`）共同表达腾空，脚离地约 12px（按 200px 显示换算），视觉上读得出"跳"，但**做不到真正的纵向拉伸 >1%**（顶部只剩 8px 余量）。
    想跳得更高或真的拉长，只能加高画布，并且要同时把 `player/pet_window.py` 的缩放基准从"画布高度"改成"角色可见高度"（否则画布变高 → `k=200/ch` 变小 → 角色整体缩水）。这两步要一起做，暂未实施。

19. **闭眼可以用几何法做，不必靠 SD**（`pipeline/eyelid.py`）：`blink/sleep` 的闭眼一直是通用化的短板——眼带 img2img 对 exusiai 有效，对"大眼+深色刘海"的角色强度 0.62 完全不动。几何法只做三件事：把眼睛椭圆内填成脸颊皮肤色、沿眼睑画一条下弯弧、眼尾补两根睫毛，全程复用原图的线条语言，不会有画风漂移。
    三个必须踩对的点：① **坐标要准**，先自动找亮绿虹膜连通域（`V>120 & S>0.28 & G≥R,G≥B`，本例两眼 bbox 13×16 / 15×13），再向外扩到含眼白；② **不要保留原眼线**——保留后模糊混合会把暗绿虹膜糊成一条灰雾带，必须整块覆盖、线条自己画；③ **线条在 4× 上画再降采样**，否则 3px 黑线在 200px 桌宠尺寸下是锯齿。
    实测本角色 200px 缩放下与 SD 合成的闭眼没有可见差别，左眼外角还留一点极淡的眼白（4× 放大才看得出，桌面尺寸不可见）。
    配套：`sleep` 用它出单帧 + `breath_period 4.8 / breath_amp 1.15`，即"一张闭眼图 + 慢呼吸伸缩"，无第二帧、无叠化。

20. **眨眼已整体移除**：`blink` 不在动作表里了（`exusiai6` / `green_anchor` 的 meta 和 `blink_*.png` 都已删除）。`player/pet_window.py` 同步改成"只有 meta 里存在 `blink` 才创建眨眼定时器"，没有就完全不建（原先是定时器照跑、只靠条件跳过，空转 3.5–8s 一次）。右键菜单和托盘菜单本来就是从 `meta["actions"]` 动态生成的，删动作即消失。
    影响：角色眼睛常闭常开只在 `sleep` 与常态之间切换，日常不会再出现眨眼的单帧闪现。

21. **半自动入口 `tools/pick_anchor.py`：两次点击替代一堆调参**。全自动卡在三个判断点，而这三点人看一眼就够：
    ① **选锚帧**——`build_pet.py` 的 4 个 Q 版候选并排，点一张（这一步直接决定"是不是同一个角色"）；
    ② **框眼睛**——在锚帧上拖两个矩形框住左右眼（含眼白），右侧实时出闭眼预览，不满意拖第三下替换；
    ③ Enter 保存。
    实现要点：框→参数的换算让**实际覆盖比框大约 12%**（`rx=(w/2)/1.15`、`ry=(h/2)/1.05`），用来吃掉眼缘那圈渲染色；`--out` 若指向已有宠物目录，会读 meta 的 canvas 做**等比缩放 + 水平居中 + 脚底对齐**（顶 8 底 6），并把 `idle_0.png` 备份成 `idle_0.prev.png`，同时把 `sleep` 改写成单帧 + `breath_period 4.8 / breath_amp 1.15`。
    收益：闭眼从"自动做不到"变成"200px 下看不出手工痕迹"，人工成本约 30 秒；换来的一致性提升远大于多跑几个 seed。

22. **挥手 / 拖拽可以「以 Q 版锚帧为基准让模型重画姿势」，工坊已接入**（2026-12-17）：`pipeline/cnet.py` 新增 img2img 系列（`img2img_pipe / anchor_ref / gen_pose / gen_pose_candidates`），骨架新增 `wave_up`、`drag_lift`（`pipeline/pose.py`，后者为倾倒悬空设计的倾斜骨架），默认 `strength`：挥手 0.88 / 拖拽 0.90，各出 2 张候选。实测结论：
    - **纯 txt2img + IP + CNet 不可用**：抬手/拖拽都能做到，但衣服、发型甚至猫耳都会换（等价换人）。
    - **img2img 低强度（≤0.7）抬不起手**（结构锁死）；**0.88–0.92 能抬手且保留原角色**（白绿裙、猫耳、双马尾大体一致，袖口/裙摆细节会变 5~15%），所以必须“少量候选 + 人工挑一张”。
    - 挥手 = 选定挥手姿势图作为单张基准，再做 ±4° 12 帧小摆 + 1px 上浮；拖拽 = 选定姿势图单帧；都和 idle 用同一脚底/躯干重心对齐（`pose_to_canvas`），200px 下读得出动作且不跳位。
    - 工坊第 3 页勾选「用模型以这张 Q 版图为基准重画挥手/拖拽姿势」→ 第 4 页并排显示「原图摆动（最稳）+ 2 张模型候选」逐张挑选，也可一键「都用原图摆动」退回同图形变；`pipeline/petbuild.py::apply_pose_frames()` / `tools/remotion_pet.py` 可给已有桌宠热替换。
    - 坑：`pipeline/scoring.py` 的 CLIP 评分模型是 fp32 放显存的，和 SD 管线同住 8G 卡会触发换页，出图从 8s/张掉到 60s+/张；`scoring.offload()` 在生成姿势候选前把它挪回 CPU 并 `empty_cache()`。
    - 当前 `data/pets/m3` 已换成 AI 姿势（`poses/wave_ai.png`、`poses/drag_ai.png`，meta 标 `ai_pose: true`）。

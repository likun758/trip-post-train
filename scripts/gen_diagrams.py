r"""生成 README 中的示意图（docs/assets/*.svg），浅色风格（在 GitHub 深色主题下也保持白底）。

    python scripts/gen_diagrams.py            # 输出到 docs/assets/
    python scripts/gen_diagrams.py out_dir/

只用标准库。文字宽度为估算值，可能超出方框时会打印警告；改完请在浏览器里检查。
"""
import sys
import unicodedata
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "assets"
FONT = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', "
        "'Microsoft YaHei', 'Noto Sans CJK SC', 'Noto Sans SC', sans-serif")
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

STYLE = f"""
.bg{{fill:#ffffff}}
.t{{font-family:{FONT};fill:#1f2328}}
.m{{font-family:{MONO};fill:#1f2328}}
.mu{{fill:#59636e}}
.b{{font-weight:600}}
.data{{fill:#ddf4ff;stroke:#218bff}}
.sft{{fill:#dafbe1;stroke:#2da44e}}
.rl{{fill:#fff1e5;stroke:#e16f24}}
.ev{{fill:#fbefff;stroke:#a475f9}}
.nt{{fill:#f6f8fa;stroke:#8c959f}}
.wh{{fill:#ffffff;stroke:#d1d9e0}}
.grp{{fill:none;stroke:#8c959f;stroke-dasharray:5 4}}
.e{{fill:none;stroke:#59636e;stroke-width:1.6}}
.ed{{fill:none;stroke:#59636e;stroke-width:1.4;stroke-dasharray:5 4}}
.ah{{fill:#59636e}}
.lane{{fill:#f6f8fa}}
"""

WARN = []


def tw(s, size):
    w = 0.0
    for ch in s:
        if unicodedata.east_asian_width(ch) in "WF":
            w += 1.0
        elif ch in "mwMW@":
            w += 0.8
        elif ch.isupper() or ch.isdigit():
            w += 0.62
        else:
            w += 0.54
    return w * size


class SVG:
    def __init__(self, w, h, title):
        self.w, self.h, self.title, self.parts = w, h, title, []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=13, cls="t", anchor="middle", weight=False, maxw=None, ctx=""):
        if maxw is not None and tw(s, size) > maxw:
            WARN.append(f"{self.title}: '{s}' ~{tw(s, size):.0f}px > {maxw:.0f}px {ctx}")
        c = cls + (" b" if weight else "")
        self.add(f'<text x="{x}" y="{y}" class="{c}" font-size="{size}" text-anchor="{anchor}">{escape(s)}</text>')

    def box(self, x, y, w, h, cls, lines, r=8, pad=10, sizes=None, bold_first=True, mono=()):
        """lines: list of str, vertically centered."""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" class="{cls}" stroke-width="1.5"/>')
        sizes = sizes or [14] + [12] * (len(lines) - 1)
        lh = [s * 1.45 for s in sizes]
        total = sum(lh)
        cy = y + (h - total) / 2
        for i, (ln, s) in enumerate(zip(lines, sizes)):
            base = cy + lh[i] * 0.72
            cls_t = "m" if i in mono else "t"
            if i > 0:
                cls_t += " mu"
            self.text(x + w / 2, base, ln, s, cls_t, weight=(i == 0 and bold_first), maxw=w - 2 * pad, ctx=f"box@{x},{y}")
            cy += lh[i]

    def arrow(self, pts, dashed=False, head=True):
        d = "M" + " L".join(f"{px},{py}" for px, py in pts)
        m = ' marker-end="url(#ah)"' if head else ""
        self.add(f'<path d="{d}" class="{"ed" if dashed else "e"}"{m}/>')

    def label(self, x, y, s, size=11, anchor="middle"):
        # small label with background knock-out
        w = tw(s, size) + 8
        x0 = x - w / 2 if anchor == "middle" else (x - 4 if anchor == "start" else x - w + 4)
        self.add(f'<rect x="{x0:.1f}" y="{y - size}" width="{w:.1f}" height="{size + 5}" class="bg"/>')
        self.text(x, y, s, size, "t mu", anchor=anchor)

    def save(self, name, desc):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="title desc">'
                f'<title id="title">{escape(self.title)}</title><desc id="desc">{escape(desc)}</desc>'
                f'<style>{STYLE}</style>'
                '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>'
                f'<rect width="{self.w}" height="{self.h}" rx="12" class="bg"/>')
        (OUT / name).write_text(head + "\n".join(self.parts) + "</svg>\n", encoding="utf-8")


# ---------------------------------------------------------------- pipeline
def pipeline():
    s = SVG(1000, 396, "trip-post-train 开发流程")
    W, G, X0, Y, H = 150, 16, 13, 20, 252
    stages = [
        ("nt", "① Harness 环境", ["ReAct 推理循环", "8 个工具", "高德 · Firecrawl", "票务 LLM 模拟", "LLM-as-Judge"],
         "harness/", "后续阶段共用"),
        ("data", "② 数据准备", ["306 种子问题", "扩增 → 1,831", "MiniMax-M2.7 蒸馏", "过滤 → 1,081 条", "切分 850/31/200/80"],
         "data/", "数据集 HF / MS"),
        ("sft", "③ SFT 冷启动", ["sft_train 850 条", "LoRA r128", "2 epoch · 4 GPU", "合并权重"],
         "sft/train_sft.sh", "SFT 模型"),
        ("ev", "④ SFT 评测", ["test_final 80 条", "SFT vs base", "AB 相对打分", "过程指标"],
         "sft/eval_sft.sh", "+4.5%（CI 含 0）"),
        ("rl", "⑤ GRPO 训练", ["rl 200 条问题", "每题 6 条轨迹", "多轮工具调度", "课程式奖励 · 8 GPU"],
         "rl/train_rl.sh", "GRPO 模型"),
        ("ev", "⑥ GRPO 评测", ["vs base / SFT / 14B", "GPT + Gemini 裁判", "bootstrap 95% CI", "过程指标"],
         "rl/eval_rl.sh", "vs 14B +17.3%"),
    ]
    xs = [X0 + k * (W + G) for k in range(6)]
    for x, (c, title, lines, script, out) in zip(xs, stages):
        s.add(f'<rect x="{x}" y="{Y}" width="{W}" height="{H}" rx="10" class="{c}" stroke-width="1.5"/>')
        s.add(f'<line x1="{x}" y1="{Y + 44}" x2="{x + W}" y2="{Y + 44}" class="{c}" stroke-width="1.2"/>')
        s.text(x + W / 2, Y + 28, title, 15, "t", weight=True, maxw=W - 12, ctx=title)
        for k, ln in enumerate(lines):
            s.text(x + W / 2, Y + 72 + k * 24, ln, 12, "t", maxw=W - 14, ctx=title)
        s.add(f'<rect x="{x + 10}" y="{Y + H - 68}" width="{W - 20}" height="24" rx="5" class="wh" stroke-width="1"/>')
        s.text(x + W / 2, Y + H - 51, script, 11, "m mu", maxw=W - 26, ctx=title)
        s.text(x + W / 2, Y + H - 18, "→ " + out, 12, "t", weight=True, maxw=W - 12, ctx=title)
    for a, b in zip(xs, xs[1:]):
        s.arrow([(a + W + 1, Y + 22), (b - 2, Y + 22)])
    # harness is shared by later stages
    by = 316
    s.add(f'<rect x="{X0}" y="{by}" width="{6 * W + 5 * G}" height="56" rx="10" class="lane"/>')
    s.text(X0 + 3 * W + 2.5 * G, by + 24, "同一套 harness：数据蒸馏、SFT / GRPO 评测推理、GRPO rollout 调用相同的工具与解析逻辑",
           12, "t mu", maxw=900)
    s.text(X0 + 3 * W + 2.5 * G, by + 44, "评测在 test_final（80 条）上进行，各阶段的数据集合 id 互不重叠", 12, "t mu", maxw=900)
    s.arrow([(xs[0] + W / 2, Y + H), (xs[0] + W / 2, by)], head=False, dashed=True)
    for k in (1, 3, 4, 5):
        s.arrow([(xs[k] + W / 2, by), (xs[k] + W / 2, Y + H + 2)], dashed=True)
    s.save("pipeline.svg", "六个阶段：harness 环境准备、数据准备、SFT 冷启动训练、SFT 评测、GRPO 训练、GRPO 评测；harness 被后续阶段共用。")


# ---------------------------------------------------------------- architecture
def architecture():
    s = SVG(1000, 600, "trip-post-train 项目架构")
    # left: entry points
    s.add('<rect x="16" y="16" width="300" height="568" rx="12" class="grp"/>')
    s.text(32, 40, "入口脚本", 13, "t mu", anchor="start", weight=True)
    L = [
        (56, "data", ["data/", "data_distill.py · 蒸馏轨迹", "simple / format / quality_filter", "split_dataset.py · publish"]),
        (196, "sft", ["sft/", "train_sft.sh · LoRA", "merge_lora.sh · eval_sft.sh", "analysis/plot_training.py"]),
        (336, "rl", ["rl/", "rollout.sh · vLLM 服务", "train_rl.sh · eval_rl.sh", "analysis/inspect_rollouts.py"]),
        (476, "nt", ["scripts/  ·  tests/", "publish_model.py · hub_upload.py", "28 个单元测试 · CI", ""]),
    ]
    for y, c, lines in L:
        s.box(32, y, 268, 118 if c != "nt" else 92, c, [x for x in lines if x], sizes=[15, 12, 12, 12][:len([x for x in lines if x])], mono=(0,))
    # center: harness
    s.add('<rect x="364" y="16" width="300" height="568" rx="12" class="grp"/>')
    s.text(380, 40, "harness/ · 共享核心（被三者导入）", 13, "t mu", anchor="start", weight=True, maxw=270)
    C = [
        (56, 100, "ev", ["run_react.py", "ReAct 循环 · parse_tool_calls", "execute_tool_call（推理与 RL 共用）"]),
        (172, 74, "ev", ["prompt.py", "Agent 系统提示词 · 裁判提示词"]),
        (262, 120, "ev", ["tools/ · 8 个工具", "search · visit", "poi / around / route / weather", "flights / train_tickets（模拟）"]),
        (398, 74, "ev", ["llm_judge.py", "AB 相对打分 · bootstrap CI"]),
        (488, 74, "ev", ["eval_stats.py", "过程指标 · 工具失败分类"]),
    ]
    for y, h, c, lines in C:
        s.box(380, y, 268, h, c, lines, sizes=[14] + [12] * (len(lines) - 1), mono=(0,))
    # right: frameworks + services
    s.add('<rect x="712" y="16" width="272" height="568" rx="12" class="grp"/>')
    s.text(728, 40, "外部依赖", 13, "t mu", anchor="start", weight=True)
    R = [
        (56, 74, "rl", ["ms-swift 4.2 · vLLM", "sft/ 与 rl/ 的训练、rollout 框架"]),
        (148, 74, "nt", ["高德开放平台", "POI · 周边 · 路线 · 天气"]),
        (240, 74, "nt", ["Firecrawl", "网页搜索 · 网页抓取"]),
        (332, 92, "nt", ["OpenAI 兼容 LLM", "网页摘要 · 票务模拟", "Qwen3.6-Plus"]),
        (442, 92, "nt", ["裁判 / 教师 LLM", "DeepSeek-V4-Flash · gpt-5.4-mini", "MiniMax-M2.7（蒸馏）"]),
    ]
    for y, h, c, lines in R:
        s.box(728, y, 240, h, c, lines, sizes=[14] + [12] * (len(lines) - 1))
    s.add('<rect x="728" y="548" width="240" height="26" rx="6" class="wh" stroke-width="1"/>')
    s.text(848, 566, "API key 统一从 .env 读取", 11, "t mu", maxw=230)
    # edges: each entry group reuses harness (horizontal, into the container)
    for y in (115, 255, 395):
        s.arrow([(300, y), (334, y)], head=False)
    s.arrow([(334, 115), (334, 395)], head=False)
    s.arrow([(334, 254), (362, 254)])
    # harness -> services
    s.arrow([(648, 292), (726, 185)])
    s.arrow([(648, 322), (726, 277)])
    s.arrow([(648, 352), (726, 375)])
    s.arrow([(648, 440), (726, 484)])
    s.save("architecture.svg", "data、sft、rl 入口脚本复用 harness 中的推理循环、提示词、工具和评测模块；工具调用高德、Firecrawl 和 LLM 服务，训练基于 ms-swift 与 vLLM。")


# ---------------------------------------------------------------- grpo
def grpo():
    s = SVG(1000, 540, "GRPO 训练循环")
    # rollout server group
    s.add('<rect x="16" y="16" width="420" height="508" rx="12" class="grp"/>')
    s.text(32, 40, "Rollout 服务 · rl/rollout.sh · GPU 0,1", 13, "t mu", anchor="start", weight=True)
    s.box(40, 60, 372, 52, "data", ["rl.jsonl · 200 条 prompt（只有问题）"], sizes=[13])
    # loop
    s.box(40, 140, 170, 70, "rl", ["vLLM 生成", "温度 0.9 · 每轮 ≤5k token"], sizes=[14, 11])
    s.box(242, 140, 170, 70, "rl", ["解析 <tool_call>", "parse_tool_calls"], sizes=[14, 11], mono=(1,))
    s.box(242, 250, 170, 70, "rl", ["执行工具", "与推理共用 harness"], sizes=[14, 11])
    s.box(40, 250, 170, 70, "rl", ["追加工具结果", "role: tool · 超长截断"], sizes=[14, 11])
    s.arrow([(125, 112), (125, 138)])
    s.arrow([(210, 175), (240, 175)])
    s.arrow([(327, 210), (327, 248)])
    s.arrow([(242, 285), (212, 285)])
    s.arrow([(125, 250), (125, 212)])
    s.label(125, 236, "下一轮", 11)
    # rules
    s.add('<rect x="40" y="346" width="372" height="140" rx="8" class="wh" stroke-width="1.2"/>')
    s.text(56, 370, "多轮调度器 tooluse_multi_turn_scheduler.py", 12, "t b", anchor="start", maxw=340)
    for i, t in enumerate(["· 先调用工具，再给最终 <answer>",
                           "· 重复的工具调用：提示模型换工具或直接作答",
                           "· 第 12 轮起强制作答，最多 13 轮",
                           "· 工具出错时把错误信息返回给模型，不中断轨迹"]):
        s.text(56, 396 + i * 22, t, 12, "t mu", anchor="start", maxw=340)
    # middle: rewards
    s.add('<rect x="470" y="16" width="262" height="508" rx="12" class="grp"/>')
    s.text(486, 40, "奖励 · 课程式加权", 13, "t mu", anchor="start", weight=True)
    s.box(486, 56, 230, 56, "nt", ["每个 prompt 6 条完整轨迹", "以 <answer> 结束或达到轮数上限"], sizes=[13, 11])
    s.arrow([(412, 160), (452, 160), (452, 84), (484, 84)])
    rules = ["过程", "工具 schema", "工具效率", "answer 标签", "阶段感知"]
    for i, r in enumerate(rules):
        s.add(f'<rect x="486" y="{124 + i * 34}" width="230" height="28" rx="6" class="sft" stroke-width="1.2"/>')
        s.text(500, 143 + i * 34, r, 12, "t", anchor="start")
        s.text(702, 143 + i * 34, "规则", 11, "t mu", anchor="end")
    s.box(486, 300, 230, 62, "ev", ["LLM 质量打分", "对比 rl_gold · DeepSeek-V4-Flash"], sizes=[13, 11])
    # curriculum table
    s.add('<rect x="486" y="380" width="230" height="106" rx="8" class="wh" stroke-width="1.2"/>')
    s.text(500, 402, "质量打分的权重", 12, "t b", anchor="start")
    for i, (st, w) in enumerate([("step 0–30", "0.60"), ("step 30–70", "0.70"), ("step 70–200", "0.75")]):
        s.text(500, 428 + i * 22, st, 12, "m mu", anchor="start")
        s.text(702, 428 + i * 22, w, 12, "m", anchor="end", weight=True)
    # right: trainer
    s.add('<rect x="766" y="16" width="218" height="508" rx="12" class="grp"/>')
    s.text(782, 40, "训练 · rl/train_rl.sh", 13, "t mu", anchor="start", weight=True)
    s.text(782, 60, "GPU 2–7 · DeepSpeed ZeRO-3", 12, "t mu", anchor="start", maxw=190)
    s.box(782, 76, 186, 58, "nt", ["参考模型 = SFT 模型", "KL 系数 β 0.04"], sizes=[13, 11])
    s.box(782, 212, 186, 62, "nt", ["加权总奖励", "6 个分项按阶段加权"], sizes=[14, 11])
    s.box(782, 296, 186, 62, "sft", ["组内相对优势", "同一 prompt 的 6 条比较"], sizes=[14, 11])
    s.box(782, 380, 186, 62, "sft", ["GRPO 更新（含 KL 项）", "全参数 · lr 1e-6 · ε 0.2"], sizes=[14, 11])
    s.box(782, 464, 186, 50, "rl", ["同步权重到 vLLM"], sizes=[13])
    # brace over the 6 reward terms -> weighted sum
    s.add('<path d="M724,124 L730,124 L730,362 L724,362" class="e"/>')
    s.arrow([(730, 243), (780, 243)])
    s.arrow([(968, 105), (978, 105), (978, 411), (970, 411)], dashed=True)
    s.arrow([(875, 274), (875, 294)])
    s.arrow([(875, 358), (875, 378)])
    s.arrow([(875, 442), (875, 462)])
    s.arrow([(875, 514), (875, 532), (226, 532), (226, 526)], dashed=True)
    s.label(560, 536, "下一步 rollout 使用新策略", 11)
    s.save("grpo.svg", "rollout 服务用 vLLM 多轮生成并执行工具，每个 prompt 得到 6 条轨迹；5 个规则奖励与 LLM 质量打分按课程加权；训练进程计算组内优势、更新策略并同步回 vLLM。")


pipeline()
architecture()
grpo()
print("\n".join(WARN) or "no text overflow warnings")

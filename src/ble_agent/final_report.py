"""Offline Chinese capstone academic PDF report builder.

Never executes experiments, never calls external APIs, and never loads `.env.local`.
Structured directly around the three core course pillars:
  1. The mathematical problem formulation
  2. The LangGraph research agent framework
  3. The mathematical methods and verified statistical results (ID, OOD, UQ, Equal-Budget Benchmark)
"""
from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .plotting import generate_all_capstone_figures
from .runtime import ROOT, validate_identifier

_WIDTH = A4[0] - 84
_MISSING = "未记录"


def _text(value: Any) -> str:
    if value is None:
        return _MISSING
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _truncate_words(value: Any, max_chars: int = 92) -> str:
    """Truncate text cleanly at word/punctuation boundaries with ellipsis (never slice mid-word)."""
    text = " ".join(_text(value).split())
    if len(text) <= max_chars:
        return text
    limit = max(max_chars - 3, 1)
    cut = text[:limit]
    if limit < len(text) and not text[limit].isspace():
        # Find the rightmost whitespace or separator in the latter half (never split decimal numbers at '.')
        split_idx = -1
        for sep in (" ", ";", ","):
            idx = cut.rfind(sep)
            if idx > split_idx:
                split_idx = idx
        if split_idx >= limit // 2:
            cut = cut[:split_idx]
    cut = cut.rstrip(" ,;:-")
    return f"{cut}..."


def _num(value: Any, *, percent: bool = False, digits: int = 4) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return _MISSING
    if percent:
        return f"{value * 100:.2f}%"
    return f"{value:.{digits}f}"


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _register_capstone_fonts():
    """Embed TrueType CJK when available on Linux/macOS; fall back cleanly to STSong-Light CID."""
    latin = "Helvetica"
    latin_chars = set(range(32, 127))
    for latin_path in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ):
        if latin_path.exists():
            try:
                font = TTFont("CapstoneLatin", str(latin_path))
                pdfmetrics.registerFont(font)
                latin, latin_chars = font.fontName, set(font.face.charToGlyph)
                break
            except (ValueError, OSError):
                continue

    candidates = [
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
    ]
    try:
        res = subprocess.run(
            ["fc-list", ":lang=zh", "file"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        candidates.extend(
            Path(line.split(":", 1)[0])
            for line in res.stdout.splitlines()
            if line.split(":", 1)[0].lower().endswith((".ttf", ".ttc"))
        )
    except (OSError, subprocess.TimeoutExpired):
        pass

    sample = "中文结项数学问题智能体实验结果定位校准验证"
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            kwargs = {"subfontIndex": 0} if path.suffix.lower() == ".ttc" else {}
            font = TTFont("CapstoneChinese", str(path), **kwargs)
            chars = set(font.face.charToGlyph)
            if not all(ord(ch) in chars for ch in sample):
                continue
            pdfmetrics.registerFont(font)
            return font.fontName, chars, latin, latin_chars, f"嵌入中文字体：{path.name}"
        except Exception:
            continue

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    chars = set(range(0x4E00, 0xA000)) | set(range(0x3000, 0x3040)) | set(range(0xFF01, 0xFF5F))
    return "STSong-Light", chars, latin, latin_chars, (
        "中文字体回退：STSong-Light CID（非嵌入字体；须在交付环境复核中文显示）。"
    )


def _audit_capstone_evidence(
    run_dir: Path, run_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Load run artifacts strictly read-only and emit Chinese audit warnings on any inconsistency."""
    summary = _read_json(run_dir / "summary.json")
    if summary.get("run_id") != run_id:
        raise ValueError("summary.run_id does not match --run-id")

    warnings: list[str] = []
    records: list[dict[str, Any]] = []
    log_path = run_dir / "iterations" / "agent_iterations.jsonl"
    if not log_path.exists():
        warnings.append("迭代日志 agent_iterations.jsonl 缺失。")
    else:
        for idx, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("not object")
                records.append(obj)
            except (ValueError, TypeError):
                warnings.append(f"迭代日志第 {idx} 行损坏，未纳入报告。")

    by_id = {r["iteration_id"]: r for r in records if r.get("iteration_id")}
    decisions_dir = run_dir / "iterations" / "decisions"
    if decisions_dir.exists():
        for dec_path in sorted(decisions_dir.glob("*.json")):
            dec = _read_json(dec_path)
            if dec.get("iteration_id"):
                by_id[dec["iteration_id"]] = dec
    records = sorted(by_id.values(), key=lambda r: r.get("iteration_index", 0))

    experiments: dict[str, dict[str, Any]] = {}
    exp_dir = run_dir / "experiments"
    if exp_dir.exists():
        for path in sorted(exp_dir.glob("*.json")):
            try:
                rec = _read_json(path)
                eid = validate_identifier(path.stem)
                if rec.get("experiment_id") != eid:
                    warnings.append(f"实验 {path.name} 内部 ID 不一致。")
                    continue
                experiments[eid] = rec
            except (OSError, ValueError):
                warnings.append(f"实验 {path.name} 读取失败。")
    else:
        warnings.append("experiments 目录不存在。")

    # Pre-run protocol manifest check
    manifest_path = run_dir / "protocol" / "manifest.json"
    if not manifest_path.exists():
        warnings.append("缺少事前登记 protocol/manifest.json。")
    else:
        manifest = _read_json(manifest_path)
        if summary.get("protocol", {}).get("snapshot") != manifest:
            warnings.append("summary.protocol.snapshot 与 protocol/manifest.json 不一致。")

    # Verify referenced experiments exist
    refs: list[str] = [summary.get("baseline_validation"), summary.get("final_validation")]
    for bucket in ("comparisons", "calibration", "holdout_id", "holdout_ood"):
        refs.extend(list(_mapping(summary.get(bucket)).values()))
    for rec in records:
        refs.extend([rec.get("input_best_experiment_id"), rec.get("candidate_experiment_id")])
    for eid in dict.fromkeys(r for r in refs if isinstance(r, str)):
        if eid not in experiments:
            warnings.append(f"引用的实验 {eid} 缺失。")

    # Verify trace uniqueness & raw response presence for API runs
    traces = [t for r in records for t in (r.get("model_traces") or []) if isinstance(t, dict)]
    rids = [t.get("response_id") for t in traces]
    if any(not rid or not t.get("raw_response") for rid, t in zip(rids, traces)):
        warnings.append("部分模型 trace 缺少 response_id 或 raw_response。")
    if len({x for x in rids if isinstance(x, str)}) != len(rids):
        warnings.append("模型 trace 存在重复或缺失 response_id。")

    # Verify seed disjointness across validation, calibration, holdout_id, holdout_ood
    proto = _mapping(summary.get("protocol"))
    seed_sets = {
        k: set(proto.get(k, []))
        for k in ("validation_seeds", "calibration_seeds", "holdout_id_seeds", "holdout_ood_seeds")
    }
    keys = list(seed_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if seed_sets[keys[i]] & seed_sets[keys[j]]:
                warnings.append(f"数据切分 {keys[i]} 与 {keys[j]} 存在 seed 重叠！")

    # Verify freeze timestamp precedes all calibration & holdout experiments
    if summary.get("status") != "completed":
        warnings.append(f"当前运行状态为 {summary.get('status')}，并非 completed。")
    frozen_str = summary.get("frozen_at_utc")
    if not frozen_str:
        warnings.append("缺少 frozen_at_utc，无法证明 holdout 在方案冻结后运行。")
    else:
        try:
            frozen_dt = datetime.fromisoformat(str(frozen_str).replace("Z", "+00:00"))
            for bucket in ("calibration", "holdout_id", "holdout_ood"):
                for label, eid in _mapping(summary.get(bucket)).items():
                    exp = experiments.get(eid)
                    if not exp:
                        continue
                    ts = _mapping(exp.get("environment")).get("timestamp_utc")
                    ev_dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    if ev_dt < frozen_dt:
                        warnings.append(f"{bucket}/{label} 时间戳早于冻结时间！")
        except (ValueError, TypeError):
            warnings.append("冻结时间或实验时间戳解析失败。")

    # Verify stratified bootstrap point estimates agree with raw metrics
    for bucket, bs_key in (
        ("holdout_id", "stratified_bootstrap_id"),
        ("holdout_ood", "stratified_bootstrap_ood"),
    ):
        sel_exp = experiments.get(_mapping(summary.get(bucket)).get("selected", ""))
        for ref_name in ("midterm_nls", "midterm_winner"):
            ref_exp = experiments.get(_mapping(summary.get(bucket)).get(ref_name, ""))
            bs = _mapping(summary.get(bs_key)).get(f"selected_vs_{ref_name}")
            if sel_exp and ref_exp and isinstance(bs, dict):
                for metric in ("cep90_m", "median_error_m", "failure_rate_over_30m"):
                    pt = _mapping(bs.get(metric)).get("point_estimate")
                    diff = sel_exp["metrics"][metric] - ref_exp["metrics"][metric]
                    if isinstance(pt, (int, float)) and not math.isclose(pt, diff, abs_tol=1e-9):
                        warnings.append(f"{bs_key}/selected_vs_{ref_name}/{metric} 点估计与实验差值不一致。")

    return summary, records, experiments, warnings


def _audit_benchmark_alignment(
    run_dir: Path,
    benchmark_summary: dict[str, Any],
    benchmark_id: str,
) -> list[str]:
    """Verify benchmark scenario digests and generator identity match the primary run manifest."""
    warnings: list[str] = []
    manifest_path = run_dir / "protocol" / "manifest.json"
    bench_proto = _mapping(benchmark_summary.get("protocol_manifest"))
    if not manifest_path.exists() or not bench_proto:
        return warnings
    run_manifest = _read_json(manifest_path)
    run_digests = _mapping(run_manifest.get("scenario_digests"))
    bench_digests = _mapping(bench_proto.get("scenario_digests"))
    if bench_digests and run_digests != bench_digests:
        warnings.append(f"等预算对照 {benchmark_id} 的 scenario_digests 与主运行 manifest 不一致。")
    run_gen = _mapping(run_manifest.get("generator"))
    bench_gen = _mapping(bench_proto.get("generator"))
    if bench_gen and run_gen != bench_gen:
        warnings.append(f"等预算对照 {benchmark_id} 的 generator 哈希与主运行 manifest 不一致。")
    return warnings


class _CapstoneAgentDiagram(Flowable):
    """Vector diagram of the zero-leakage LangGraph capstone research agent (closed-loop + retry)."""

    def __init__(self, paragraph_fn):
        super().__init__()
        self.width = _WIDTH
        self.height = 134
        self.paragraph = paragraph_fn

    def _draw_arrow_head(self, c, x1: float, y1: float, x2: float, y2: float, size: float = 4.8) -> None:
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 1e-6:
            return
        ux, uy = dx / length, dy / length
        c.line(x2, y2, x2 - size * ux + 0.6 * size * uy, y2 - size * uy - 0.6 * size * ux)
        c.line(x2, y2, x2 - size * ux - 0.6 * size * uy, y2 - size * uy + 0.6 * size * ux)

    def _draw_label(self, c, text: str, cx: float, cy: float, max_w: float, style: str = "diagram_label") -> None:
        p = self.paragraph(text, style)
        w, h = p.wrap(max_w, 16)
        # Measure tight text width via paragraph line widths when available
        lines = getattr(p, "blPara", None)
        if lines and getattr(lines, "lines", None):
            line0 = lines.lines[0]
            extra = line0[0] if isinstance(line0, tuple) else getattr(line0, "extraSpace", 0.0)
            actual_w = max(max_w - float(extra or 0.0), 12.0)
        else:
            actual_w = w
        pad_x, pad_y = 3.0, 1.0
        box_w = min(actual_w + 2 * pad_x, max_w)
        c.saveState()
        c.setFillColor(colors.white)
        c.setStrokeColor(colors.white)
        c.rect(cx - box_w / 2.0, cy - h / 2.0 - pad_y, box_w, h + 2 * pad_y, fill=1, stroke=0)
        c.restoreState()
        p.drawOn(c, cx - actual_w / 2.0, cy - h / 2.0)

    def draw(self):
        c = self.canv
        nodes = [
            ("1. 零泄露诊断", "匿名切片可观测统计\n残差/GDOP/多峰/时间方差"),
            ("2. 假设提案", "DeepSeek 推理引擎\n分支回溯 + 1-2 字段协同"),
            ("3. 严格校验", "Pydantic 白名单 + 激活检查\n脱敏反馈重试 / 优雅早停"),
            ("4. 验证集求解", "外加权 MM/IRLS\nPCA镜像 + 联合偏差"),
            ("5. 规则判决", "相对全局最优护栏\nCEP90/中位/失败/洁净"),
            ("6. 不可变归档", "decisions/*.json + 成本账\n冻结后 ID/OOD + Conformal"),
        ]
        box_w, box_h = 152, 40
        # Top row y=72..112, bottom row y=8..48 -> 24pt center corridor & 22pt top retry corridor
        positions = [(0, 72), (178, 72), (356, 72), (356, 8), (178, 8), (0, 8)]
        c.setStrokeColor(colors.HexColor("#1f4e79"))
        c.setLineWidth(1.0)
        for (title, body), (x, y) in zip(nodes, positions):
            c.setFillColor(colors.HexColor("#eef5fa"))
            c.roundRect(x, y, box_w, box_h, 5, fill=1, stroke=1)
            p = self.paragraph(f"{title}：{body.replace(chr(10), '；')}", "cell_small")
            _, h = p.wrap(box_w - 12, box_h - 4)
            p.drawOn(c, x + 6, y + (box_h - h) / 2.0)

        # Forward cycle arrows: 1->2, 2->3, 3->4, 4->5, 5->6, and closed-loop 6->1
        forward_arrows = [
            (152, 92, 178, 92),   # 1 -> 2
            (330, 92, 356, 92),   # 2 -> 3
            (432, 72, 432, 48),   # 3 -> 4 (pass)
            (356, 28, 330, 28),   # 4 -> 5
            (178, 28, 152, 28),   # 5 -> 6
            (76, 48, 76, 72),     # 6 -> 1 (closed-loop next iteration)
        ]
        c.setStrokeColor(colors.HexColor("#1f4e79"))
        c.setLineWidth(1.05)
        for x1, y1, x2, y2 in forward_arrows:
            c.line(x1, y1, x2, y2)
            self._draw_arrow_head(c, x1, y1, x2, y2)

        # Labels on vertical cycle edges
        self._draw_label(c, "校验通过", 458, 60, 48, style="diagram_label")
        self._draw_label(c, "下一轮迭代（未达预算/未早停）", 150, 60, 140, style="diagram_label")

        # Dashed amber retry loop: 3 (Strict Validation) -> 2 (Hypothesis Proposal) along top corridor
        c.saveState()
        c.setStrokeColor(colors.HexColor("#b7791f"))
        c.setLineWidth(1.0)
        c.setDash(3.5, 2.5)
        top_y = 124.0
        c.line(432, 112, 432, top_y)
        c.line(432, top_y, 254, top_y)
        c.line(254, top_y, 254, 112)
        c.setDash()
        self._draw_arrow_head(c, 254, top_y, 254, 112)
        c.restoreState()
        self._draw_label(c, "校验失败：脱敏反馈重试", 343, 124.5, 130, style="diagram_retry")


def build_final_report(
    run_id: str,
    *,
    benchmark_id: str | None = None,
    artifact_base: Path | None = None,
) -> Path:
    """Build flowing multi-page Chinese capstone PDF report purely offline."""
    validate_identifier(run_id)
    base = artifact_base or (ROOT / "artifacts" / "final")
    run_dir = base / run_id
    summary, records, experiments, warnings = _audit_capstone_evidence(run_dir, run_id)

    benchmark_summary: dict[str, Any] | None = None
    if benchmark_id:
        validate_identifier(benchmark_id)
        bench_path = base / "benchmarks" / benchmark_id / "benchmark_summary.json"
        if bench_path.exists():
            benchmark_summary = _read_json(bench_path)
            warnings.extend(_audit_benchmark_alignment(run_dir, benchmark_summary, benchmark_id))
        else:
            warnings.append(f"指定的等预算对照 {benchmark_id} 未找到。")

    cjk, cjk_chars, latin, latin_chars, font_note = _register_capstone_fonts()

    styles = {
        "title": ParagraphStyle("title", fontName=cjk, fontSize=16.5, leading=21, textColor=colors.HexColor("#0f2c47"), spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontName=cjk, fontSize=9.2, leading=13, textColor=colors.HexColor("#4a5568"), spaceAfter=8),
        "h1": ParagraphStyle("h1", fontName=cjk, fontSize=12.0, leading=16, textColor=colors.HexColor("#1f4e79"), spaceBefore=9, spaceAfter=4),
        "h2": ParagraphStyle("h2", fontName=cjk, fontSize=10.0, leading=14, textColor=colors.HexColor("#2c5282"), spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("body", fontName=cjk, fontSize=8.6, leading=12.6, textColor=colors.HexColor("#1a202c"), spaceAfter=4, wordWrap="CJK"),
        "bullet": ParagraphStyle("bullet", fontName=cjk, fontSize=8.4, leading=12.0, leftIndent=10, firstLineIndent=-6, textColor=colors.HexColor("#1a202c"), spaceAfter=2.5, wordWrap="CJK"),
        "header": ParagraphStyle("header", fontName=cjk, fontSize=7.6, leading=9.8, textColor=colors.white, wordWrap="CJK"),
        "cell": ParagraphStyle("cell", fontName=cjk, fontSize=7.4, leading=9.6, textColor=colors.HexColor("#1a202c"), wordWrap="CJK"),
        "cell_small": ParagraphStyle("cell_small", fontName=cjk, fontSize=6.7, leading=8.2, textColor=colors.HexColor("#1a202c"), wordWrap="CJK"),
        "diagram_label": ParagraphStyle("diagram_label", fontName=cjk, fontSize=6.5, leading=8.0, textColor=colors.HexColor("#1f4e79"), wordWrap="CJK"),
        "diagram_retry": ParagraphStyle("diagram_retry", fontName=cjk, fontSize=6.5, leading=8.0, textColor=colors.HexColor("#975a16"), wordWrap="CJK"),
        "caption": ParagraphStyle("caption", fontName=cjk, fontSize=7.8, leading=10.3, textColor=colors.HexColor("#4a5568"), spaceBefore=2, spaceAfter=5, wordWrap="CJK"),
        "warn": ParagraphStyle("warn", fontName=cjk, fontSize=8.2, leading=11.5, textColor=colors.HexColor("#9b2c2c"), spaceAfter=3, wordWrap="CJK"),
    }

    def p(value: Any, style_name: str = "body") -> Paragraph:
        text = _text(value)
        chunks: list[str] = []
        cur_font: str | None = None
        buf: list[str] = []
        for ch in text:
            code = ord(ch)
            if code > 0xFFFF or 0x2070 <= code <= 0x209F or code in {0x00B2, 0x00B3, 0x00B9}:
                ch = f"[U+{code:04X}]"
                target = latin
            elif code in latin_chars and code < 128:
                target = latin
            elif code in cjk_chars:
                target = cjk
            else:
                target = latin
            if target != cur_font:
                if buf and cur_font:
                    chunks.append(f'<font name="{cur_font}">{escape("".join(buf))}</font>')
                cur_font = target
                buf = [ch]
            else:
                buf.append(ch)
        if buf and cur_font:
            chunks.append(f'<font name="{cur_font}">{escape("".join(buf))}</font>')
        return Paragraph("".join(chunks), styles[style_name])

    def make_table(
        headers: list[str],
        rows: list[list[Any]],
        widths: list[float],
        *,
        cell_style: str = "cell",
        compact: bool = False,
    ) -> Table:
        total = sum(widths)
        col_widths = [w * _WIDTH / total for w in widths]
        data = [[p(h, "header") for h in headers]] + [[p(c, cell_style) for c in row] for row in rows]
        vpad = 1.8 if compact else 2.8
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f4f8fb"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e0")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), vpad),
            ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
        ]))
        return tbl

    fig_dir = run_dir / "report" / "figures"
    figures = generate_all_capstone_figures(summary, experiments, fig_dir, benchmark_summary=benchmark_summary)

    def embed_fig(key: str, caption_text: str, height_pt: float = 186):
        path = figures.get(key)
        if not path or not path.exists():
            return p(f"图表 {key} 未生成。", "warn")
        return KeepTogether([
            Image(str(path), width=_WIDTH, height=height_pt),
            p(caption_text, "caption"),
        ])

    story: list[Any] = []

    # --- Header & Executive Summary ---
    story.append(p("基于零泄露 LangGraph 研究智能体的 BLE 众包稳健定位结项报告", "title"))
    story.append(p(
        f"Run ID: {run_id} | 策略: {summary.get('policy')} | 状态: {summary.get('status')} | "
        f"协议版本: {summary.get('protocol_version', 'capstone-v1')} | 冻结时间: {summary.get('frozen_at_utc', _MISSING)}",
        "subtitle",
    ))

    id_sel = experiments.get(_mapping(summary.get("holdout_id")).get("selected", ""))
    id_nls = experiments.get(_mapping(summary.get("holdout_id")).get("midterm_nls", ""))
    id_mid = experiments.get(_mapping(summary.get("holdout_id")).get("midterm_winner", ""))
    ood_sel = experiments.get(_mapping(summary.get("holdout_ood")).get("selected", ""))
    ood_nls = experiments.get(_mapping(summary.get("holdout_ood")).get("midterm_nls", ""))
    ood_mid = experiments.get(_mapping(summary.get("holdout_ood")).get("midterm_winner", ""))
    uq_id_norm = _mapping(_mapping(summary.get("conformal_uq")).get("holdout_id_selected")).get("normalized_conformal", {})
    uq_ood_norm = _mapping(_mapping(summary.get("conformal_uq")).get("holdout_ood_selected")).get("normalized_conformal", {})
    cost = _mapping(summary.get("cost_accounting"))

    story.append(make_table(
        ["核心结项维度", "关键证据与实测结论"],
        [
            ["1. 研究的数学问题", "含非对称重尾 NLOS 正偏、锚点坐标漂移、未知系统性 RSSI 校准偏移 b 与共线/聚簇非凸退化几何的二维静态距离定位（外加权 M-估计 + 联合参数估计 + 有限样本置信区校准）。"],
            ["2. 使用的智能体框架", f"LangGraph StateGraph 编排 + 模型 {_text(cost.get('models'))} + 确定性 Python 数学求解与零泄露可观测诊断层；预算 {summary.get('budget')}，实际评估 {summary.get('evaluated_iterations')} 轮，采纳 {summary.get('accepted_iterations')} 轮，早停={summary.get('stopped_early')}。"],
            ["3. 核心数学结果 (ID Holdout, n=384)", f"CEP90: Midterm NLS {_num(id_nls['metrics']['cep90_m']) if id_nls else _MISSING}m -> Midterm Winner {_num(id_mid['metrics']['cep90_m']) if id_mid else _MISSING}m -> Capstone Selected {_num(id_sel['metrics']['cep90_m']) if id_sel else _MISSING}m；>30m 失败率降至 {_num(id_sel['metrics']['failure_rate_over_30m'], percent=True) if id_sel else _MISSING}。"],
            ["4. 泛化结果 (OOD Holdout, n=384)", f"CEP90: Midterm NLS {_num(ood_nls['metrics']['cep90_m']) if ood_nls else _MISSING}m -> Midterm Winner {_num(ood_mid['metrics']['cep90_m']) if ood_mid else _MISSING}m -> Capstone Selected {_num(ood_sel['metrics']['cep90_m']) if ood_sel else _MISSING}m；>30m 失败率降至 {_num(ood_sel['metrics']['failure_rate_over_30m'], percent=True) if ood_sel else _MISSING}。"],
            ["5. 不确定度校准 (Split Conformal)", f"名义 90% 置信半径实测覆盖率：ID={_num(uq_id_norm.get('empirical_coverage'), percent=True)}（均半径 {_num(uq_id_norm.get('mean_radius_m'), digits=2)}m），OOD 偏移下={_num(uq_ood_norm.get('empirical_coverage'), percent=True)}（均半径 {_num(uq_ood_norm.get('mean_radius_m'), digits=2)}m）。"],
        ],
        [1.5, 4.5],
    ))
    story.append(Spacer(1, 6))

    # --- Section 1: Mathematical Problem ---
    story.append(p("一、研究的数学问题与中期遗留瓶颈", "h1"))
    story.append(p(
        "本项目取材于《HarmonyOS 难题发布-第七期》难题 1 中的众包离线位置聚合子问题：给定 m 个帮助设备的报告坐标 l_i in R^2、BLE RSSI 观测 r_i、重复时间窗口测距与可观测元数据，估计单一静态离线目标的二维位置 x in R^2。在路径损耗模型 r_i = A - 10*n*log10(d_i) + b 下，未知系统校准偏移 b（单位 dBm）导致反演测距出现全局乘性缩放 d_i_obs = d_i_true * 10^(-b/(10*n))。同时观测受高斯测距噪声、指数型 NLOS 正偏离群点、帮助设备坐标漂移及共线/聚簇病态几何的复合污染。"
    ))
    story.append(p(
        "中期版本（deepseek-midterm-20261116）通过基础 Huber + 时间稳定性加权将验证/测试 CEP90 降至 11.68m，但暴露了四个根本数学瓶颈：（1）共线几何导致距离目标函数呈现关于锚点主轴对称的非凸双峰镜像极小值，单一质心初始化使 collinear_15 的 CEP90 停留在 49.02m；（2）系统性 RSSI 校准偏移 b 造成所有残差整体偏移，纯 M-估计无法消除；（3）中期将 sqrt(w_i) 放进 SciPy 损失内部（非外加权 M-估计），缺少重降损失，且 adaptive 的硬截断 0.01 与随机元数据导致表现不如 Huber；（4）confidence_radius_m 为未校准启发式，且 >30m 失败率改善置信区间跨零。"
    ))

    # --- Section 2: Mathematical Methods ---
    story.append(p("二、结项用到的数学方法与精确实现", "h1"))
    story.append(p(
        "结项求解器（src/ble_agent/final_solvers.py）将定位问题统一形式化为带 Tikhonov 正则的增广外加权 M-估计问题：min_{x in R^2, b in [-15,15]} sum_i alpha_i * s^2 * rho(e_i(x,b)/s) + 0.5 * lambda * b^2，其中 e_i(x,b) = ||x - l_i||_2 - d_i_obs * 10^(b/(10*n))。全部六种损失（NLS, Huber, Soft-L1, Cauchy, Welsch, Tukey Biweight）均归一化满足 rho(0)=0, rho'(0)=0, rho''(0)=1，使尺度 s 与正则参数 lambda 量纲严格一致。"
    ))
    story.append(make_table(
        ["数学机制", "核心公式与算法设计", "对应解决的病态问题"],
        [
            ["外加权 MM/IRLS + 重降损失", "对凹复合损失以 w_i = alpha_i * rho'(u_i)/u_i 构造二次上界，每步用精确解析雅可比解加权最小二乘子问题并配回溯线搜索保障 J(theta) 单调下降；重降损失（Cauchy/Welsch/Tukey）先经 5 步凸 Huber 预热。", "消除中期内加权失配，强力压制重尾非对称 NLOS 正偏离群点，避免硬阈值截断坍缩。"],
            ["PCA 主轴镜像多起点初始化", "由几何中位数、反距离加权质心、阻尼线性化三边定位及 PCA 法向双侧初值 mu +/- h*v_2 起跑，对局部最优 x* 显式构造主轴镜像 x_mirror = x* - 2<x*-mu, v_2>v_2 再精修，按精确目标值 J 择优。", "直接破解共线/近共线几何的双峰镜像局部极小陷阱，显著消除 >30m 极端错误。"],
            ["Tikhonov 正则联合偏差估计", "在 (x, y, b) in R^3 联合优化并施加 0.5*lambda*b^2 惩罚；环绕几何下 Schur 补信息量大可精准反演 b，退化几何下正则自动将 b 收缩向 0 防止距离-偏差共线性发散。", "消除正/负系统性 RSSI 校准偏移造成的全局测距缩放失真。"],
            ["Gauss-Newton 三明治协方差 + Split Conformal", "在解处由解析雅可比与加权标量残差方差 sigma_r^2 构造同方差三明治尺度 s_UQ = sqrt(tr(Sigma_xx))（自动含 b 的 Schur 补方差膨胀），在搜索未触碰的独立 final_calibration 上执行归一化 Split Conformal 校准。", "给出有限样本分布无关的 90% 边际覆盖保证，并在几何优良场景大幅收窄置信半径。"],
        ],
        [1.2, 2.8, 2.0],
    ))
    story.append(Spacer(1, 6))

    # --- Section 3: LangGraph Research Agent Framework ---
    story.append(p("三、零泄露 LangGraph 数学研究智能体框架", "h1"))
    mean_chars = cost.get("mean_prompt_chars")
    if isinstance(mean_chars, (int, float)) and mean_chars > 0:
        pct_smaller = (1.0 - float(mean_chars) / 62361.0) * 100.0
        prompt_stat_str = f"平均 Prompt 体积 {float(mean_chars) / 1024.0:.1f} KiB（较中期 60.9 KiB 压缩 {pct_smaller:.1f}%）"
    else:
        prompt_stat_str = "紧凑型 JSON 诊断 Prompt（剔除 288 条原始 trial_keys 与潜参数）"
    story.append(p(
        f"本阶段将智能体升级为真正围绕可观测数学特征运转的 LangGraph 研究闭环（src/ble_agent/final_graph.py, final_agent.py, diagnostics.py）：（1）零潜参数泄露——彻底剥离 outlier_rate、mobile_rate、calibration_bias、layout 及场景真名，仅暴露匿名切片 slice_1..slice_6 的残差中位数/MAD、重尾比 q90/q50、残差偏度、锚点 PCA 纵横比、GDOP、多峰分歧率与时间方差比；（2）树状分支回溯——提案显式指定 parent_experiment_id，可从任意历史已测实验分叉并协同改动 1-2 个数学参数；（3）精准脱敏约束反馈与优雅早停——校验器返回结构化错误码与激活字段集合，防止重复撞墙，满足最少评估轮次后允许主动 stop；（4）{prompt_stat_str}，并在 summary.json 完整记录 Token、重试与 API 耗时。"
    ))
    story.append(_CapstoneAgentDiagram(p))
    story.append(Spacer(1, 4))
    branched_count = sum(
        1 for r in records
        if r.get("status") == "evaluated"
        and _mapping(r.get("proposal")).get("parent_experiment_id")
        and _mapping(r.get("proposal")).get("parent_experiment_id") != r.get("input_best_experiment_id")
    )
    story.append(make_table(
        ["智能体运行与成本审计项", "实测记录", "协议/安全边界"],
        [
            ["运行模型与策略", f"policy={summary.get('policy')}, models={_text(cost.get('models'))}", "API 失败绝不暗切本地脚本"],
            ["轮次与评估记账", f"完成 {summary.get('completed_iterations')} 轮 | 有效评估 {summary.get('evaluated_iterations')}/{summary.get('budget')} | 采纳 {summary.get('accepted_iterations')} | 非最优分叉 {branched_count} 次 | 错误 {summary.get('error_iterations')} | 早停={summary.get('stopped_early')}", "仅从验证集档案选型，不含描述性消融"],
            ["校验重试与 Prompt 瘦身", f"总 API 调用 {cost.get('total_api_calls', 0)} 次 | 重试 {cost.get('total_validation_retries', 0)} 次 | 首试通过率 {_num(cost.get('first_attempt_valid_rate'), percent=True)} | 均/最大 Prompt {_num(cost.get('mean_prompt_chars'), digits=0)}/{cost.get('max_prompt_chars', 0)} 字符", "零潜参数、零场景名、零 holdout 接触"],
            ["Token 与耗时记账", f"Prompt {cost.get('prompt_tokens', 0)} (cached {cost.get('cached_tokens', 0)}) + Completion {cost.get('completion_tokens', 0)} = Total {cost.get('total_tokens', 0)} tokens | API 总耗时 {_num(cost.get('total_api_seconds'), digits=2)}s", "每次原始响应在校验前先原子落盘"],
        ],
        [1.5, 2.7, 1.8],
    ))
    story.append(Spacer(1, 6))

    # --- Section 4: Agent Search Trajectory ---
    story.append(p("四、验证集研究轨迹与逐轮假设审计（final_validation, n=288）", "h1"))
    base_val = experiments.get(summary.get("baseline_validation", ""))
    final_val = experiments.get(summary.get("final_validation", ""))
    story.append(p(
        f"初始基线（Capstone NLS，质心初始化，无偏置，均权）验证 CEP90 = {_num(base_val['metrics']['cep90_m']) if base_val else _MISSING}m，中位误差 = {_num(base_val['metrics']['median_error_m']) if base_val else _MISSING}m，>30m 失败率 = {_num(base_val['metrics']['failure_rate_over_30m'], percent=True) if base_val else _MISSING}。"
        f"最终冻结方案（{summary.get('final_validation')}）验证 CEP90 = {_num(final_val['metrics']['cep90_m']) if final_val else _MISSING}m，中位误差 = {_num(final_val['metrics']['median_error_m']) if final_val else _MISSING}m，>30m 失败率 = {_num(final_val['metrics']['failure_rate_over_30m'], percent=True) if final_val else _MISSING}。"
    ))
    story.append(p(f"最终冻结配置：{_text(summary.get('final_method'))}", "body"))

    iter_rows = []
    for rec in records:
        prop = _mapping(rec.get("proposal"))
        dec = _mapping(rec.get("decision"))
        changes = prop.get("changes") or []
        change_txt = "; ".join(f"{c.get('field')}={c.get('value')}" for c in changes) if changes else str(prop.get("action", rec.get("status")))
        cur_m = _mapping(dec.get("current_metrics"))
        cand_m = _mapping(dec.get("candidate_metrics"))
        delta_txt = (
            f"{_num(cur_m.get('cep90_m'), digits=2)} -> {_num(cand_m.get('cep90_m'), digits=2)}m"
            if cand_m else _text(rec.get("status"))
        )
        verdict = "采纳" if dec.get("accepted") else ("早停" if rec.get("status") == "stopped" else ("错误" if rec.get("status") == "error" else "拒绝"))
        n_calls = len(rec.get("model_traces") or [])
        iter_rows.append([
            str(rec.get("iteration_index")),
            f"{prop.get('parent_experiment_id') or '-'}\n-> {change_txt}",
            delta_txt,
            f"{verdict} ({n_calls}次调用)",
            f"证据: {_truncate_words(prop.get('diagnostic_evidence'), 92)}\n假设: {_truncate_words(prop.get('hypothesis'), 92)}",
        ])
    if iter_rows:
        story.append(make_table(
            ["轮次", "父节点与协同改动", "验证 CEP90", "判决 / 调用", "可观测诊断证据与数学假设（节录）"],
            iter_rows,
            [0.35, 1.45, 0.95, 0.75, 2.5],
            cell_style="cell_small",
            compact=True,
        ))
    story.append(Spacer(1, 5))

    # --- Section 5: Frozen ID/OOD Results, Stratified Bootstrap, Conformal UQ ---
    sec5_head: list[Any] = [
        p("五、冻结 ID / OOD Holdout 数学结果、分层 CI 与不确定度校准", "h1"),
        p(
            "所有参数在 frozen_at_utc 冻结后，在全新零碰撞的同分布测试集 final_holdout_id（seeds 71001–71006，384 trials）与未见分布压力集 final_holdout_ood（seeds 81001–81006，384 trials，涵盖 8 锚点极端稀疏 NLOS、-4.0 dBm 负偏差、苛刻共线、共线+偏差耦合与全污染复合场景）上一次性评估，并与未修改的 Midterm NLS、Midterm Winner（Huber+temporal）以及机制消融同场对比。"
        ),
    ]

    comp_order = [
        ("midterm_nls", "Midterm NLS（未改旧基线）"),
        ("midterm_winner", "Midterm Winner（Huber+T）"),
        ("ablation_huber_outer", "消融：外加权 Huber+T"),
        ("ablation_welsch_outer", "消融：外加权 Welsch+T"),
        ("ablation_pca_reflect", "消融：Huber+T+PCA镜像"),
        ("ablation_joint_bias", "消融：+联合校准偏差(lam=8)"),
        ("selected", "Capstone Selected（Agent 冻结）"),
    ]
    ho_rows = []
    for key, label in comp_order:
        ei = experiments.get(_mapping(summary.get("holdout_id")).get(key, ""))
        eo = experiments.get(_mapping(summary.get("holdout_ood")).get(key, ""))
        if not ei and not eo:
            continue
        ho_rows.append([
            label,
            _num(ei["metrics"]["cep90_m"], digits=3) if ei else _MISSING,
            _num(ei["metrics"]["median_error_m"], digits=3) if ei else _MISSING,
            _num(ei["metrics"]["failure_rate_over_30m"], percent=True) if ei else _MISSING,
            _num(eo["metrics"]["cep90_m"], digits=3) if eo else _MISSING,
            _num(eo["metrics"]["median_error_m"], digits=3) if eo else _MISSING,
            _num(eo["metrics"]["failure_rate_over_30m"], percent=True) if eo else _MISSING,
            _num(ei["metrics"]["mean_runtime_ms"], digits=2) if ei else _MISSING,
        ])
    sec5_head.append(make_table(
        ["方法", "ID CEP90", "ID CEP50", "ID >30m", "OOD CEP90", "OOD CEP50", "OOD >30m", "单次耗时ms"],
        ho_rows,
        [1.8, 0.65, 0.65, 0.65, 0.70, 0.70, 0.70, 0.65],
        compact=True,
    ))
    story.append(KeepTogether(sec5_head))
    story.append(Spacer(1, 4))
    story.append(embed_fig("ecdf", "图 1：冻结 ID（左）与 OOD 压力测试（右）绝对定位误差经验累计分布（ECDF），标出 CEP50、CEP90 与 30m 失败阈值。", 170))
    story.append(embed_fig("scenarios", "图 2：ID 六场景（左）与 OOD 六压力场景（右）逐场景 CEP90 对比，重点展示共线（collinear）与校准偏移（calibration / neg_bias）瓶颈突破。", 174))

    # Stratified Bootstrap Table (KeepTogether prevents 1-row orphan split across pages)
    bs_block: list[Any] = [p("5.1 按场景分层配对 Bootstrap 95% 置信区间（2000 次重采样，负值表示结项方案更优）", "h2")]
    bs_rows = []
    for split_lbl, bs_key in (("ID Holdout", "stratified_bootstrap_id"), ("OOD Holdout", "stratified_bootstrap_ood")):
        for comp_key, comp_lbl in (("selected_vs_midterm_nls", "Selected - Midterm NLS"), ("selected_vs_midterm_winner", "Selected - Midterm Winner")):
            bs = _mapping(summary.get(bs_key)).get(comp_key)
            if not isinstance(bs, dict):
                continue
            c90 = bs["cep90_m"]
            c50 = bs["median_error_m"]
            fr = bs["failure_rate_over_30m"]
            bs_rows.append([
                f"{split_lbl} | {comp_lbl}",
                f"{c90['point_estimate']:+.4f}m [{c90['ci95'][0]:+.4f}, {c90['ci95'][1]:+.4f}]",
                f"{c50['point_estimate']:+.4f}m [{c50['ci95'][0]:+.4f}, {c50['ci95'][1]:+.4f}]",
                f"{fr['point_estimate']*100:+.2f}pp [{fr['ci95'][0]*100:+.2f}, {fr['ci95'][1]*100:+.2f}]",
                "不跨零（确认改善）" if fr["ci95"][1] < 0 else "失败率区间跨零（谨慎解读）",
            ])
    if bs_rows:
        bs_block.append(make_table(
            ["配对比较（分层 Bootstrap）", "Delta CEP90 (95% CI)", "Delta CEP50 (95% CI)", "Delta >30m 失败率 (95% CI)", "失败率显著性核查"],
            bs_rows,
            [1.45, 1.35, 1.25, 1.35, 1.0],
            cell_style="cell_small",
            compact=True,
        ))
    story.append(KeepTogether(bs_block))
    story.append(Spacer(1, 5))
    story.append(embed_fig("bootstrap", "图 3：按场景分层配对 Bootstrap 95% 置信区间森林图（CEP90 差值与 >30m 失败率百分点差值）。", 174))

    # Split Conformal UQ Table
    cal_fit = _mapping(summary.get("conformal_uq")).get("calibration_fit_selected", {})
    uq_block: list[Any] = [
        p("5.2 有限样本 Split Conformal 不确定度校准结果（名义覆盖率 90%）", "h2"),
        p(
            f"在搜索完全未见的 final_calibration（n={cal_fit.get('n_calibration', _MISSING)}）上拟合 Split Conformal 校准量：常数半径 q_const = {_num(cal_fit.get('constant_radius_m'), digits=3)}m，Fisher 归一化乘子 q_norm = {_num(cal_fit.get('normalized_multiplier'), digits=3)}（理论有限样本交换性区间 [{_num((cal_fit.get('finite_sample_bounds') or [None, None])[0], percent=True)}, {_num((cal_fit.get('finite_sample_bounds') or [None, None])[1], percent=True)}]）。"
        ),
    ]
    uq_rows = []
    for split_lbl, key in (("ID Holdout (Selected)", "holdout_id_selected"), ("OOD Holdout (Selected)", "holdout_ood_selected")):
        entry = _mapping(summary.get("conformal_uq")).get(key, {})
        for mkey, mlbl in (
            ("raw_fisher", "未校准 Fisher 半径"),
            ("constant_conformal", "常数 Split Conformal"),
            ("normalized_conformal", "Fisher 归一化 Conformal"),
        ):
            sub = _mapping(entry.get(mkey))
            if not sub:
                continue
            ci = sub.get("coverage_wilson_ci95", [None, None])
            uq_rows.append([
                f"{split_lbl} | {mlbl}",
                _num(sub.get("empirical_coverage"), percent=True),
                f"[{_num(ci[0], percent=True)}, {_num(ci[1], percent=True)}]",
                _num(sub.get("mean_radius_m"), digits=2),
                _num(sub.get("median_radius_m"), digits=2),
                _num(sub.get("p90_radius_m"), digits=2),
            ])
    if uq_rows:
        uq_block.append(make_table(
            ["评测集与不确定度方法", "实测覆盖率", "Wilson 95% CI", "均半径(m)", "中位半径(m)", "P90半径(m)"],
            uq_rows,
            [2.1, 0.75, 1.15, 0.7, 0.7, 0.7],
            compact=True,
        ))
    story.append(KeepTogether(uq_block))
    story.append(Spacer(1, 5))
    story.append(embed_fig("conformal_uq", "图 4：名义 90% 置信区域的实测覆盖率与 Wilson 95% CI（左），以及 ID 各场景自适应置信半径（右）。", 174))

    # --- Section 6: Equal-Budget Search Benchmark ---
    if benchmark_summary:
        pols = _mapping(benchmark_summary.get("policies"))
        sec6_head: list[Any] = [
            p("六、等预算搜索对照：智能体框架的客观方法论评估", "h1"),
            p(
                f"在相同验证集（final_validation，288 trials）、相同规范化搜索空间（{benchmark_summary.get('canonical_search_space_size')} 个有效配置）、相同预算 B={benchmark_summary.get('budget')} 次候选评估与完全一致的确定性接受护栏下，正面比较 LangGraph LLM Agent（api）、零泄露规则诊断（diagnostic）、确定性轮询循环坐标搜索（coordinate）与 {benchmark_summary.get('random_seeds')} 组独立种子全局随机搜索（random）。"
            ),
        ]
        b_rows = []
        for key, label in (("api", "LangGraph LLM Agent (API)"), ("diagnostic", "零泄露规则诊断 (Diagnostic)"), ("coordinate", "循环坐标搜索 (Coordinate)")):
            entry = pols.get(key)
            if not entry:
                continue
            b_rows.append([
                label,
                f"{entry.get('evaluated_count')}/{entry.get('budget')} (采纳 {entry.get('accepted_count')})",
                _num(entry["final_validation_metrics"]["cep90_m"], digits=3),
                _num(entry["holdout_id_metrics"]["cep90_m"], digits=3),
                _num(entry["holdout_id_metrics"]["failure_rate_over_30m"], percent=True),
                _num(entry["holdout_ood_metrics"]["cep90_m"], digits=3),
                _num(entry["holdout_ood_metrics"]["failure_rate_over_30m"], percent=True),
            ])
        rand = pols.get("random")
        if rand:
            b_rows.append([
                f"随机搜索 ({rand.get('n_seeds')} 种子: 中位 [最小, 最大])",
                f"{rand.get('budget')}/{rand.get('budget')}",
                f"{rand['validation_cep90_stats']['median']:.3f} [{rand['validation_cep90_stats']['min']:.2f}, {rand['validation_cep90_stats']['max']:.2f}]",
                f"{rand['holdout_id_cep90_stats']['median']:.3f} [{rand['holdout_id_cep90_stats']['min']:.2f}, {rand['holdout_id_cep90_stats']['max']:.2f}]",
                _num(rand.get("holdout_id_failure_mean"), percent=True),
                f"{rand['holdout_ood_cep90_stats']['median']:.3f} [{rand['holdout_ood_cep90_stats']['min']:.2f}, {rand['holdout_ood_cep90_stats']['max']:.2f}]",
                _num(rand.get("holdout_ood_failure_mean"), percent=True),
            ])
        sec6_head.append(make_table(
            ["搜索策略（同预算）", "评估/采纳", "验证 CEP90", "ID CEP90", "ID >30m", "OOD CEP90", "OOD >30m"],
            b_rows,
            [1.75, 0.85, 0.9, 0.9, 0.65, 0.9, 0.65],
            cell_style="cell_small",
            compact=True,
        ))
        story.append(KeepTogether(sec6_head))
        pw = _mapping(benchmark_summary.get("pairwise_stratified_bootstrap"))
        pw_rows = []
        for split_lbl, suffix in (("ID", "id"), ("OOD", "ood")):
            for opp, opp_lbl in (
                ("diagnostic", "Diagnostic"),
                ("coordinate", "Coordinate"),
                ("random_median_seed", "Random(中位种子)"),
            ):
                comp = _mapping(pw.get(f"api_vs_{opp}_{suffix}"))
                if not comp:
                    continue
                c90 = comp["cep90_m"]
                c50 = comp["median_error_m"]
                fr = comp["failure_rate_over_30m"]
                verdict = (
                    "API 显著更低" if c90["ci95"][1] < 0
                    else ("对方显著更低" if c90["ci95"][0] > 0 else "区间跨零（无显著差异）")
                )
                pw_rows.append([
                    f"{split_lbl} | API - {opp_lbl}",
                    f"{c90['point_estimate']:+.3f}m [{c90['ci95'][0]:+.3f}, {c90['ci95'][1]:+.3f}]",
                    f"{c50['point_estimate']:+.3f}m [{c50['ci95'][0]:+.3f}, {c50['ci95'][1]:+.3f}]",
                    f"{fr['point_estimate']*100:+.2f}pp [{fr['ci95'][0]*100:+.2f}, {fr['ci95'][1]*100:+.2f}]",
                    verdict,
                ])
        if pw_rows:
            story.append(KeepTogether([
                Spacer(1, 4),
                make_table(
                    ["API Agent 与等预算基线配对差（分层 Bootstrap）", "Delta CEP90 (95% CI)", "Delta CEP50 (95% CI)", "Delta >30m (95% CI)", "CEP90 统计判定"],
                    pw_rows,
                    [1.6, 1.3, 1.2, 1.25, 0.95],
                    cell_style="cell_small",
                    compact=True,
                ),
            ]))
        story.append(Spacer(1, 5))
        story.append(embed_fig("benchmark", "图 5：等预算验证集最优 CEP90 收敛轨迹（左）与各策略冻结 ID/OOD Holdout 性能对照（右）。", 174))
    else:
        story.append(p("六、等预算搜索对照：智能体框架的客观方法论评估", "h1"))
        story.append(p("本次报告构建未传入 --benchmark-id，等预算对照章节留空；请使用 --benchmark-id 参数离线挂载等预算基准摘要。", "warn"))

    # --- Section 7: Audit, Limitations, Reproduction ---
    story.append(p("七、离线完整性审计、研究局限与复现入口", "h1"))
    if warnings:
        for w in warnings:
            story.append(p(f"• 审计提示：{w}", "warn"))
    else:
        story.append(p("离线完整性审计通过：事前 manifest、4 套切分 seed 零重叠、冻结时间顺序、模型 trace 唯一性与分层 Bootstrap 点估计全部核验一致。", "body"))

    runtime_note = (
        f"单次求解均耗时约 {_num(id_sel['metrics']['mean_runtime_ms'], digits=2)}ms（无条件跑满多起点+镜像）"
        if id_sel else "多起点+镜像精修显著增加单次求解开销"
    )
    by_scen_id = _mapping(uq_id_norm.get("by_scenario"))
    min_scen_note = ""
    if by_scen_id:
        worst_sc = min(by_scen_id.items(), key=lambda kv: float(kv[1].get("empirical_coverage", 1.0)))
        min_scen_note = f"，如最低切片 {worst_sc[0]} 为 {_num(worst_sc[1].get('empirical_coverage'), percent=True)}"
    story.append(p(f"• 研究与建模边界：本工作为固定物理模型下的合成二维静态目标定位研究，固定已知路径损耗指数 n=2.15（决定正则项 lambda*b^2/2 的物理量纲）；不宣称达成 Huawei 生产环境 KPI，未覆盖真实多径标定、楼层拓扑地图、异构终端非统一偏移与移动目标轨迹跟踪。{runtime_note}，端侧部署仍需按几何纵横比条件触发以压缩时延。", "bullet"))
    story.append(p(f"• 统计与方法论边界：分层配对 Bootstrap 条件于当前 6 类 ID / 6 类 OOD 合成场景套件；Split Conformal 有限样本保证针对交换性 ID 集的边际覆盖率（而非逐场景条件覆盖率{min_scen_note}），在 OOD 偏移下会出现可量化覆盖缺口；本次运行仅执行单次 API（非最优分叉 {branched_count} 次），OOD 反向大偏置（ood_neg_bias_12）暴露了窄尺度重降损失 s 与未按 s 缩放的正则项 lambda 之间的梯度耦合权衡。", "bullet"))
    story.append(p(f"• 字体与环境说明：{font_note}", "bullet"))
    story.append(p(
        f"• 离线复现命令：.venv/bin/python scripts/build_final_report.py --run-id {run_id}"
        + (f" --benchmark-id {benchmark_id}" if benchmark_id else "")
        + "（全程离线只读，不调用模型、不重跑仿真、不读取 .env.local）。",
        "bullet",
    ))

    out_pdf = run_dir / "report" / "final_report_zh.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    def chrome(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#cbd5e0"))
        canvas.setLineWidth(0.5)
        canvas.line(42, A4[1] - 34, A4[0] - 42, A4[1] - 34)
        canvas.setFont(latin, 7.2)
        canvas.setFillColor(colors.HexColor("#4a5568"))
        canvas.drawString(42, A4[1] - 29, "BLE CROWDSOURCED LOCALIZATION | CAPSTONE RESEARCH AGENT REPORT")
        canvas.drawRightString(A4[0] - 42, A4[1] - 29, f"Run: {run_id}")
        canvas.drawRightString(A4[0] - 42, 24, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=46,
        bottomMargin=38,
        title=f"BLE Localization Capstone Report ({run_id})",
    )
    doc.build(story, onFirstPage=chrome, onLaterPages=chrome)
    return out_pdf

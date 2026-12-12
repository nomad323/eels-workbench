"""Contract checks for trusted local Python; never an isolation boundary."""
import ast
import importlib.util
from pathlib import Path
from typing import Any

from .block_spec import BlockDefinition, BlockResult, validate_definition
from .kernels.large_arrays import float64_input, has_finite
from .packet import DataPacket
from .plotting import RenderedFigure


FORBIDDEN_IMPORTS = {"subprocess", "socket", "shutil", "requests", "urllib", "http"}


def inspect_hardcoded_numbers(code_str: str) -> list[dict[str, Any]]:
    """AST scan for magic numeric literals inside compute/render functions that should become slider params."""
    tree = ast.parse(code_str)
    findings: list[dict[str, Any]] = []
    allowed_trivial = {0, 1, -1, 2, 0.0, 1.0, 0.5, 2.0, 100, 100.0}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("compute", "render"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                    val = sub.value
                    if val not in allowed_trivial and abs(val) > 1e-6 and abs(val) < 1e8:
                        findings.append({"line": getattr(sub, "lineno", 0), "value": val})
    return findings


def load_definition(code_str, *, is_temporary=True, source_path: Path | None = None):
    """Lint and load an already authorized source file, without evaluating a packet."""
    tree = ast.parse(code_str)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_IMPORTS:
                    raise ValueError(f"积木规范禁止导入外部副作用模块: {root_pkg}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in FORBIDDEN_IMPORTS:
                raise ValueError(f"积木规范禁止导入外部副作用模块: {root_pkg}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("open", "exec", "eval"):
            raise ValueError(f"积木规范禁止直接调用 {node.func.id}() 读写裸路径，请只处理传入的 DataPacket")

    mod_name = f"_custom_block_{abs(hash(code_str)) % 10_000_000}"
    spec = importlib.util.spec_from_loader(mod_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    # Ordinary in-process Python, deliberately not a security sandbox.
    exec(compile(tree, filename=str(source_path or "<reviewed_block>"), mode="exec"), module.__dict__)

    if not hasattr(module, "BLOCK_SPEC") or not isinstance(module.BLOCK_SPEC, BlockDefinition):
        raise ValueError("临时块代码必须定义 `BLOCK_SPEC = BlockDefinition(...)`")
    defn: BlockDefinition = module.BLOCK_SPEC
    defn.is_temporary = is_temporary
    if source_path:
        defn.source_file = str(source_path)

    validate_definition(defn)

    return defn


def dry_run(defn, sample_packet):
    """Exercise the final definition once; never register or persist it."""
    ok, reason = defn.check_compatibility(sample_packet)
    if not ok:
        raise ValueError(f"积木输入契约与当前节点数据包不兼容: {reason}")

    defaults = defn.default_params()
    ctx = {}
    if not defn.native_input:
        sample_packet = sample_packet.copy_with(data=float64_input(sample_packet.data),
                                               haadf=None if sample_packet.haadf is None else float64_input(sample_packet.haadf))
    out_pkt = defn.compute_fn(sample_packet, defaults, ctx)
    if not isinstance(out_pkt, DataPacket):
        raise ValueError("`compute_fn` 必须返回合法的 `DataPacket` 实例")
    if out_pkt.data.ndim != len(out_pkt.axes):
        raise ValueError(f"输出数组维度 ({out_pkt.data.ndim}) 与声明的语义轴 {out_pkt.axes} 数量不一致！")
    if len(set(out_pkt.axes)) != len(out_pkt.axes):
        raise ValueError("输出语义轴不得重名")
    if out_pkt.background is not None and out_pkt.background.shape != out_pkt.data.shape:
        raise ValueError("背景与主科学数组网格不匹配")
    if not has_finite(out_pkt.data):
        raise ValueError("输出数组全部为 NaN/Inf，未通过有效支持域自检")

    figs, metrics, status, status_reason = defn.render_fn(out_pkt, defaults, ctx)
    if not isinstance(figs, list) or len(figs) == 0 or not all(isinstance(f, RenderedFigure) for f in figs):
        raise ValueError("`render_fn` 必须返回至少一张 `RenderedFigure` 预览图")

    if not isinstance(metrics, dict) or status not in ("ok", "needs_review") or not isinstance(status_reason, str):
        raise ValueError("render_fn 须返回指标字典、有效状态和原因文本")
    return BlockResult(packet=out_pkt, figures=figs, metrics=metrics, status=status, status_reason=status_reason)


def validate_and_load_custom_block(code_str, sample_packet, *, is_temporary=True, source_path=None):
    definition = load_definition(code_str, is_temporary=is_temporary, source_path=source_path)
    return definition, dry_run(definition, sample_packet), inspect_hardcoded_numbers(code_str)

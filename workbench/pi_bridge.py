"""Trust boundary and installation lifecycle for locally authored Python blocks.

Executing reviewed Python here has full process privileges. The AST contract
checks in block_validation are lint, NOT containment for arbitrary HTTP submissions.
"""
from hashlib import sha256
import logging
from pathlib import Path
import re
import shutil
from threading import RLock

from .block_spec import BLOCK_CATEGORIES, BLOCK_REGISTRY, register_block
from .block_validation import dry_run, inspect_hardcoded_numbers, load_definition
from .local_files import publish_text
from .smith_templates import generate_scratch_block_template
from .workflow_composer import compose_workflow_for_goal


_LIBRARY_LOCK = RLock()
_TEMP_ID = re.compile(r"tmp_[a-zA-Z0-9_]{1,80}\Z")


def detect_pi_environment():
    pi_bin = shutil.which("pi")
    return {"pi_cli_found": pi_bin is not None, "pi_path": pi_bin, "mode": "local_templates"}


def authorized_source(workspace_dir, submitted, template_prompt=None):
    """Return *server-owned* source, never execute an unchecked editor buffer."""
    if template_prompt is not None:
        template = generate_scratch_block_template(template_prompt)
        if template == submitted:
            return template
    # Only a local reviewer can populate this directory; the API has no writer.
    directory = Path(workspace_dir) / ".pi" / "reviewed_blocks"
    for path in directory.glob("tmp_*.py"):
        if path.is_file() and not path.is_symlink():
            reviewed = path.read_text(encoding="utf-8")
            if reviewed == submitted:
                return reviewed
    raise ValueError("只运行未改动的内置模具或本机人工复核的源码；请先审阅并保存到 .pi/reviewed_blocks/tmp_名称.py")


def _temporary_id(definition):
    if not isinstance(definition.block_id, str) or not _TEMP_ID.fullmatch(definition.block_id):
        raise ValueError("临时块 ID 必须为 tmp_ 加 1–80 个英文字母、数字或下划线")
    return definition.block_id


def install_temporary(definition, source):
    block_id = _temporary_id(definition)
    digest = sha256(source.encode("utf-8")).hexdigest()
    with _LIBRARY_LOCK:
        existing = BLOCK_REGISTRY.get(block_id)
        if existing is not None:
            if existing.is_temporary and existing.source_digest == digest:
                return existing
            raise ValueError("同 ID 积木已存在；不同实现请使用新的 tmp_ ID")
        definition.source_digest = digest
        return register_block(definition)


def promote_block_to_official(workspace_dir, code_str, sample_packet, new_title, category):
    """Trusted local API. Validate final identity/category before publishing any file."""
    if category not in BLOCK_CATEGORIES:
        raise ValueError("未知积木分类")
    definition = load_definition(code_str)
    findings = inspect_hardcoded_numbers(code_str)
    clean_id = "custom_" + _temporary_id(definition)[4:]
    identity = {"block_id": clean_id, "category": category}
    if new_title.strip():
        identity["title"] = new_title.strip()
    overrides = "\n".join(f"BLOCK_SPEC.{key} = {value!r}" for key, value in identity.items())
    source = f"{code_str.rstrip()}\n\n# Promoted block identity.\n{overrides}\n"
    target = workspace_dir / "workbench" / "scratch_blocks" / f"{clean_id}.py"
    with _LIBRARY_LOCK:
        if clean_id in BLOCK_REGISTRY or target.exists():
            raise ValueError("同 ID 正式积木已存在，不会覆盖")
        # Use the same identity for this execution and the saved module. No
        # second import, computation or figure render on a potentially large packet.
        for key, value in identity.items():
            setattr(definition, key, value)
        definition.is_temporary = False
        definition.source_file = str(target)
        dry_run(definition, sample_packet)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            publish_text(target, source)
        except FileExistsError:
            raise ValueError("同 ID 正式积木已存在，不会覆盖") from None
        register_block(definition)
        skill = workspace_dir / ".pi" / "skills" / "eels-block-smith" / "SKILL.md"
        # Free-text user descriptions are catalog data, not agent instructions.
        warning = ""
        if skill.is_file():
            try:
                with skill.open("a", encoding="utf-8") as stream:
                    stream.write(f"\n- `{clean_id}` (分类 `{category}`): `workbench/scratch_blocks/{clean_id}.py`\n")
            except OSError as exc:
                warning = f"正式块已保存并注册，但 Skill 索引追加失败: {exc}"
        else:
            warning = "正式块已保存并注册，但没有找到 Skill 索引"
    return {"promoted_block_id": clean_id, "title": definition.title, "saved_path": str(target),
            "hardcoded_warnings": findings, "warning": warning}


def load_persisted_custom_blocks(workspace_dir):
    """Installed local modules are trusted code, just like the built-in operators."""
    for path in sorted((workspace_dir / "workbench" / "scratch_blocks").glob("custom_*.py")):
        try:
            if path.is_symlink():
                raise ValueError("不加载符号链接")
            definition = load_definition(path.read_text(encoding="utf-8"), is_temporary=False, source_path=path)
            if definition.block_id != path.stem:
                raise ValueError("正式块 ID 必须与文件名相同")
            if definition.block_id in BLOCK_REGISTRY:
                raise ValueError("同 ID 积木已注册")
            register_block(definition)
        except Exception as exc:
            logging.getLogger(__name__).warning("未加载本机积木 %s: %s", path.name, exc)

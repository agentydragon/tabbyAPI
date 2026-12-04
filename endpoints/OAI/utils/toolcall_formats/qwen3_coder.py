import re
import json
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, coerce_param_value

"""
Qwen3.5 / Qwen3-Coder - pseudo-XML syntax

Raw format:
    <tool_call>
        <function=__FUNCTION_NAME__>
            <parameter=__PARAMETER_NAME_1__>
                __PARAMETER_1__
            </parameter>
            <parameter=__PARAMETER_NAME_2__>
                __PARAMETER_2__
            </parameter>
            ...
        </function>
    </tool_call>
"""

# TODO: the outer <tool_call> wrapper is supposedly optional in some deployments; the parser
#   handles both, but detecting tool calls in the stream currently relies on <tool_call> being
#   emitted by the model.

TOOLCALL_START = "<tool_call>"
TOOLCALL_END = "</tool_call>"

DETECT = FormatSignature(
    template_markers=("<tool_call>", "<function="),
    special_tokens=("<tool_call>", "</tool_call>"),
    architectures=("Qwen3_5", "Qwen3Next", "Qwen4", "Qwen3Coder", "Step3", "NemotronH"),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNC = re.compile(r"<function=([^>\s]+)[^>]*>(.*?)</function>", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>\s]+)[^>]*>(.*?)</parameter>", re.DOTALL)


def strip_parameter_delimiters(value: str) -> str:
    """Remove the single newline on each side of a value in the Qwen template."""
    return value.removeprefix("\n").removesuffix("\n")


def parse_toolcalls(text: str, param_types=None, *, complete=False) -> list[ToolCall]:
    # If there are outer <tool_call> wrappers, unwrap them; otherwise use the whole text
    segments: list[tuple[str, str]] = []  # (raw, inner)
    outer_matches = list(_OUTER.finditer(text))
    if outer_matches:
        is_wrapped = False
        for m in outer_matches:
            segments.append((m.group(0), m.group(1)))
    else:
        # No outer wrapper — look for bare <function=...> blocks
        is_wrapped = True
        segments = [(text, text)]

    results = []
    for _, inner in segments:
        if complete and _FUNC.sub("", inner).strip():
            return []
        for fm in _FUNC.finditer(inner):
            func_name = fm.group(1)
            func_body = fm.group(2)
            if complete and _PARAM.sub("", func_body).strip():
                return []
            declared = (param_types or {}).get(func_name, {})
            args: dict[str, any] = {}
            for pm in _PARAM.finditer(func_body):
                key = pm.group(1).strip()
                value = pm.group(2)
                kind = declared.get(key)
                if kind == "string":
                    args[key] = strip_parameter_delimiters(value)
                else:
                    args[key] = coerce_param_value(value, kind)

            args_json = json.dumps(args, ensure_ascii=False)
            results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    xlogger.debug(
        f"qwen3_coder: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results, "is_wrapped": is_wrapped},
    )
    return results


def parse_complete_frame(text, param_types):
    return parse_toolcalls(text, param_types, complete=True)


def call_grammar(functions):
    from common.errors import GrammarParseError
    from endpoints.OAI.utils.toolcall_grammar import excluding

    def tag_name(name):
        if not re.fullmatch(r"[^<>\s=]+", name):
            raise GrammarParseError(f"Cannot represent {name!r} as a Qwen tool tag.")
        return name

    rules = [
        "body: " + " | ".join(f"fn{i}" for i in range(len(functions))),
        'raw_param[lazy]: RAW "</parameter>"',
        "RAW: " + excluding("</parameter>", "</function>", TOOLCALL_START, TOOLCALL_END),
    ]
    for i, fn in enumerate(functions):
        schema = fn.parameters
        if schema.get("type") != "object" or set(schema) - {
            "type",
            "properties",
            "required",
            "additionalProperties",
            "title",
            "description",
        }:
            raise GrammarParseError(f"Unsupported Qwen parameter schema for {fn.name}.")
        props = schema.get("properties", {})
        if not isinstance(props, dict) or not isinstance(schema.get("required", []), list):
            raise GrammarParseError(f"Invalid properties or required keys for {fn.name}.")
        if not all(isinstance(key, str) for key in schema.get("required", [])):
            raise GrammarParseError(f"Invalid required key for {fn.name}.")
        required = set(schema.get("required", []))
        if not required <= props.keys():
            raise GrammarParseError(f"Undeclared required parameter for {fn.name}.")
        fields = []
        for j, (name, prop) in enumerate(props.items()):
            key = f"p{i}_{j}"
            if not isinstance(prop, dict):
                raise GrammarParseError(f"Unsupported Qwen schema for {name}.")
            if prop.get("type") == "string":
                if set(prop) - {"type", "description", "title", "default", "examples"}:
                    raise GrammarParseError(f"Unsupported constraint on raw string {name}.")
                value = "raw_param"
            elif prop.get("type") in ("integer", "number", "boolean", "object", "array", "null"):
                value = f'v{i}_{j} "</parameter>"'
                rules.append(f"v{i}_{j}: %json " + json.dumps(prop))
            else:
                raise GrammarParseError(f"Qwen parameter {name} needs a single declared type.")
            rules.append(f"{key}: {json.dumps('<parameter=' + tag_name(name) + '>')} {value} ws")
            fields.append(key if name in required else key + "?")
        rules.append(
            f"fn{i}: {json.dumps('<function=' + tag_name(fn.name) + '>')} ws "
            + " ".join(fields)
            + ' "</function>"'
        )
    return rules

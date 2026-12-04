from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import BytesIO

from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.generation.get_llm import get_llm, invoke_llm
from src.generation.visuals import (
    generate_cloudflare_flux_image,
    is_cloudflare_flux_configured,
)


@dataclass(frozen=True)
class StepCard:
    text: str


@dataclass(frozen=True)
class StepScene:
    action: str
    object: str
    setting: str
    participants: int


_STEP_LINE = re.compile(r"^\s{0,3}(?:\d+[.)]|[-*+])\s+(.*)$")
_ACTIONS = {
    "running", "searching", "hiding", "passing", "throwing", "catching",
    "tagging", "carrying", "collecting", "dividing", "building", "crossing",
    "planning", "waiting", "celebrating", "pointing", "playing",
}
_OBJECTS = {
    "flag", "ball", "map", "card", "key", "rope", "cone", "box", "treasure",
    "tree", "torch", "basket", "compass", "star", "none",
}
_SETTINGS = {"forest", "field", "indoor", "beach", "night"}
_FONT_CANDIDATES = (
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
)


def extract_step_cards(output: str) -> list[StepCard]:
    """Extract the flat list under the activity's step-by-step heading."""
    in_steps = False
    steps: list[str] = []

    for line in output.splitlines():
        stripped = line.strip()
        is_heading = (
            stripped.startswith("**") and stripped.endswith("**")
        ) or re.match(r"^#{1,6}\s+", stripped)

        if is_heading:
            heading = re.sub(r"[*_#]", "", stripped).strip().lower()
            in_steps = heading == "spelregels in stappen"
            continue

        if not in_steps or not stripped:
            continue

        match = _STEP_LINE.match(line)
        if match:
            steps.append(match.group(1).strip())
        elif steps:
            continuation = re.sub(r"^\s*[-*+]\s+", "", stripped)
            steps[-1] = f"{steps[-1]} {continuation}".strip()

    return [
        StepCard(re.sub(r"\*\*|__", "", text).strip())
        for text in steps
        if text.strip()
    ]


def concise_step_description(text: str, max_chars: int = 90) -> str:
    """Return one short, readable sentence for the visual step card."""
    description = re.sub(r"\[Spel\s+\d+\]", "", text)
    description = re.sub(r"\*\*|__|`", "", description)
    description = " ".join(description.split())
    description = re.sub(r"\s+([.,!?;:])", r"\1", description)
    description = re.split(r"(?<=[.!?])\s+", description, maxsplit=1)[0]

    if len(description) <= max_chars:
        return description
    shortened = description[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{shortened}…"


def _infer_step_scene(text: str) -> StepScene:
    lower = text.lower()
    if any(word in lower for word in ("zoek", "vind", "speur")):
        action = "searching"
    elif any(word in lower for word in ("verstop", "verberg")):
        action = "hiding"
    elif any(word in lower for word in ("verdeel", "teams", "groepjes")):
        action = "dividing"
    elif any(word in lower for word in ("geef door", "pass", "doorgeef")):
        action = "passing"
    elif any(word in lower for word in ("gooi", "werp")):
        action = "throwing"
    elif any(word in lower for word in ("vang", "vangen", "catch")):
        action = "catching"
    elif any(word in lower for word in ("tik", "tikker", "achtervolg")):
        action = "tagging"
    elif any(word in lower for word in ("breng", "draag", "verplaats")):
        action = "carrying"
    elif any(word in lower for word in ("verzamel", "raap", "pak")):
        action = "collecting"
    elif any(word in lower for word in ("bouw", "maak", "construct")):
        action = "building"
    elif any(word in lower for word in ("steek over", "oversteek", "cross")):
        action = "crossing"
    elif any(word in lower for word in ("overleg", "bespreek", "plan")):
        action = "planning"
    elif any(word in lower for word in ("wacht", "blijf")):
        action = "waiting"
    elif any(word in lower for word in ("win", "vier", "juich")):
        action = "celebrating"
    elif any(word in lower for word in ("ren", "loop", "rennen", "loop naar")):
        action = "running"
    elif any(word in lower for word in ("wijs", "toon", "laat zien")):
        action = "pointing"
    else:
        action = "playing"

    object_matches = (
        (("vlag", "finish", "doel"), "flag"),
        (("bal",), "ball"),
        (("kaart", "brief", "boodschap"), "card"),
        (("route", "plattegrond", "map"), "map"),
        (("sleutel", "key"), "key"),
        (("touw", "koord"), "rope"),
        (("kegel", "pion"), "cone"),
        (("kist", "doos", "voorwerp"), "box"),
        (("schat",), "treasure"),
        (("boom", "bos"), "tree"),
        (("fakkel",), "torch"),
        (("mand", "emmer"), "basket"),
        (("kompas",), "compass"),
    )
    obj = next(
        (candidate for words, candidate in object_matches if any(word in lower for word in words)),
        "star",
    )
    if "bos" in lower:
        setting = "forest"
    elif any(word in lower for word in ("binnen", "lokaal", "zaal")):
        setting = "indoor"
    elif any(word in lower for word in ("strand", "zee")):
        setting = "beach"
    elif any(word in lower for word in ("nacht", "donker")):
        setting = "night"
    else:
        setting = "field"
    participants = 4 if any(word in lower for word in ("teams", "groepjes", "groep")) else 2
    return StepScene(action, obj, setting, participants)


def _parse_scene_response(
    response: str, steps: list[str]
) -> tuple[list[StepScene], list[int]]:
    start = response.find("[")
    if start < 0:
        raise ValueError("Scene-planner antwoord bevat geen JSON-lijst.")
    parsed, _ = json.JSONDecoder().raw_decode(response[start:])
    if not isinstance(parsed, list) or len(parsed) != len(steps):
        raise ValueError("Scene-planner antwoord bevat niet één scène per stap.")

    scenes: list[StepScene] = []
    fallback_steps: list[int] = []
    for index, (item, step) in enumerate(zip(parsed, steps), start=1):
        if not isinstance(item, dict):
            scenes.append(_infer_step_scene(step))
            fallback_steps.append(index)
            continue
        inferred = _infer_step_scene(step)
        action = item.get("action")
        obj = item.get("object")
        setting = item.get("setting")
        participants = item.get("participants")
        valid = (
            action in _ACTIONS
            and obj in _OBJECTS
            and setting in _SETTINGS
            and isinstance(participants, int)
            and 1 <= participants <= 4
        )
        if not valid:
            fallback_steps.append(index)
        scenes.append(
            StepScene(
                action=action if action in _ACTIONS else inferred.action,
                object=obj if obj in _OBJECTS else inferred.object,
                setting=setting if setting in _SETTINGS else inferred.setting,
                participants=(
                    participants
                    if isinstance(participants, int) and 1 <= participants <= 4
                    else inferred.participants
                ),
            )
        )
    return scenes, fallback_steps


def generate_step_scenes(
    theme: str, title: str, steps: list[str]
) -> tuple[list[StepScene], list[int]]:
    if not steps:
        return [], []

    step_list = "\n".join(f"{index}. {text}" for index, text in enumerate(steps, start=1))
    prompt = f"""Design one specific, easy-to-read vector illustration scene for each youth-game step.
Use the physical action and concrete object named in each step. Make scenes visually distinct;
do not use a generic group portrait. Keep the same simple children's picture-book style.
Theme: {theme}
Activity: {title}
Steps:
{step_list}

Return ONLY a JSON array with exactly {len(steps)} objects in the same order. Each object must
have: "action" (one of {_ACTIONS}), "object" (one of {_OBJECTS}), "setting" (one of {_SETTINGS}),
and "participants" (integer 1-4). Use the most important object and the physical action.
"""
    try:
        raw_response = invoke_llm(get_llm(temperature=0.1), prompt)
        return _parse_scene_response(raw_response, steps)
    except Exception as exc:
        print(f"[step_plan] Scene planning failed; infer scenes from the steps: {exc}")
        return [_infer_step_scene(step) for step in steps], list(range(1, len(steps) + 1))


def _svg_background(scene: StepScene) -> str:
    colors = {
        "night": ("#172554", "#334155"),
        "indoor": ("#DBEAFE", "#B6A88A"),
        "beach": ("#BFE9FF", "#F5D99A"),
        "forest": ("#C9EDFF", "#8BCB82"),
        "field": ("#C9EDFF", "#9BD18B"),
    }
    sky, ground = colors[scene.setting]
    parts = [
        f'<rect width="560" height="560" rx="28" fill="{sky}"/>',
        f'<path d="M0 390 Q130 350 280 390 T560 375 V560 H0Z" fill="{ground}"/>',
    ]
    if scene.setting == "forest":
        for x, scale in ((36, 0.8), (470, 0.9), (520, 0.65)):
            parts.append(
                f'<g transform="translate({x} 280) scale({scale})">'
                '<path d="M0 40V150" stroke="#795548" stroke-width="24"/>'
                '<circle cy="0" r="48" fill="#397A4A"/>'
                '<circle cx="-28" cy="28" r="36" fill="#4F9957"/>'
                '<circle cx="30" cy="30" r="34" fill="#5BAA62"/></g>'
            )
    elif scene.setting == "indoor":
        parts.extend(
            (
                '<rect x="34" y="58" width="118" height="128" rx="10" fill="#FFF8E7" stroke="#8A9AA8" stroke-width="8"/>',
                '<path d="M93 58V186M34 122H152" stroke="#8A9AA8" stroke-width="6"/>',
            )
        )
    elif scene.setting == "beach":
        parts.append('<path d="M0 360 Q160 315 300 360 T560 345" fill="none" stroke="#5CB8D1" stroke-width="24"/>')
    elif scene.setting == "night":
        parts.append('<circle cx="465" cy="88" r="42" fill="#FDE68A"/>')
        for x, y in ((110, 82), (210, 135), (350, 70), (500, 205)):
            parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#FFFFFF"/>')
    else:
        parts.append('<circle cx="470" cy="88" r="42" fill="#FFD166"/>')
    return "".join(parts)


def _svg_person(x: int, y: int, shirt: str, action: str) -> str:
    if action in {"running", "tagging", "crossing", "throwing"}:
        arms = f'<path d="M{x} {y-46} l-42 -24 M{x} {y-46} l44 -4"/>'
        legs = f'<path d="M{x} {y+5} l-40 42 M{x} {y+5} l45 18"/>'
    elif action in {"searching", "pointing", "catching"}:
        arms = f'<path d="M{x} {y-46} l-40 18 M{x} {y-46} l48 -20"/>'
        legs = f'<path d="M{x} {y+5} l-26 48 M{x} {y+5} l28 48"/>'
    elif action == "celebrating":
        arms = f'<path d="M{x} {y-46} l-42 -48 M{x} {y-46} l42 -48"/>'
        legs = f'<path d="M{x} {y+5} l-32 48 M{x} {y+5} l32 48"/>'
    else:
        arms = f'<path d="M{x} {y-46} l-42 14 M{x} {y-46} l42 14"/>'
        legs = f'<path d="M{x} {y+5} l-28 48 M{x} {y+5} l28 48"/>'
    return (
        f'<g fill="none" stroke="#263238" stroke-width="12" stroke-linecap="round" '
        f'stroke-linejoin="round">{arms}{legs}'
        f'<path d="M{x} {y-52} V{y+8}" stroke="{shirt}" stroke-width="27"/></g>'
        f'<circle cx="{x}" cy="{y-82}" r="26" fill="#F2C6A0" stroke="#263238" stroke-width="5"/>'
        f'<path d="M{x-22} {y-87} q22 -32 44 0" fill="#49352D"/>'
        f'<circle cx="{x-9}" cy="{y-80}" r="3" fill="#263238"/>'
        f'<circle cx="{x+9}" cy="{y-80}" r="3" fill="#263238"/>'
        f'<path d="M{x-7} {y-68} q7 7 14 0" fill="none" stroke="#9A4D3A" stroke-width="3"/>'
    )


def _svg_object(name: str, x: int, y: int) -> str:
    if name == "ball":
        return f'<circle cx="{x}" cy="{y}" r="32" fill="#F97316" stroke="#FFFFFF" stroke-width="6"/><path d="M{x-22} {y-18}q22 20 44 0M{x-22} {y+18}q22-20 44 0" fill="none" stroke="#FFFFFF" stroke-width="4"/>'
    if name == "flag":
        return f'<path d="M{x} {y-48}v100" stroke="#654321" stroke-width="8"/><path d="M{x+3} {y-46}h66l-18 22 18 22H{x+3}Z" fill="#EF476F"/>'
    if name in {"map", "card"}:
        return f'<rect x="{x-38}" y="{y-45}" width="76" height="90" rx="8" fill="#FFFDF5" stroke="#46566B" stroke-width="5"/><path d="M{x-22} {y-18}l16-12 14 14 16-10M{x-20} {y+15}h42" fill="none" stroke="#47A3A8" stroke-width="6"/>'
    if name == "key":
        return f'<circle cx="{x-18}" cy="{y}" r="24" fill="none" stroke="#F4B942" stroke-width="12"/><path d="M{x+6} {y}h50m-16 0v16m-14-16v12" stroke="#F4B942" stroke-width="12" stroke-linecap="round"/>'
    if name == "rope":
        return f'<path d="M{x-45} {y+18}c-40-60 40-60 0-5s40 55 0-5 40-55 45 4" fill="none" stroke="#D18B47" stroke-width="12" stroke-linecap="round"/>'
    if name == "tree":
        return f'<path d="M{x} {y-2}v62" stroke="#795548" stroke-width="22"/><circle cx="{x}" cy="{y-32}" r="46" fill="#438A52"/><circle cx="{x-28}" cy="{y-4}" r="30" fill="#5BAA62"/>'
    if name == "cone":
        return f'<path d="M{x} {y-45}l38 82h-76Z" fill="#F97316" stroke="#FFFFFF" stroke-width="5"/><path d="M{x-23} {y+13}h46" stroke="#FFFFFF" stroke-width="8"/>'
    if name in {"box", "treasure", "basket"}:
        color = "#C88A45" if name != "treasure" else "#E9B949"
        return f'<rect x="{x-44}" y="{y-27}" width="88" height="62" rx="6" fill="{color}" stroke="#714F2A" stroke-width="6"/><path d="M{x-44} {y-5}h88M{x} {y-27}v62" stroke="#714F2A" stroke-width="6"/>'
    if name == "torch":
        return f'<path d="M{x-10} {y-4}h20l-5 60h-10Z" fill="#805A3B"/><path d="M{x} {y-60}c35 28 20 50 0 55-22-9-33-30 0-55Z" fill="#FF9F1C" stroke="#FDE68A" stroke-width="6"/>'
    if name == "compass":
        return f'<circle cx="{x}" cy="{y}" r="42" fill="#FFFDF5" stroke="#52616B" stroke-width="6"/><path d="M{x} {y-31}l14 38-14-8-14 8Z" fill="#EF476F"/><circle cx="{x}" cy="{y}" r="5" fill="#52616B"/>'
    if name == "star":
        return f'<path d="M{x} {y-44}l14 30 33 4-24 22 7 34-30-16-30 16 7-34-24-22 33-4Z" fill="#FFD166" stroke="#FFFFFF" stroke-width="5"/>'
    return ""


def _scene_layout(scene: StepScene) -> tuple[list[tuple[int, int, str]], list[tuple[str, int, int]]]:
    if scene.action == "dividing":
        people = [(110, 330, "#3A86FF"), (190, 330, "#3A86FF"),
                  (370, 330, "#EF476F"), (450, 330, "#EF476F")]
        objects = []
    elif scene.action in {"passing", "throwing", "catching", "tagging"}:
        people = [(120, 330, "#3A86FF"), (440, 330, "#EF476F")]
        objects = [(scene.object, 280, 278)]
    elif scene.action in {"searching", "hiding"}:
        people = [(190, 330, "#3A86FF")]
        objects = [(scene.object, 400, 310)]
    elif scene.action in {"carrying", "collecting", "building"}:
        people = [(185, 330, "#3A86FF"), (420, 330, "#EF476F")]
        objects = [(scene.object, 315, 310)]
    elif scene.action in {"celebrating", "dividing"}:
        people = [(140, 330, "#3A86FF"), (280, 330, "#3A86FF"), (420, 330, "#EF476F")]
        objects = [(scene.object, 280, 190)]
    else:
        people = [(175, 330, "#3A86FF"), (400, 330, "#EF476F")]
        objects = [(scene.object, 290, 300)]
    return people[:scene.participants] if scene.action not in {"dividing", "celebrating"} else people, objects


def render_step_scene_svg(
    scene: StepScene, number: int, responsive: bool = False
) -> str:
    people, objects = _scene_layout(scene)
    elements = [_svg_background(scene)]
    for name, x, y in objects:
        elements.append(_svg_object(name, x, y))
    for index, (x, y, color) in enumerate(people):
        action = scene.action if index == 0 else ("catching" if scene.action == "passing" else "running")
        elements.append(_svg_person(x, y, color, action))
    if scene.action in {"running", "tagging", "crossing", "carrying", "passing"}:
        elements.append('<path d="M250 232h74m-18-15 18 15-18 15" fill="none" stroke="#FFFFFF" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>')
    if scene.action == "searching":
        elements.append('<circle cx="248" cy="272" r="30" fill="none" stroke="#263238" stroke-width="8"/><path d="m270 294 24 24" stroke="#263238" stroke-width="9" stroke-linecap="round"/>')
    if scene.action == "dividing":
        elements.append('<path d="M280 260v140" stroke="#FFFFFF" stroke-width="6" stroke-dasharray="12 10"/>')
    if scene.action == "planning":
        elements.append('<circle cx="260" cy="180" r="8" fill="#FFFFFF"/><circle cx="280" cy="180" r="8" fill="#FFFFFF"/><circle cx="300" cy="180" r="8" fill="#FFFFFF"/>')
    elements.append(
        f'<circle cx="70" cy="70" r="42" fill="#1D4ED8" stroke="#FFFFFF" stroke-width="6"/>'
        f'<text x="70" y="87" text-anchor="middle" font-family="Arial,sans-serif" '
        f'font-size="48" font-weight="700" fill="#FFFFFF">{number}</text>'
    )
    width = "100%" if responsive else "560"
    height = "100%" if responsive else "560"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        'viewBox="0 0 560 560" role="img">'
        + "".join(elements)
        + "</svg>"
    )


def render_step_plan_svg(scenes: list[StepScene]) -> bytes:
    if not scenes:
        raise ValueError("Er zijn geen scènes om weer te geven.")
    columns = min(3, len(scenes))
    tile = 560
    gap = 24
    margin = 24
    rows = (len(scenes) + columns - 1) // columns
    width = margin * 2 + columns * tile + (columns - 1) * gap
    height = margin * 2 + rows * tile + (rows - 1) * gap
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    ]
    for index, scene in enumerate(scenes, start=1):
        x = margin + ((index - 1) % columns) * (tile + gap)
        y = margin + ((index - 1) // columns) * (tile + gap)
        tile_svg = render_step_scene_svg(scene, index)
        contents = tile_svg[tile_svg.index(">") + 1 : tile_svg.rfind("</svg>")]
        elements.append(f'<svg x="{x}" y="{y}" width="{tile}" height="{tile}" viewBox="0 0 560 560">{contents}</svg>')
    elements.append("</svg>")
    return "".join(elements).encode("utf-8")


def _load_number_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for _, bold in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(bold, 48)
        except OSError:
            continue
    return ImageFont.load_default(size=48)


def _scene_keywords(scene: StepScene) -> str:
    action_words = {
        "running": "ren",
        "searching": "zoek",
        "hiding": "verstop",
        "passing": "geef door",
        "throwing": "gooi",
        "catching": "vang",
        "tagging": "tik",
        "carrying": "breng",
        "collecting": "verzamel",
        "dividing": "verdeel teams",
        "building": "bouw",
        "crossing": "steek over",
        "planning": "overleg",
        "waiting": "wacht",
        "celebrating": "juich",
        "pointing": "wijs",
        "playing": "speel",
    }
    object_words = {
        "flag": "vlag",
        "ball": "bal",
        "map": "kaart",
        "card": "kaart",
        "key": "sleutel",
        "rope": "touw",
        "cone": "kegel",
        "box": "doos",
        "treasure": "schat",
        "tree": "boom",
        "torch": "fakkel",
        "basket": "mand",
        "compass": "kompas",
        "star": "doel",
        "none": "",
    }
    return f"{action_words[scene.action]} {object_words[scene.object]}".strip()


def render_simple_step_illustration(step_text: str, setting: str = "field") -> bytes:
    """Draw a local vector-style action scene without any instruction text."""
    text = step_text.lower()
    image = Image.new("RGB", (560, 560), "#DDF0FF")
    draw = ImageDraw.Draw(image)
    draw.ellipse((420, 42, 500, 122), fill="#FFD166")
    draw.rectangle((0, 390, 560, 560), fill="#A8D8A0")
    if setting == "forest":
        for x in (45, 505):
            draw.rectangle((x - 10, 250, x + 10, 410), fill="#795548")
            draw.ellipse((x - 55, 190, x + 55, 305), fill="#438A52")
            draw.ellipse((x - 42, 220, x + 45, 320), fill="#5BAA62")
    elif setting == "indoor":
        draw.rectangle((35, 55, 155, 190), fill="#FFF8E7", outline="#8A9AA8", width=8)
        draw.line((95, 55, 95, 190), fill="#8A9AA8", width=6)
        draw.line((35, 120, 155, 120), fill="#8A9AA8", width=6)
    elif setting == "night":
        image = Image.new("RGB", (560, 560), "#172554")
        draw = ImageDraw.Draw(image)
        draw.ellipse((420, 42, 500, 122), fill="#FDE68A")
        draw.rectangle((0, 390, 560, 560), fill="#334155")
        for x, y in ((110, 82), (210, 135), (350, 70), (500, 205)):
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#FFFFFF")
    elif setting == "beach":
        draw.rectangle((0, 350, 560, 405), fill="#5CB8D1")
        draw.rectangle((0, 405, 560, 560), fill="#F5D99A")

    def person(x: int, y: int, color: str, running: bool = False) -> None:
        draw.ellipse((x - 22, y - 105, x + 22, y - 61), fill="#F2C6A0", outline="#263238", width=5)
        draw.line((x, y - 61, x, y + 8), fill=color, width=13)
        if running:
            draw.line((x, y - 42, x - 48, y - 5), fill="#263238", width=9)
            draw.line((x, y - 42, x + 42, y - 72), fill="#263238", width=9)
            draw.line((x, y + 8, x - 40, y + 55), fill="#263238", width=9)
            draw.line((x, y + 8, x + 48, y + 25), fill="#263238", width=9)
        else:
            draw.line((x, y - 42, x - 42, y - 8), fill="#263238", width=9)
            draw.line((x, y - 42, x + 42, y - 8), fill="#263238", width=9)
            draw.line((x, y + 8, x - 28, y + 65), fill="#263238", width=9)
            draw.line((x, y + 8, x + 28, y + 65), fill="#263238", width=9)

    def target(x: int, y: int) -> None:
        if any(word in text for word in ("vlag", "doel", "eindpunt", "finish")):
            draw.line((x, y - 48, x, y + 34), fill="#554B4B", width=8)
            draw.polygon(((x, y - 48), (x + 62, y - 28), (x, y - 6)), fill="#EF476F")
        elif any(word in text for word in ("bal", "ball")):
            draw.ellipse((x - 30, y - 30, x + 30, y + 30), fill="#F77F00", outline="#FFFFFF", width=6)
            draw.arc((x - 18, y - 18, x + 18, y + 18), 30, 240, fill="#FFFFFF", width=5)
        elif any(word in text for word in ("kaart", "brief", "code", "boodschap")):
            draw.rounded_rectangle((x - 38, y - 42, x + 38, y + 42), radius=8, fill="#FFFFFF", outline="#435466", width=5)
            draw.line((x - 20, y - 16, x + 20, y - 16), fill="#60A5FA", width=6)
            draw.line((x - 20, y + 2, x + 15, y + 2), fill="#60A5FA", width=6)
        else:
            draw.polygon(((x, y - 42), (x + 13, y - 12), (x + 44, y - 8),
                          (x + 20, y + 13), (x + 27, y + 44), (x, y + 27),
                          (x - 27, y + 44), (x - 20, y + 13), (x - 44, y - 8),
                          (x - 13, y - 12)), fill="#FFD166", outline="#FFFFFF")

    if any(word in text for word in ("verdeel", "teams", "groepjes", "groep in")):
        for x in (120, 185, 375, 440):
            person(x, 330, "#3A86FF" if x < 280 else "#EF476F")
        draw.line((280, 265, 280, 385), fill="#FFFFFF", width=6)
    elif any(word in text for word in ("zoek", "vind", "speur", "verstop")):
        person(190, 330, "#3A86FF")
        target(390, 315)
        draw.ellipse((230, 245, 302, 317), outline="#263238", width=8)
        draw.line((286, 302, 326, 344), fill="#263238", width=9)
    elif any(word in text for word in ("gooi", "werp", "pass", "geef door", "doorgeef")):
        person(120, 330, "#3A86FF")
        person(440, 330, "#EF476F")
        target(280, 295)
        draw.line((175, 245, 242, 245), fill="#FFFFFF", width=7)
        draw.polygon(((242, 245), (222, 233), (222, 257)), fill="#FFFFFF")
    else:
        running = any(word in text for word in ("ren", "loop", "breng", "haal", "tik", "ga naar"))
        person(180, 330, "#3A86FF", running=running)
        target(410, 315)
        if running:
            draw.line((235, 250, 300, 250), fill="#FFFFFF", width=7)
            draw.polygon(((300, 250), (280, 238), (280, 262)), fill="#FFFFFF")
        else:
            person(370, 330, "#EF476F")

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_step_scene_png(scene: StepScene, number: int) -> bytes:
    image = render_simple_step_illustration(_scene_keywords(scene), scene.setting)
    return render_numbered_step_image(image, number)


def render_numbered_step_image(image_bytes: bytes, number: int) -> bytes:
    """Add only a step number to one generated illustration."""
    with Image.open(BytesIO(image_bytes)) as source:
        tile = ImageOps.fit(source.convert("RGB"), (560, 560))

    draw = ImageDraw.Draw(tile)
    font = _load_number_font()
    badge = (28, 28, 112, 112)
    draw.ellipse(badge, fill="#1D4ED8", outline="#FFFFFF", width=5)
    label = str(number)
    bounds = draw.textbbox((0, 0), label, font=font)
    label_width = bounds[2] - bounds[0]
    label_height = bounds[3] - bounds[1]
    x = badge[0] + (badge[2] - badge[0] - label_width) // 2
    y = badge[1] + (badge[3] - badge[1] - label_height) // 2 - bounds[1]
    draw.text((x, y), label, fill="#FFFFFF", font=font)

    buffer = BytesIO()
    tile.save(buffer, format="PNG")
    return buffer.getvalue()


def prepare_numbered_step_images(
    scenes: list[StepScene],
) -> list[tuple[int, bytes]]:
    numbered_images = []
    use_flux = is_cloudflare_flux_configured()

    for index, scene in enumerate(scenes, start=1):
        if use_flux:
            prompt = (
                "Create a square, polished 2D storybook illustration of a friendly "
                "group activity. This must be an illustration, not a document, poster, "
                "sign, or instruction card. STRICT RULE: include absolutely no visible "
                "text of any kind: no words, pseudo-text, letters, digits, symbols, "
                "labels, captions, speech bubbles, logos, or watermark. Keep all "
                "surfaces blank. Treat the following details only as visual concepts; "
                "never copy these words into the image. "
                f"Action: {scene.action}. Object: {scene.object}. "
                f"Setting: {scene.setting}. Participants: {scene.participants} people. "
                "FINAL CHECK: the finished image contains no writing or text-like marks."
            )
            image = generate_cloudflare_flux_image(prompt)
            numbered_images.append((index, render_numbered_step_image(image, index)))
        else:
            numbered_images.append((index, render_step_scene_png(scene, index)))

    return numbered_images


def render_step_plan_png(numbered_images: list[tuple[int, bytes]]) -> bytes:
    if not numbered_images:
        raise ValueError("Er zijn geen scènes om weer te geven.")

    columns = min(3, len(numbered_images))
    tile_size = 560
    gap = 24
    margin = 24
    rows = (len(numbered_images) + columns - 1) // columns
    width = margin * 2 + columns * tile_size + (columns - 1) * gap
    height = margin * 2 + rows * tile_size + (rows - 1) * gap
    sheet = Image.new("RGB", (width, height), "#F3F6FB")

    for index, (_, image_bytes) in enumerate(numbered_images):
        with Image.open(BytesIO(image_bytes)) as tile:
            x = margin + (index % columns) * (tile_size + gap)
            y = margin + (index // columns) * (tile_size + gap)
            sheet.paste(tile.convert("RGB"), (x, y))

    buffer = BytesIO()
    sheet.save(buffer, format="PNG")
    return buffer.getvalue()


def render_step_plan_pdf(numbered_images: list[tuple[int, bytes]]) -> bytes:
    if not numbered_images:
        raise ValueError("Er zijn geen AI-illustraties om weer te geven.")

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    for _, image_bytes in numbered_images:
        pdf.add_page()
        image_size = 190
        x = (pdf.w - image_size) / 2
        y = (pdf.h - image_size) / 2
        pdf.image(BytesIO(image_bytes), x=x, y=y, w=image_size, h=image_size)
    return bytes(pdf.output())

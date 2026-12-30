"""Finds the NVIDIA card in this computer and decides how much of the model it holds."""

import os
import re
import subprocess
from dataclasses import dataclass

HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NO_CARD = (
    "Nenhuma placa NVIDIA encontrada. A transcrição e a ata precisam de uma placa "
    "NVIDIA com o driver instalado."
)
# VRAM in MiB the pinned runtime reserves for each Q4_K_M model with an 8192 context
# (weights + context + compute, from its own log on 2026-12-30). Only these
# measured placements are used, so a layer count is never an extrapolation.
PLACEMENTS = {
    "qwen35-9b": ((None, 5287), (22, 3796), (11, 2307)),
    "qwen35-4b": ((None, 2996),),
}
# Left free for Windows and other programs that grow while the model runs.
MARGIN_MIB = 768
DEVICE_LINE = re.compile(r"^\s*(Vulkan\d+):\s*(.+?)\s*\(\d+ MiB", re.MULTILINE)


@dataclass(frozen=True)
class Card:
    uuid: str
    name: str
    total_mib: int
    free_mib: int


class ResourceError(RuntimeError):
    """This computer cannot run the step now. The text is safe to show the user."""


class NotEnoughMemory(ResourceError):
    pass


def cards():
    """Every NVIDIA card nvidia-smi reports. The driver installs nvidia-smi."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=5,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=HIDDEN,
        )
        found = []
        for line in output.strip().splitlines():
            uuid, name, total, free = (part.strip() for part in line.split(","))
            found.append(Card(uuid, name, int(total), int(free)))
        return found
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def select(preferred=None):
    """The card the runtime was tested on when present, else the largest one."""
    found = cards()
    return next(
        (card for card in found if card.uuid == preferred),
        max(found, key=lambda card: card.total_mib, default=None),
    )


def usable_mib(card):
    """Free memory. MOVER_GPU_FREE_MIB lowers it to rehearse a smaller card."""
    limit = os.environ.get("MOVER_GPU_FREE_MIB", "")
    return min(card.free_mib, int(limit)) if limit.isdigit() else card.free_mib


def placement(profile, card):
    """(layers on the card, MiB needed). Layers None means the whole model."""
    options = PLACEMENTS[profile]
    free = usable_mib(card)
    for layers, needed in options:
        if free >= needed + MARGIN_MIB:
            return layers, needed + MARGIN_MIB
    raise NotEnoughMemory(
        f"A placa {card.name} tem {free} MiB livres e a ata precisa de pelo menos "
        f"{options[-1][1] + MARGIN_MIB} MiB. Feche outros programas que usam a placa "
        "e tente de novo."
    )


def describe(profile, preferred=None):
    """(usable, text) for the interface. Reads the card, never loads a model."""
    card = select(preferred)
    if card is None:
        return False, NO_CARD
    if profile not in PLACEMENTS:
        return True, card.name
    try:
        layers, _ = placement(profile, card)
    except NotEnoughMemory as error:
        return False, str(error)
    mode = (
        "modelo inteiro na placa"
        if layers is None
        else f"modo leve, {layers} camadas na placa e o resto na memória RAM"
    )
    return True, f"{card.name}: {mode}"


def vulkan_device(executable, card):
    """The runtime's name for this card. A laptop may list its Intel or AMD GPU first."""
    try:
        output = subprocess.run(
            [str(executable), "--list-devices"],
            check=False,
            timeout=30,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            creationflags=HIDDEN,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "Vulkan0"
    names = {name: device for device, name in reversed(DEVICE_LINE.findall(output))}
    if names and card.name not in names:
        raise ResourceError(f"O llama.cpp não encontrou a placa {card.name}.")
    return names.get(card.name, "Vulkan0")

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, r"C:\Users\undeu\Desktop\GIthub\image-generation")
sys.path.insert(0, r"C:\Users\undeu\Desktop\GIthub\Jeux roblox\scratch_addict\tools")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from birefnet_superposition import extract_by_background_diff, extract_prop_birefnet_superposition, extract_tier_scene_4props, load_birefnet_session, unload_birefnet
from local_image_client import LocalComfyImageClient
from process_2d_assets import alpha_bleed_pixelfix

CANVAS_W, CANVAS_H = 1280, 720
OUT_ROOT = Path(r"C:\Users\undeu\.gemini\antigravity\brain\b5d686bb-f658-4583-a018-898f073cedd2\spaces_v4")

Z_ORDER = ["slot1", "slot2", "slot3", "slot4"]

# Native-pixel perspective floor sub-windows (multiples of 16 for Flux DiT alignment)
SLOT_WINDOWS = {
    "slot1": (120, 220, 632, 540),   # 512x320 Back-Left Midground Floor Bay
    "slot2": (0, 368, 512, 720),     # 512x352 Front-Left Foreground Floor
    "slot3": (384, 284, 896, 636),   # 512x352 Center Midground Floor
    "slot4": (704, 336, 1216, 688),  # 512x352 Right Foreground/Midground Floor
}

# Exact perspective floor target rectangles on the 1280x720 room canvas
SLOT_TARGETS = {
    "slot1": (215, 315, 475, 515),   # cx=345, bottom_y=515
    "slot2": (100, 486, 310, 696),   # cx=205, bottom_y=696
    "slot3": (495, 366, 785, 606),   # cx=640, bottom_y=606
    "slot4": (825, 426, 1085, 656),  # cx=955, bottom_y=656
}

TIER_SCALES = {
    1: 0.74,
    2: 0.82,
    3: 0.90,
    4: 0.96,
}

# v8: 4 non-overlapping horizontal floor lanes per Space (>= 220px center spacing)
SPACE_LANE_PINS = {
    "Garage": {
        "slot2": (165, 615),
        "slot3": (420, 545),
        "slot1": (735, 540),
        "slot4": (1075, 605),
    },
    "Restaurant": {
        "slot1": (335, 538),
        "slot4": (625, 565),
        "slot2": (915, 535),
        "slot3": (1140, 602),
    },
    "Villa": {
        "slot3": (200, 590),
        "slot2": (475, 515),
        "slot1": (835, 530),
        "slot4": (1095, 610),
    },
    "Factory": {
        "slot2": (185, 605),
        "slot1": (420, 518),
        "slot4": (725, 545),
        "slot3": (1030, 590),
    },
    "Mansion": {
        "slot3": (205, 610),
        "slot1": (555, 500),
        "slot2": (785, 500),
        "slot4": (1090, 615),
    },
    "TechTower": {
        "slot2": (220, 525),
        "slot3": (505, 595),
        "slot1": (855, 520),
        "slot4": (1090, 605),
    },
    "OrbitalVault": {
        "slot3": (195, 610),
        "slot1": (445, 520),
        "slot2": (755, 520),
        "slot4": (1055, 600),
    },
}

PIN_COLORS_RGB = {
    "slot3": ((255, 0, 0), "RED (#FF0000)"),
    "slot1": ((0, 102, 255), "BLUE (#0066FF)"),
    "slot2": ((0, 204, 68), "GREEN (#00CC44)"),
    "slot4": ((255, 0, 255), "MAGENTA (#FF00FF)"),
}

# Per-space floor-calibrated windows (512x320 or 512x352, multiples of 16) and floor-grounded target boxes
SPACE_SLOT_LAYOUTS = {
    "Garage": {
        "targets": {
            "slot1": (540, 365, 930, 585),
            "slot2": (70, 405, 290, 625),
            "slot3": (155, 345, 415, 565),
            "slot4": (955, 365, 1215, 605),
        },
    },
    "Restaurant": {
        "targets": {
            "slot1": (210, 328, 460, 538),
            "slot2": (815, 315, 1025, 535),
            "slot3": (950, 392, 1200, 602),
            "slot4": (485, 340, 765, 565),
        },
    },
    "Villa": {
        "targets": {
            "slot1": (690, 338, 1050, 548),
            "slot2": (470, 322, 680, 532),
            "slot3": (140, 355, 450, 565),
            "slot4": (965, 400, 1225, 618),
        },
    },
    "Factory": {
        "targets": {
            "slot1": (275, 330, 515, 518),
            "slot2": (150, 395, 410, 605),
            "slot3": (880, 376, 1140, 576),
            "slot4": (550, 325, 830, 540),
        },
    },
    "Mansion": {
        "targets": {
            "slot1": (300, 310, 515, 520),
            "slot2": (830, 305, 1040, 530),
            "slot3": (95, 395, 365, 615),
            "slot4": (880, 395, 1160, 615),
        },
        "pins": {
            "slot1": (425, 512),
            "slot2": (860, 512),
            "slot3": (215, 625),
            "slot4": (1060, 625),
        },
    },
    "TechTower": {
        "targets": {
            "slot1": (855, 305, 1065, 525),
            "slot2": (215, 315, 425, 518),
            "slot3": (395, 372, 705, 582),
            "slot4": (915, 385, 1175, 605),
        },
    },
    "OrbitalVault": {
        "targets": {
            "slot1": (335, 320, 525, 525),
            "slot2": (570, 315, 800, 522),
            "slot3": (105, 405, 360, 618),
            "slot4": (880, 360, 1130, 595),
        },
    },
}


def get_slot_window(space_id: str, slot: str) -> tuple[int, int, int, int]:
    return get_zero_clip_window(space_id, slot)


def get_slot_target(space_id: str, slot: str) -> tuple[int, int, int, int]:
    tx0, ty0, tx1, ty1 = SPACE_SLOT_LAYOUTS.get(space_id, {}).get("targets", {}).get(slot, SLOT_TARGETS[slot])
    # Guarantee >= 36px bottom margin on 720p canvas so paws/wheels/legs never clip at y=720
    if ty1 > 684:
        shift = ty1 - 684
        ty0 = max(0, ty0 - shift)
        ty1 = 684
    return tx0, ty0, tx1, ty1


def get_zero_clip_window(space_id: str, slot: str) -> tuple[int, int, int, int]:
    """Return a 640x480 sub-window (multiples of 16) centered on the slot target, clamped to 1280x720."""
    tx0, ty0, tx1, ty1 = get_slot_target(space_id, slot)
    cx = (tx0 + tx1) // 2
    cy = (ty0 + ty1) // 2
    ww, wh = 640, 480
    wx0 = max(0, min(CANVAS_W - ww, cx - ww // 2))
    wy0 = max(0, min(CANVAS_H - wh, cy - wh // 2))
    wx0 = (wx0 // 16) * 16
    wy0 = (wy0 // 16) * 16
    return wx0, wy0, wx0 + ww, wy0 + wh


def compute_border_touch(s1_rgb: np.ndarray, after_rgb: np.ndarray, window: tuple[int, int, int, int]) -> int:
    wx0, wy0, wx1, wy1 = window
    sub_diff = np.linalg.norm(
        after_rgb[wy0:wy1, wx0:wx1].astype(np.float32) - s1_rgb[wy0:wy1, wx0:wx1].astype(np.float32),
        axis=2,
    ) > 42.0
    top = int(sub_diff[2:7, :].sum())
    bot = int(sub_diff[-7:-2, :].sum())
    lft = int(sub_diff[:, 2:7].sum())
    rgt = int(sub_diff[:, -7:-2].sum())
    return max(top, bot, lft, rgt)


FORCE_REGEN_PROPS = {
    ("Villa", "slot2_t2"),
    ("OrbitalVault", "slot3_t1"),
}

BG_BASE_STYLE = (
    "2D hand-drawn graphic novel comic book illustration, bold crisp black ink outlines on every architectural edge, "
    "flat cel-shaded colors with crisp inked shadows, matching UnderBridge classic 2D comic game art style, "
    "bright even neutral daylight interior illumination with uniform floor luminosity and NO harsh spotlights or moody color casts, "
    "one-point perspective interior view, completely vacant unfurnished bare room before move-in, "
    "wide flat completely clear matte mid-tone floor stretching edge-to-edge from left wall to right wall, "
    "architectural trim strictly flush along the far back wall and outer upper walls."
)

EDIT_COMIC_LOCK = (
    "flat-colored 2D hand-drawn comic book cel-shaded illustration with thick crisp black ink outlines on every detail "
    "and 2-tone cel shading (no 3D rendering, no photorealistic metallic/wood textures, no soft painterly gradients), "
    "matching the room's comic ink art style, uniform daylight luminosity, and 1-point perspective"
)

SPACE_SPECS = {
    "Garage": {
        "zone": "City",
        "prefix": "garage",
        "s1": (
            f"{BG_BASE_STYLE} Interior of a dusty starter brick automotive garage. Bare cracked matte mid-grey concrete floor, raw red brick left and right walls, "
            "a wide open roll-up garage bay door centered in the back wall showing a sunny street outside, steel ceiling trusses overhead."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book garage, brick walls, ceiling trusses, camera angle, and open back street view. "
            "Coat the concrete floor with clean medium-grey epoxy and subtle yellow bay lines, and mount empty steel tire racks high along the upper side brick walls. "
            "Keep the entire floor completely empty. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book garage, epoxy floor, wall racks, and camera angle. "
            "Hang warm glowing industrial dome shop lamps from the ceiling trusses and add a wooden storage loft railing high across the upper back wall above the garage door. "
            "Keep the floor completely empty. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book garage, loft, lamps, and camera angle. "
            "Upgrade into a polished vintage custom speed shop with warm golden light pouring through the back bay, clean checkerboard border trim along the lower walls, and vintage automotive signs & pegboards mounted on the brick walls. "
            "Keep the entire floor completely empty. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "props": {
            "slot1": [
                "a faded teal rusty vintage cruiser bicycle standing on its kickstand",
                "a beat-up primer-grey 1990s compact hatchback car",
                "a glossy sapphire-blue street-tuned sport coupe car with alloy wheels and lip spoiler",
                "a classic cherry-red V8 muscle car with dual white stripes and chrome hood blower",
            ],
            "slot2": [
                "an oil drum holding a dented metal coffee thermos and wrench",
                "a glossy red mini-fridge stocked with colorful soda cans",
                "a compact wooden and steel shop espresso cart with mugs and donuts",
                "a vintage retro red-and-chrome diner drink cooler with a chrome bar stool beside it",
            ],
            "slot3": [
                "an upturned rusty metal barrel with a clipboard, calculator, and pencil",
                "a rolling red mechanic cart with an open shop laptop on top",
                "a sturdy steel mechanic workbench with dual diagnostic monitors and keyboard",
                "a sleek custom speed-shop command desk with triple glowing dyno telemetry screens",
            ],
            "slot4": [
                "a rusty red hydraulic floor jack beside a battered metal toolbox",
                "a tall rolling glossy red multi-drawer mechanic tool chest",
                "a heavy yellow hydraulic engine hoist holding a gleaming V8 engine block",
                "an articulated orange-and-yellow robotic workshop laser welder arm on a heavy base",
            ],
        },
    },
    "Restaurant": {
        "zone": "City",
        "prefix": "restaurant",
        "s1": (
            f"{BG_BASE_STYLE} Bare vacant sunlit corner cafe storefront hall for lease. Wide continuous open warm terracotta tiled mid-tone floor from left wall to right wall, "
            "plain empty sage-and-cream plastered left and right walls with tall street windows above empty lower wall panels, clean pass-through window high on the far back wall, exposed wooden ceiling rafters."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book vacant cafe room, open terracotta floor, ceiling rafters, and camera angle. "
            "Add checkered ceramic tile wainscoting flat against the lower walls, mount striped cafe awnings visible outside the street windows, "
            "and build a neat wooden kitchen order pass window trim flush inside the far back wall only. "
            "Keep the entire floor from left wall to right wall completely bare and open. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book restaurant room, bare terracotta floor, back pass trim, tile wainscoting, and camera angle. "
            "Add warm oak timber trim along the upper walls, hang glowing vintage brass pendant lamps from the rafters, and mount a framed chalkboard menu high on the center back wall. "
            "Keep the entire floor completely bare and open. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book bistro interior, bare walls, menu board, and camera angle. "
            "Upgrade into a warm Michelin gold comic bistro with medium honey-oak hardwood and dark-slate checkerboard border flooring, warm golden chandeliers overhead, "
            "gold-framed culinary plaques high on the walls, and small herb pots resting on the upper window sills, leaving the entire main floor completely open and bare. "
            "Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "props": {
            "slot1": [
                "a compact stainless flat-top griddle grill on a small steel stand",
                "a twin stainless steel restaurant deep-fryer and burger prep station",
                "a domed red-brick wood-fired pizza oven with warm glowing embers inside",
                "a cel-shaded yellow-brass and steel Michelin master chef range with copper pans and bold black ink outlines",
            ],
            "slot2": [
                "a wooden crate holding a glass lemonade dispenser jug and paper cups",
                "a classic chrome 4-nozzle retro diner soda fountain machine on a compact stand",
                "a colorful boba and milkshake mixer counter stand with stacked cups",
                "a marble-and-brass artisanal espresso cart with a small glass pastry display case",
            ],
            "slot3": [
                "a simple wooden host podium stand with a paper ticket spike and order pad",
                "a wooden diner service desk counter with an antique brass cash register",
                "a modern walnut restaurant POS podium desk with dual sleek touchscreen registers",
                "a walnut-and-gold luxury Maitre D' command podium desk with a golden ledger",
            ],
            "slot4": [
                "a small simple folding bistro table and single wooden chair",
                "a cozy square dining table with a red-and-white checkered tablecloth and two chairs",
                "an upscale round bistro table with burgundy chairs and a glowing candle centerpiece",
                "a gilded VIP chef tasting table with silver cloche platter and crystal glasses",
            ],
        },
    },
    "Villa": {
        "zone": "City",
        "prefix": "villa",
        "s1": (
            f"{BG_BASE_STYLE} 2D comic book illustration of a bare empty hillside Mediterranean villa hall for sale. Warm matte terracotta stone and honey-teak mid-tone floor stretching wall-to-wall, "
            "clean bare warm cream plaster walls, heavy dark timber ceiling beams overhead, wide black-framed glass folding doors centered in the far back wall showing stylized comic-ink turquoise pool terrace and sunset palms outside."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book bare villa hall, back glass doors, sunset palm view, ceiling beams, and camera angle. "
            "Upgrade the floor to warm medium caramel oak hardwood planks with inked woodgrain seams and install built-in oak wall bookshelves recessed flush inside the upper left and right walls. "
            "Keep the entire floor completely clear and empty. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book villa, oak shelves, caramel wood floor, and camera angle. "
            "Hang a stylized 5-arm brass chandelier with warm cream shades from the center ceiling beam and mount sleek gold sconces along the upper plaster walls. "
            "Keep the entire floor bare and open. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book villa, chandelier, ceiling beams, and camera angle. "
            "Transform the outdoor terrace visible through the back glass doors into a vibrant comic-book sunset infinity pool deck with glowing outdoor lanterns, and add rich architectural trim high along the back wall. "
            "Keep the entire interior floor flat, bare, and open. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "props": {
            "slot1": [
                "a minimalist cream linen designer sofa with a small round oak coffee table",
                "a plush tan Italian leather L-shaped lounge sofa with a low marble coffee table",
                "a sunken emerald-velvet designer lounge sofa with a brass-trimmed cocktail table",
                "a cel-shaded white-and-gold baby grand piano with a tufted velvet bench and bold black ink outlines",
            ],
            "slot2": [
                "a compact wooden side stand holding a glass iced matcha pitcher and cups",
                "a sleek matte-black home espresso coffee cart",
                "a crystal fruit-infuser decanter bar stand",
                "a gold-filigree porcelain royal tea service on a rolling marble-top side cart",
            ],
            "slot3": [
                "a clean open-leg modern desk with an ultrawide monitor and keyboard",
                "a modern walnut desk with dual glowing studio monitors and desk mic",
                "a quad-screen day-trader workstation desk with glowing green/cyan charts",
                "a luxury walnut-and-brass executive desk with holographic glass displays",
            ],
            "slot4": [
                "a happy golden retriever puppy sitting alertly",
                "a stylish French bulldog wearing a small gold chain collar",
                "a full-body cute orange-and-white Shiba Inu dog wearing cool dark sunglasses sitting on the floor",
                "an elegant spotted Savannah cat resting on a plush burgundy velvet cushion",
            ],
        },
    },
    "Factory": {
        "zone": "Business",
        "prefix": "factory",
        "s1": (
            f"{BG_BASE_STYLE} Interior of an industrial comic-book warehouse hall. Flat matte medium-grey concrete slab floor (no bright spotlight), steel I-beam columns on left and right, "
            "corrugated teal-grey walls, paned industrial windows high in the back wall."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book factory warehouse, steel columns, back windows, and camera angle. "
            "Paint yellow-and-black hazard stripes along the side floor borders and add a yellow overhead gantry crane beam high near the ceiling. "
            "Keep the main floor mid-grey and completely empty. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book factory, gantry crane, safety lines, and camera angle. "
            "Add clean light-steel wall panels on the upper walls, industrial bay lights overhead, and an upper steel catwalk across the back wall. "
            "Keep the concrete floor medium grey and completely empty. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book factory, clean panels, catwalk, and camera angle. "
            "Upgrade with brass-gold industrial piping accents along the upper walls and illuminated output gauges high on the back wall, keeping the matte slate-grey floor mid-tone and clear. "
            "Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "props": {
            "slot1": [
                "a manual steel roller conveyor belt section carrying cardboard boxes",
                "a heavy yellow and grey industrial hydraulic stamping press machine",
                "twin articulated yellow industrial robotic assembly arms on a steel pedestal",
                "a sleek enclosed gold-and-glass laser nano-fabricator machine",
            ],
            "slot2": [
                "a compact green and yellow portable diesel power generator",
                "a neat stack of stenciled wooden industrial shipping crates on a pallet",
                "a heavy wooden pallet stacked with cel-shaded blue-steel ingots with bold ink outlines bound by yellow straps",
                "a reinforced pallet holding a pyramid of cel-shaded yellow-gold bullion bars with bold ink outlines",
            ],
            "slot3": [
                "a rugged grey metal control desk with analog dials, gauges, and levers",
                "a heavy steel industrial PLC terminal desk with a green monochrome monitor",
                "a curved 4-screen SCADA engineering control console desk",
                "a high-tech black-and-gold quantum AI factory command desk with glowing 3D display",
            ],
            "slot4": [
                "a manual yellow hydraulic hand pallet jack with a small steel cart",
                "a classic yellow industrial warehouse forklift",
                "a sleek white-and-navy armored cargo logistics van",
                "a heavy chrome-grilled dark freight semi-truck cab",
            ],
        },
    },
    "Mansion": {
        "zone": "Business",
        "prefix": "mansion",
        "s1": (
            f"{BG_BASE_STYLE} 2D graphic novel comic illustration of a bare empty billionaire palace ballroom foyer. Rich medium-dark warm walnut parquet floor with a flat deep royal burgundy central runner rug stretching wall-to-wall, "
            "grand ink-outlined classical dark-amber stone columns flush along the far left and right walls, a grand twin staircase centered far at the back wall, high coffered ceiling."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book palace foyer, burgundy carpet runner, columns, far rear twin staircase, camera angle, "
            "and the EXACT same bright even daylight brightness, luminosity, and color temperature (do NOT darken walls or floor). "
            "Add ornate gold-trimmed dark-walnut wall paneling and tall arched wall alcoves recessed flush along the left and right walls. "
            "Keep the mid-tone wood and burgundy floor completely bare. Bold black ink outlines, flat cel-shaded 2D comic art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book palace foyer, walnut alcoves, crimson carpet, camera angle, "
            "and the EXACT same bright even daylight brightness, luminosity, and color temperature (do NOT darken the room or cast moody amber shadows). "
            "Hang a flat-inked crystal-and-gold chandelier high from the center ceiling and mount ornate gilded wall sconces on the columns. "
            "Keep the foreground and midground floor completely bare. Bold black ink outlines, flat cel-shaded 2D comic art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book palace, chandelier, sconces, camera angle, "
            "and the EXACT same bright even daylight brightness, luminosity, and color temperature as the reference image (do NOT darken, brighten, or tint the walls or floor yellow/orange). "
            "Add subtle gilded crown molding along the upper walls and classic framed oil portraits high between the side columns, keeping the rich walnut & burgundy floor completely flat and bare. "
            "Bold black ink outlines, flat cel-shaded 2D comic art."
        ),
        "props": {
            "slot1": [
                "a sculpted white marble classical bust on a burgundy velvet-roped display pedestal",
                "a flat cel-shaded warm-wood and yellow-gold comic grandfather clock beside a velvet settee with thick black ink outlines",
                "a museum glass display pedestal holding a sparkling diamond royal crown",
                "a grand cel-shaded yellow-gold lion-head tiered indoor fountain monument with bold black comic ink outlines",
            ],
            "slot2": [
                "a sterling silver teapot and goblets on a compact dark marble stand",
                "a crystal boba chalice filled with gold pearls on a crimson velvet pedestal",
                "a faceted crystal diamond decanter set on a gilded side stand",
                "a multi-tiered cel-shaded yellow-gold champagne fountain on a burgundy base with crisp black ink outlines",
            ],
            "slot3": [
                "a flat cel-shaded dark-wood executive desk with leather trim and bold black comic ink outlines",
                "a cel-shaded wood-and-gold executive CEO desk with dual inked monitors",
                "a curved obsidian-and-gold global satellite command desk with dual screens",
                "a single compact cel-shaded yellow-gold and crimson sovereign executive desk with thick black comic ink outlines (desk only, no separate chair or throne)",
            ],
            "slot4": [
                "a fluffy spotted snow leopard sitting regally",
                "a majestic white Bengal tiger sitting calmly",
                "a golden-maned royal lion wearing a miniature gold crown",
                "a small compact sleek black panther sitting neatly on the far right wooden parquet floor (strictly to the right of the red carpet, knee-high realistic panther scale, smaller than a desk, wearing a glowing diamond collar)",
            ],
        },
    },
    "TechTower": {
        "zone": "Orbital",
        "prefix": "techtower",
        "s1": (
            f"{BG_BASE_STYLE} 2D comic book graphic novel illustration of a bare unfurnished futuristic skyscraper atrium floor above the clouds. Matte dark slate-blue metallic grid floor stretching cleanly edge-to-edge, "
            "angular gunmetal titanium structural columns strictly along the far outer left and right walls, wide panoramic glass window centered in the back wall looking out to stylized comic clouds and deep blue sky."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book skyscraper lab, dark slate grid floor, panoramic sky window, and camera angle. "
            "Recess sleek illuminated cyan server-rack wall panels flush inside the far left and right wall bays. "
            "Keep the entire dark slate-blue floor flat and bare. Bold black ink outlines, cel-shaded 2D comic game art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book tech tower, server bays, dark slate floor, and camera angle. "
            "Add crisp inked cyan LED ceiling arches high overhead and shift the sky outside the panoramic window to high-altitude twilight revealing Earth's curved blue horizon. "
            "Keep the floor completely bare. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book tech tower, ceiling arches, and stratosphere horizon. "
            "Upgrade the upper wall frames with sleek brushed-gold and titanium trim, crisp holographic HUD ring decals high near the ceiling, and stars above Earth's horizon outside the back window. "
            "Keep the matte dark-slate floor flat and bare. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "props": {
            "slot1": [
                "a compact white-and-cyan wheeled AI delivery robot standing on a charging pad",
                "a sleek bipedal white-and-cyan humanoid assistant robot standing inside an open titanium frame",
                "a vertical glowing cyan quantum fusion core chamber on a heavy dark-titanium base",
                "a tall brushed-gold and onyx AGI monolith pedestal with a glowing cyan holographic Earth globe",
            ],
            "slot2": [
                "a frosted dark-steel industrial cryo-chiller cube unit",
                "a pressurized liquid-nitrogen cryo tank with subtle cold vapor",
                "a glowing cyan quantum cooling manifold column on a dark pad",
                "a golden zero-point energy cryo reactor ring on a dark-titanium pedestal",
            ],
            "slot3": [
                "a solid dark-titanium server workstation desk with dual glowing cyan monitors and keyboard",
                "a solid matte-black and cyan RGB liquid-cooled supercomputer desk with glowing side panels",
                "a curved solid titanium panoramic holographic engineering desk with glowing blue screens",
                "a cel-shaded yellow-gold and onyx executive AI command desk with bold ink outlines with a bright cyan crystalline core",
            ],
            "slot4": [
                "a compact white-and-cyan quadcopter scout drone hovering over a dark landing pad",
                "a sleek hovering spherical titanium-and-cyan security patrol bot",
                "a solid sleek cyan-and-titanium robotic cyber-hound dog with glowing cyan armor plates and visor",
                "a standing bipedal white-and-gold winged sentinel mech robot with glowing cyan visor",
            ],
        },
    },
    "OrbitalVault": {
        "zone": "Orbital",
        "prefix": "orbitalvault",
        "s1": (
            f"{BG_BASE_STYLE} 2D comic book graphic novel illustration of a bare empty rectangular orbital station cargo hangar bay. Wide flat horizontal dark-titanium and gunmetal trapezoidal floor deck stretching cleanly edge-to-edge across the entire lower half, "
            "straight vertical angular armored steel walls strictly along the far left and right edges, large circular reinforced viewport centered high in the back wall looking out to starry space and planet Earth."
        ),
        "s2": (
            "Keep this exact 2D hand-drawn comic book orbital hangar bay, flat trapezoidal gunmetal floor deck, vertical side walls, space viewport, and camera angle. "
            "Add gleaming 24K gold structural ribs flat against the upper side bulkheads and subtle inked gold seam lines inlaid flush into the dark titanium floor deck. "
            "Keep the floor completely flat and bare. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s3": (
            "Keep this exact 2D hand-drawn comic book orbital vault bay, gold bulkhead ribs, flat dark deck, and space view. "
            "Recess glowing amber-gold energy conduit pylons flush inside the upper side wall bays and add glowing orbital ring lights overhead on the ceiling. "
            "Keep the entire dark deck floor completely flat and bare. Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "s4": (
            "Keep this exact 2D hand-drawn comic book orbital vault, flat dark titanium deck, gold ribs, and ceiling rings. "
            "Upgrade into a Celestial Command Vault with gleaming 24K gold architectural wall framing, ornate dark-purple celestial banners high on the walls, and a vibrant purple-and-gold nebula outside the massive rear viewport, while keeping the floor deck medium-dark slate and gold. "
            "Bold black ink outlines, cel-shaded 2D comic art."
        ),
        "props": {
            "slot1": [
                "a sealed white-and-gold orbital titanium bullion vault crate on a heavy base",
                "a rotating cel-shaded yellow-gold zero-G gyroscope vault safe on a dark-titanium pedestal",
                "a tall ornate gold-and-violet crystal star-core containment pedestal",
                "a grand cel-shaded yellow-gold celestial astrolabe with bold ink outlines and sovereign crown monument",
            ],
            "slot2": [
                "a titanium stasis crate holding lunar-stamped 24K gold ingots",
                "a rough gold-veined asteroid meteorite on a glowing display pedestal",
                "a levitating miniature solid-gold planet with orbital rings on a titanium stand",
                "a compact zero-G antimatter containment obelisk with golden holographic gyroscopic rings on a dark-titanium base",
            ],
            "slot3": [
                "a solid white-and-gold orbital bridge navigation desk with glowing amber monitors",
                "a solid gold-trimmed deep-space comms ledger desk with illuminated displays",
                "a glowing gold-and-violet Dyson-relay quantum trading desk",
                "a single compact radiant golden cosmic ledger command desk (desk only, no separate chair)",
            ],
            "slot4": [
                "a compact white-and-gold automated laser defense turret bot",
                "a hovering hexagonal golden energy-shield guardian pylon",
                "a sleek white-and-gold bipedal guardian mech",
                "a towering winged celestial titanium-and-gold sentinel mech",
            ],
        },
    },
}


def check_comic_style_and_floor(rgb: np.ndarray) -> tuple[bool, dict[str, float]]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink_ratio = float(np.mean(gray < 55))
    canny_ratio = float(np.mean(cv2.Canny(gray, 60, 150) > 0))
    floor = gray[420:700, 80:1200]
    floor_med = float(np.median(floor))
    white_ratio = float(np.mean(floor > 235))
    ok = (
        (ink_ratio >= 0.08)
        and (canny_ratio >= 0.075)
        and (40.0 <= floor_med <= 212.0)
        and (white_ratio < 0.08)
    )
    return ok, {
        "ink_ratio": round(ink_ratio, 4),
        "canny_ratio": round(canny_ratio, 4),
        "floor_med": round(floor_med, 1),
        "white_ratio": round(white_ratio, 4),
    }


def check_lighting_luminosity_match(
    ref_rgb: np.ndarray,
    test_rgb: np.ndarray,
    max_dl: float = 14.0,
    max_floor_dl: float = 12.0,
    max_da: float = 7.0,
    max_db: float = 9.0,
) -> tuple[bool, dict[str, float]]:
    """Verify global luminosity, floor luminosity, and Lab color temperature stay locked to reference s1."""
    lab_ref = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_tst = cv2.cvtColor(test_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    dl = abs(float(np.mean(lab_tst[:, :, 0]) - np.mean(lab_ref[:, :, 0])))
    da = abs(float(np.mean(lab_tst[:, :, 1]) - np.mean(lab_ref[:, :, 1])))
    db = abs(float(np.mean(lab_tst[:, :, 2]) - np.mean(lab_ref[:, :, 2])))
    floor_dl = abs(float(np.median(lab_tst[420:700, 80:1200, 0]) - np.median(lab_ref[420:700, 80:1200, 0])))
    ok = (dl <= max_dl) and (floor_dl <= max_floor_dl) and (da <= max_da) and (db <= max_db)
    return ok, {
        "dL": round(dl, 2),
        "fl_dL": round(floor_dl, 2),
        "da": round(da, 2),
        "db": round(db, 2),
    }


def measure_prop_comic_ink_ratio(rgb: np.ndarray, prop_mask: np.ndarray) -> float:
    """Fraction of Canny edges on the generated prop backed by dark comic ink outlines."""
    if not np.any(prop_mask):
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = (cv2.Canny(gray, 60, 150) > 0) & prop_mask
    n_edges = int(np.sum(edges))
    if n_edges < 20:
        return 0.0
    ink_3x3 = cv2.erode(gray, np.ones((3, 3), np.uint8)) < 88
    return float(np.sum(edges & ink_3x3)) / n_edges


def measure_edge_alignment(ref_rgb: np.ndarray, test_rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    """Return (edge_recall, edge_precision) allowing up to 4px VAE/Kontext line tolerance."""
    g_ref = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    g_tst = cv2.cvtColor(test_rgb, cv2.COLOR_RGB2GRAY)
    e_ref = cv2.Canny(g_ref, 60, 150) > 0
    e_tst = cv2.Canny(g_tst, 60, 150) > 0
    if mask is not None:
        e_ref = e_ref & mask
        e_tst = e_tst & mask
    k = np.ones((9, 9), np.uint8)
    e_ref_d = cv2.dilate(e_ref.astype(np.uint8), k) > 0
    e_tst_d = cv2.dilate(e_tst.astype(np.uint8), k) > 0
    rec = float(np.sum(e_ref & e_tst_d)) / max(1, int(np.sum(e_ref)))
    prec = float(np.sum(e_tst & e_ref_d)) / max(1, int(np.sum(e_tst)))
    return rec, prec


def check_camera_lock(before_rgb: np.ndarray, after_rgb: np.ndarray, zone: tuple[int, int, int, int] | None = None, min_resp: float = 0.65) -> tuple[bool, float, float, float]:
    """Check shift on exterior region (outside prop zone) using both Hann-windowed phaseCorrelate and edge recall."""
    g_ref = cv2.cvtColor(before_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_aft = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((CANVAS_W, 180), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g_ref[:180, :], g_aft[:180, :], win)

    ext_mask = np.ones((CANVAS_H, CANVAS_W), dtype=bool)
    if zone is not None:
        zx0, zy0, zx1, zy1 = zone
        ext_mask[zy0:zy1, zx0:zx1] = False
    rec, _ = measure_edge_alignment(before_rgb, after_rgb, mask=ext_mask)
    ext_mad = float(np.mean(np.abs(after_rgb[ext_mask].astype(np.float32) - before_rgb[ext_mask].astype(np.float32))))
    # Pass if phaseCorrelate is strong OR exterior background edges + MAD clearly prove no camera movement
    ok = ((abs(dx) <= 1.5) and (abs(dy) <= 1.5) and (resp >= min_resp)) or ((rec >= 0.80) and (ext_mad <= 18.0))
    return ok, float(dx), float(dy), float(max(resp, rec if ext_mad <= 18.0 else 0.0))


def check_magenta_ratio(rgb: np.ndarray, zone: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = zone
    patch = rgb[y0:y1, x0:x1]
    mag = (patch[:, :, 0] > 200) & (patch[:, :, 1] < 75) & (patch[:, :, 2] > 200)
    return float(np.mean(mag))


def compute_tier_box(space_id: str, slot: str, tier_idx: int, shrink_factor: float = 1.0) -> tuple[int, int, int, int]:
    tx0, ty0, tx1, ty1 = get_slot_target(space_id, slot)
    tw, th = tx1 - tx0, ty1 - ty0
    scale = TIER_SCALES[tier_idx] * shrink_factor
    gw = int(round(tw * scale))
    gh = int(round(th * scale))
    gx0 = tx0 + (tw - gw) // 2
    gy1 = ty1
    gy0 = gy1 - gh
    return gx0, gy0, gx0 + gw, gy1


def paint_subwindow_guide(
    s1_rgb: np.ndarray,
    space_id: str,
    slot: str,
    tier_idx: int,
    out_path: Path,
    shrink_factor: float = 1.0,
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    wx0, wy0, wx1, wy1 = get_zero_clip_window(space_id, slot)
    sub_s1 = s1_rgb[wy0:wy1, wx0:wx1].copy()
    gx0, gy0, gx1, gy1 = compute_tier_box(space_id, slot, tier_idx, shrink_factor=shrink_factor)
    lx0, ly0, lx1, ly1 = gx0 - wx0, gy0 - wy0, gx1 - wx0, gy1 - wy0

    guided = sub_s1.copy()
    # 4px hollow #FF00FF rectangle outline preserves 98% of interior floor texture/lighting
    cv2.rectangle(guided, (lx0, ly0), (lx1 - 1, ly1 - 1), (255, 0, 255), thickness=4)
    # 2px bottom-center floor tick mark
    lx_mid = (lx0 + lx1) // 2
    cv2.line(guided, (lx_mid, max(ly0, ly1 - 10)), (lx_mid, ly1 - 1), (255, 0, 255), thickness=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(guided, mode="RGB").save(out_path, format="PNG")
    return sub_s1, (wx0, wy0, wx1, wy1), (lx0, ly0, lx1, ly1)


def generate_s1_style_gated(
    client: LocalComfyImageClient,
    prompt: str,
    out_path: Path,
    max_attempts: int = 2,
) -> None:
    best_score = -1e9
    best_tmp: Path | None = None
    tmp_path = out_path.with_suffix(".tmp.png")

    for attempt in range(1, max_attempts + 1):
        seed = random.randint(1, 2**31 - 1)
        print(f"   [BG s1] Generating {out_path.name} (attempt {attempt}/{max_attempts}, seed={seed})...")
        client.generate_flux1_dev(
            prompt=prompt,
            output_path=tmp_path,
            width=CANVAS_W,
            height=CANVAS_H,
            steps=22,
            guidance=3.5,
            seed=seed,
            lora_name=None,
            timeout_s=600,
        )
        rgb = np.array(Image.open(tmp_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        ok, m = check_comic_style_and_floor(rgb)
        score = m["ink_ratio"] * 1.4 + m["canny_ratio"] * 2.0 - abs(m["floor_med"] - 115.0) / 300.0 - m["white_ratio"] * 3.0
        print(
            f"   [STYLE GATE] ink={m['ink_ratio']:.3f}, canny={m['canny_ratio']:.3f}, "
            f"fl_med={m['floor_med']:.1f}, white={m['white_ratio']:.3f} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            shutil.move(str(tmp_path), str(out_path))
            if best_tmp and best_tmp.exists():
                best_tmp.unlink()
            return

        if score > best_score:
            best_score = score
            if best_tmp and best_tmp.exists():
                best_tmp.unlink()
            best_tmp = out_path.with_suffix(".best.png")
            shutil.move(str(tmp_path), str(best_tmp))
        else:
            tmp_path.unlink(missing_ok=True)

    if best_tmp and best_tmp.exists():
        print(f"   [WARN] Using best s1 candidate for {out_path.name} (score={best_score:.3f})")
        shutil.move(str(best_tmp), str(out_path))


def run_kontext_edit(
    client: LocalComfyImageClient,
    prompt: str,
    reference_image: Path,
    output_path: Path,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    steps: int = 20,
    guidance: float = 2.5,
    seed: int | None = None,
    lora_name: str | None = None,
    lora_strength: float = 0.85,
    timeout_s: int = 600,
) -> Path:
    """Self-contained FLUX.1-Kontext-dev ComfyUI submission using LocalComfyImageClient transport."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if seed is None:
        seed = random.randint(1, 2**31 - 1)
    ref_filename = client._upload_image(Path(reference_image))

    workflow = {
        "1": {
            "class_type": "NunchakuFluxDiTLoader",
            "inputs": {
                "model_path": "svdq-int4_r32-flux.1-kontext-dev.safetensors",
                "cache_threshold": 0.0,
                "attention": "nunchaku-fp16",
                "cpu_offload": "auto",
                "device_id": 0,
                "data_type": "bfloat16",
            },
        },
        "2": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": "clip_l.safetensors",
                "clip_name2": "t5xxl_fp8_e4m3fn.safetensors",
                "type": "flux",
            },
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "ae.safetensors"},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["2", 0]},
        },
        "5": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["4", 0]},
        },
        "6": {
            "class_type": "LoadImage",
            "inputs": {"image": ref_filename},
        },
        "7": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["6", 0], "vae": ["3", 0]},
        },
        "8": {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["4", 0], "latent": ["7", 0]},
        },
        "9": {
            "class_type": "FluxGuidance",
            "inputs": {"conditioning": ["8", 0], "guidance": guidance},
        },
        "10": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["9", 0],
                "negative": ["5", 0],
                "latent_image": ["10", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "12": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["11", 0], "vae": ["3", 0]},
        },
        "13": {
            "class_type": "SaveImage",
            "inputs": {"images": ["12", 0], "filename_prefix": "local_kontext_int4"},
        },
    }
    if lora_name is not None:
        workflow["14"] = {
            "class_type": "NunchakuFluxLoraLoader",
            "inputs": {
                "model": ["1", 0],
                "lora_name": lora_name,
                "lora_strength": lora_strength,
            },
        }
        workflow["11"]["inputs"]["model"] = ["14", 0]
    return client._submit_and_wait(workflow, output_path, timeout_s)


def generate_bg_stage_locked(
    client: LocalComfyImageClient,
    prompt: str,
    prev_path: Path,
    s1_path: Path,
    out_path: Path,
    guidance: float = 2.5,
    min_resp: float = 0.65,
    max_attempts: int = 3,
) -> None:
    prev_rgb = np.array(Image.open(prev_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    best_score = -1e9
    best_tmp: Path | None = None
    tmp_path = out_path.with_suffix(".tmp.png")

    for attempt in range(1, max_attempts + 1):
        seed = random.randint(1, 2**31 - 1)
        print(f"   [BG KONTEXT] {out_path.name} from {prev_path.name} (attempt {attempt}/{max_attempts}, seed={seed})...")
        run_kontext_edit(
            client,
            prompt=prompt,
            reference_image=prev_path,
            output_path=tmp_path,
            width=CANVAS_W,
            height=CANVAS_H,
            steps=20,
            guidance=guidance,
            seed=seed,
            lora_name=None,
        )
        aft_rgb = np.array(Image.open(tmp_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        rec_prev, prec_prev = measure_edge_alignment(prev_rgb, aft_rgb)
        rec_s1, _ = measure_edge_alignment(s1_rgb, aft_rgb)
        # Also verify side floor areas remain open (rejects heavy furniture/booths spawned on lower side floor)
        fl_zone = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)
        fl_zone[390:670, 50:380] = True
        fl_zone[390:670, 900:1230] = True
        _, fl_prec = measure_edge_alignment(s1_rgb, aft_rgb, mask=fl_zone)
        style_ok, m = check_comic_style_and_floor(aft_rgb)
        light_ok, lm = check_lighting_luminosity_match(s1_rgb, aft_rgb)
        ok = (rec_prev >= 0.58) and (rec_s1 >= 0.55) and (fl_prec >= 0.45) and style_ok and light_ok
        score = (
            rec_prev * 0.8
            + rec_s1 * 0.6
            + fl_prec * 0.6
            + (0.4 if style_ok else -m["white_ratio"] * 3.0)
            + (0.6 if light_ok else -(lm["dL"] + lm["fl_dL"]) * 0.04 - (lm["da"] + lm["db"]) * 0.03)
        )
        print(
            f"   [BG GATE] rec_prev={rec_prev:.3f}, rec_s1={rec_s1:.3f}, fl_prec={fl_prec:.3f}, "
            f"ink={m['ink_ratio']:.3f}, fl_med={m['floor_med']:.1f}, "
            f"dL={lm['dL']:.1f}, fl_dL={lm['fl_dL']:.1f}, da={lm['da']:.1f}, db={lm['db']:.1f} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            shutil.move(str(tmp_path), str(out_path))
            if best_tmp and best_tmp.exists():
                best_tmp.unlink()
            return

        if score > best_score:
            best_score = score
            if best_tmp and best_tmp.exists():
                best_tmp.unlink()
            best_tmp = out_path.with_suffix(".best.png")
            shutil.move(str(tmp_path), str(best_tmp))
        else:
            tmp_path.unlink(missing_ok=True)

    if best_tmp and best_tmp.exists():
        print(f"   [WARN] Keeping best candidate for {out_path.name} (score={best_score:.3f})")
        best_rgb = np.array(Image.open(best_tmp).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        light_ok, lm = check_lighting_luminosity_match(s1_rgb, best_rgb)
        if not light_ok:
            lab_ref = cv2.cvtColor(s1_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
            lab_bst = cv2.cvtColor(best_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
            for ch in range(3):
                shift = float(np.mean(lab_ref[:, :, ch]) - np.mean(lab_bst[:, :, ch]))
                lab_bst[:, :, ch] = np.clip(lab_bst[:, :, ch] + shift * 0.85, 0.0, 255.0)
            best_rgb = cv2.cvtColor(lab_bst.astype(np.uint8), cv2.COLOR_Lab2RGB)
            _, lm2 = check_lighting_luminosity_match(s1_rgb, best_rgb)
            print(f"   [BG LAB LOCK] Anchored {out_path.name} to s1: {lm} -> {lm2}")
        Image.fromarray(best_rgb, mode="RGB").save(out_path, format="PNG")
        best_tmp.unlink(missing_ok=True)



def get_slot_pin(space_id: str, slot: str) -> tuple[int, int]:
    pins = SPACE_SLOT_LAYOUTS.get(space_id, {}).get("pins", {})
    if slot in pins:
        return tuple(pins[slot])
    tx0, ty0, tx1, ty1 = get_slot_target(space_id, slot)
    return ((tx0 + tx1) // 2, ty1)


def paint_fullroom_pin(
    s1_rgb: np.ndarray,
    space_id: str,
    slot: str,
    out_path: Path,
) -> tuple[int, int]:
    """Paint a small ~24px #FF00FF floor pin marker onto the full 1280x720 s1 background."""
    px, py = get_slot_pin(space_id, slot)
    guided = s1_rgb.copy()
    # Small ~28px magenta pin: circle (r=11) above floor contact tip (px, py) + small floor cross
    cv2.circle(guided, (px, max(14, py - 16)), 11, (255, 0, 255), thickness=-1)
    pts = np.array([[px - 8, max(14, py - 10)], [px + 8, max(14, py - 10)], [px, py]], dtype=np.int32)
    cv2.fillPoly(guided, [pts], (255, 0, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(guided, mode="RGB").save(out_path, format="PNG")
    return px, py


def generate_prop_fullroom_pinned(
    client: LocalComfyImageClient,
    space_id: str,
    item_desc: str,
    clean_s1_rgb: np.ndarray,
    guide_path: Path,
    slot: str,
    out_path: Path,
    max_attempts: int = 3,
) -> tuple[int, int]:
    """Full-room 1280x720 FLUX.1-Kontext-dev generation using a small ~24px #FF00FF floor pin."""
    px, py = paint_fullroom_pin(clean_s1_rgb, space_id, slot, guide_path)
    if slot == "slot4":
        pin_zone = (
            max(0, px - 200),
            max(0, py - 290),
            min(CANVAS_W, px + 180),
            min(CANVAS_H, py + 65),
        )
    else:
        pin_zone = (
            max(0, px - 250),
            max(0, py - 380),
            min(CANVAS_W, px + 250),
            min(CANVAS_H, py + 70),
        )
    pin_marker_box = (
        max(0, px - 24),
        max(0, py - 36),
        min(CANVAS_W, px + 24),
        min(CANVAS_H, py + 12),
    )
    ext_mask = np.ones((CANVAS_H, CANVAS_W), dtype=bool)
    ext_mask[pin_zone[1]:pin_zone[3], pin_zone[0]:pin_zone[2]] = False

    horiz = "far left" if px < 380 else ("back-left" if px < 540 else ("far right" if px > 900 else ("back-right" if px > 740 else "center")))
    depth = "midground" if py < 565 else "foreground"
    prompt = (
        f"Edit this 1280x720 room illustration: completely remove the small bright magenta (#FF00FF) pin marker on the {horiz} {depth} floor, "
        f"and place ONLY {item_desc} resting on the floor at that exact {horiz} {depth} pinned spot (NOT in the center of the room). "
        f"Keep the object at realistic, compact architectural scale relative to the columns and doorway so it fits neatly in that {horiz} floor spot, "
        f"matching the room's 1-point perspective, lighting, and {EDIT_COMIC_LOCK}. "
        f"Cast NO dark floor shadow outside its base. Keep the central carpet, walls, columns, and all other floor areas 100% identical."
    )

    best_score = -1e9
    best_rgb: np.ndarray | None = None
    tmp_path = out_path.with_suffix(".v7.tmp.png")

    for attempt in range(1, max_attempts + 1):
        seed = random.randint(1, 2**31 - 1)
        print(f"   [FULLROOM KONTEXT 1280x720] {out_path.name} pin=({px},{py}) (attempt {attempt}/{max_attempts}, seed={seed})...")
        run_kontext_edit(
            client,
            prompt=prompt,
            reference_image=guide_path,
            output_path=tmp_path,
            width=CANVAS_W,
            height=CANVAS_H,
            steps=20,
            guidance=2.5,
            seed=seed,
            lora_name=None,
        )
        after_rgb = np.array(Image.open(tmp_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        cam_ok, dx, dy, resp = check_camera_lock(clean_s1_rgb, after_rgb, zone=pin_zone, min_resp=0.65)
        align_ok = cam_ok and (abs(dx) <= 1.5) and (abs(dy) <= 1.5)

        mag_pin = check_magenta_ratio(after_rgb, pin_marker_box)
        mag_full = check_magenta_ratio(after_rgb, (0, 0, CANVAS_W, CANVAS_H))
        ext_mad = float(np.mean(np.abs(after_rgb[ext_mask].astype(np.float32) - clean_s1_rgb[ext_mask].astype(np.float32))))

        diff = np.linalg.norm(after_rgb.astype(np.float32) - clean_s1_rgb.astype(np.float32), axis=2) > 36.0
        changed_total = int(np.sum(diff))
        changed_in = int(np.sum(diff[pin_zone[1]:pin_zone[3], pin_zone[0]:pin_zone[2]]))
        occupancy = float(changed_in) / max(1, changed_total)

        diff_clean = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        dys, dxs = np.where(diff_clean)
        prop_w = int(dxs.max() - dxs.min() + 1) if len(dxs) else 0
        prop_h = int(dys.max() - dys.min() + 1) if len(dys) else 0
        max_w_ok = (prop_w <= 320 and prop_h <= 290) if slot == "slot4" else True

        lab_s1 = cv2.cvtColor(clean_s1_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
        lab_aft = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
        ext_dl = abs(float(np.mean(lab_aft[ext_mask, 0]) - np.mean(lab_s1[ext_mask, 0])))
        ext_da = abs(float(np.mean(lab_aft[ext_mask, 1]) - np.mean(lab_s1[ext_mask, 1])))
        ext_db = abs(float(np.mean(lab_aft[ext_mask, 2]) - np.mean(lab_s1[ext_mask, 2])))
        ext_light_ok = (ext_dl <= 4.0) and (ext_da <= 3.0) and (ext_db <= 3.5)

        prop_ink = measure_prop_comic_ink_ratio(after_rgb, diff_clean)
        comic_ok = prop_ink >= 0.42

        pz_diff = diff[pin_zone[1]:pin_zone[3], pin_zone[0]:pin_zone[2]]
        border_touch = max(
            int(pz_diff[:5, :].sum()) if pin_zone[1] <= 2 else 0,
            int(pz_diff[-5:, :].sum()) if pin_zone[3] >= CANVAS_H - 2 else 0,
            int(pz_diff[:, :5].sum()) if pin_zone[0] <= 2 else 0,
            int(pz_diff[:, -5:].sum()) if pin_zone[2] >= CANVAS_W - 2 else 0,
        )

        ok = (
            align_ok
            and ext_light_ok
            and comic_ok
            and (mag_pin < 0.0005)
            and (mag_full < 0.0002)
            and (ext_mad <= 12.0)
            and (changed_in >= 1500)
            and (occupancy >= 0.65)
            and (border_touch <= 8)
            and max_w_ok
        )
        oversize_pen = (max(0, prop_w - 320) + max(0, prop_h - 290)) * 0.02 if slot == "slot4" else 0.0
        score = (
            occupancy
            + prop_ink * 0.8
            + (0.5 if align_ok else -2.0)
            + (0.3 if ext_light_ok else -(ext_dl + ext_da + ext_db) * 0.1)
            - ext_mad * 0.05
            - mag_pin * 300.0
            - border_touch * 0.01
            - oversize_pen
            + min(changed_in, 15000) / 30000.0
        )
        print(
            f"   [V7 GATE] dx={dx:.2f}, dy={dy:.2f}, resp={resp:.2f}, ext_mad={ext_mad:.1f}, ext_dL={ext_dl:.1f}, "
            f"ink={prop_ink:.2f}, mag={mag_pin:.5f}, in_px={changed_in}, span={prop_w}x{prop_h}, occ={occupancy:.2f}, clip={border_touch} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(after_rgb, mode="RGB").save(out_path, format="PNG")
            tmp_path.unlink(missing_ok=True)
            return px, py

        if score > best_score:
            best_score = score
            best_rgb = after_rgb.copy()
        tmp_path.unlink(missing_ok=True)

    if best_rgb is not None:
        print(f"   [WARN] Keeping best v7 candidate for {out_path.name} (score={best_score:.3f})")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(best_rgb, mode="RGB").save(out_path, format="PNG")
    return px, py


def generate_prop_guided(
    client: LocalComfyImageClient,
    space_id: str,
    item_desc: str,
    clean_s1_rgb: np.ndarray,
    guide_path: Path,
    slot: str,
    tier_idx: int,
    out_path: Path,
    max_attempts: int = 2,
) -> None:
    sub_s1, (wx0, wy0, wx1, wy1), (lx0, ly0, lx1, ly1) = paint_subwindow_guide(clean_s1_rgb, space_id, slot, tier_idx, guide_path)
    sw, sh = wx1 - wx0, wy1 - wy0
    prompt = (
        f"Edit this room view: completely remove the thin magenta (#FF00FF) rectangle outline and place ONLY {item_desc} "
        f"inside that exact rectangle resting flat on the floor, drawn in {EDIT_COMIC_LOCK}, "
        f"casting NO dark floor shadow outside its base. Keep the surrounding walls and floor tiles outside the object 100% identical."
    )

    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:24, :] = True
    border_mask[-24:, :] = True
    border_mask[:, :24] = True
    border_mask[:, -24:] = True

    iy0, iy1 = max(0, ly0 - 35), min(sh, ly1 + 15)
    ix0, ix1 = max(0, lx0 - 25), min(sw, lx1 + 25)

    best_score = -1e9
    best_sub_rgb: np.ndarray | None = None
    tmp_sub_path = out_path.with_suffix(".sub.tmp.png")

    for attempt in range(1, max_attempts + 1):
        shrink = 1.0 if attempt == 1 else (0.88 if attempt == 2 else 0.80)
        sub_s1, (wx0, wy0, wx1, wy1), (lx0, ly0, lx1, ly1) = paint_subwindow_guide(
            clean_s1_rgb, space_id, slot, tier_idx, guide_path, shrink_factor=shrink
        )
        sw, sh = wx1 - wx0, wy1 - wy0
        iy0, iy1 = max(0, ly0 - 35), min(sh, ly1 + 15)
        ix0, ix1 = max(0, lx0 - 25), min(sw, lx1 + 25)
        cur_prompt = prompt if attempt == 1 else (
            prompt + " Make sure the full entire object is completely visible inside the frame with clear floor space around all edges."
        )

        seed = random.randint(1, 2**31 - 1)
        print(f"   [SUBWINDOW KONTEXT {sw}x{sh}] {out_path.name} (attempt {attempt}/{max_attempts}, shrink={shrink:.2f}, seed={seed})...")
        run_kontext_edit(
            client,
            prompt=cur_prompt,
            reference_image=guide_path,
            output_path=tmp_sub_path,
            width=sw,
            height=sh,
            steps=20,
            guidance=2.5,
            seed=seed,
            lora_name=None,
        )
        sub_after = np.array(Image.open(tmp_sub_path).convert("RGB").resize((sw, sh), Image.Resampling.LANCZOS))
        mag_ratio = check_magenta_ratio(sub_after, (0, 0, sw, sh))
        ext_mad = float(np.mean(np.abs(sub_after[border_mask].astype(np.float32) - sub_s1[border_mask].astype(np.float32))))

        sub_diff = np.linalg.norm(sub_after.astype(np.float32) - sub_s1.astype(np.float32), axis=2) > 38.0
        changed_total = int(np.sum(sub_diff))
        changed_in = int(np.sum(sub_diff[iy0:iy1, ix0:ix1]))
        occupancy = float(changed_in) / max(1, changed_total)

        clip_diff = np.linalg.norm(sub_after.astype(np.float32) - sub_s1.astype(np.float32), axis=2) > 42.0
        border_touch = max(
            int(clip_diff[2:7, :].sum()),
            int(clip_diff[-7:-2, :].sum()),
            int(clip_diff[:, 2:7].sum()),
            int(clip_diff[:, -7:-2].sum()),
        )

        ok = (
            (mag_ratio < 0.0003)
            and (ext_mad <= 20.0)
            and (changed_in >= 1500)
            and (occupancy >= 0.65)
            and (border_touch <= 8)
        )
        score = occupancy - ext_mad * 0.04 - mag_ratio * 200.0 - border_touch * 0.01 + min(changed_in, 12000) / 30000.0
        print(
            f"   [SUB GATE] ext_mad={ext_mad:.1f}, mag={mag_ratio:.5f}, in_px={changed_in}, occ={occupancy:.2f}, clip={border_touch} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            full_after = clean_s1_rgb.copy()
            full_after[wy0:wy1, wx0:wx1] = sub_after
            Image.fromarray(full_after, mode="RGB").save(out_path, format="PNG")
            tmp_sub_path.unlink(missing_ok=True)
            return

        if score > best_score:
            best_score = score
            best_sub_rgb = sub_after.copy()
        tmp_sub_path.unlink(missing_ok=True)

    if best_sub_rgb is not None:
        print(f"   [WARN] Keeping best subwindow candidate for {out_path.name} (score={best_score:.3f})")
        full_after = clean_s1_rgb.copy()
        full_after[wy0:wy1, wx0:wx1] = best_sub_rgb
        Image.fromarray(full_after, mode="RGB").save(out_path, format="PNG")


def extract_superposition_v5(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    space_id: str,
    slot: str,
    tier_idx: int,
) -> tuple[Image.Image, dict[str, int]]:
    """
    Exterior-connected cavity & GrabCut-refined superposition extraction (v5.2):
    - Uses per-space floor-calibrated sub-window & target envelope
    - Uses Superposition-Guided GrabCut so low-contrast grey/white/black prop interiors stay 100% solid
    - Preserves genuine floor-matching kneeholes/leg openings while stripping dark base cast-shadow blobs.
    """
    wx0, wy0, wx1, wy1 = get_slot_window(space_id, slot)
    gx0, gy0, gx1, gy1 = compute_tier_box(space_id, slot, tier_idx)
    sx0 = max(wx0 + 4, gx0 - 95)
    sy0 = max(wy0 + 4, gy0 - 95)
    sx1 = min(wx1 - 4, gx1 + 95)
    sy1 = min(wy1 - 4, gy1 + 24)

    b_patch = before_rgb[sy0:sy1, sx0:sx1]
    a_patch = after_rgb[sy0:sy1, sx0:sx1]
    ph, pw = b_patch.shape[:2]

    b_f = b_patch.astype(np.float32)
    a_f = a_patch.astype(np.float32)

    diff_max = np.max(np.abs(a_f - b_f), axis=2)
    diff_l2 = np.linalg.norm(a_f - b_f, axis=2)

    lab_b = cv2.cvtColor(b_patch, cv2.COLOR_RGB2Lab).astype(np.float32)
    lab_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2Lab).astype(np.float32)
    delta_chroma = np.hypot(lab_a[:, :, 1] - lab_b[:, :, 1], lab_a[:, :, 2] - lab_b[:, :, 2])

    lum_b = cv2.cvtColor(b_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lum_a = cv2.cvtColor(a_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    max_a = np.max(a_f, axis=2)

    fg_raw = (diff_max > 28.0) | (diff_l2 > 38.0) | (delta_chroma > 16.0)

    k = (lum_a + 1.0) / (lum_b + 1.0)
    predicted = np.clip(b_f * k[:, :, None], 0.0, 255.0)
    d_shadow = np.linalg.norm(a_f - predicted, axis=2)

    before_edges = cv2.Canny(lum_b.astype(np.uint8), 50, 140) > 0
    after_edges = cv2.Canny(lum_a.astype(np.uint8), 50, 140) > 0
    before_edges_dil = cv2.dilate(before_edges.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    new_edge = after_edges & (~before_edges_dil)

    is_cast_shadow = (
        (k >= 0.25)
        & (k <= 1.06)
        & (d_shadow < 28.0)
        & (delta_chroma < 18.0)
        & (lum_a >= 45.0)
        & (~new_edge)
    )

    fg_init = (fg_raw & (~is_cast_shadow)).astype(np.uint8) * 255
    # Include newly inked silhouette outlines so low-contrast interiors get enclosed before GrabCut
    fg_with_ink = fg_init | ((new_edge & (diff_l2 > 14.0)).astype(np.uint8) * 255)
    fg_with_ink = cv2.morphologyEx(fg_with_ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

    # Superposition-Guided GrabCut refinement: recovers flat grey/white/black interiors inside inked outlines
    gc_mask = np.full((ph, pw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[(diff_l2 < 12.0) & (~new_edge) & (fg_with_ink == 0)] = cv2.GC_BGD
    gc_mask[is_cast_shadow & (diff_l2 < 35.0)] = cv2.GC_BGD
    gc_mask[(diff_l2 > 42.0) | (delta_chroma > 22.0)] = cv2.GC_FGD
    gc_mask[(fg_with_ink > 0) & (gc_mask != cv2.GC_BGD) & (gc_mask != cv2.GC_FGD)] = cv2.GC_PR_FGD

    # Keep 1px border guaranteed background for GrabCut stability
    gc_mask[0, :] = cv2.GC_BGD
    gc_mask[-1, :] = cv2.GC_BGD
    gc_mask[:, 0] = cv2.GC_BGD
    gc_mask[:, -1] = cv2.GC_BGD

    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        try:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(a_patch, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            gc_fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & (~is_cast_shadow)
            # Only accept GrabCut pixels that are either in fg_with_ink or enclosed/adjacent to fg_with_ink
            fg_dil = cv2.dilate(fg_with_ink, np.ones((21, 21), np.uint8), iterations=1) > 0
            fg_init = np.where(gc_fg & fg_dil, 255, fg_init).astype(np.uint8)
        except Exception:
            pass

    fg_init = cv2.morphologyEx(fg_init, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    fg_init = cv2.morphologyEx(fg_init, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    n, lbls, stats, _ = cv2.connectedComponentsWithStats(fg_init, 8)
    clean = np.zeros((ph, pw), dtype=np.uint8)

    best_idx = -1
    best_area = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 400 and area > best_area:
            best_area = area
            best_idx = i

    if best_idx > 0:
        bx0 = int(stats[best_idx, cv2.CC_STAT_LEFT])
        by0 = int(stats[best_idx, cv2.CC_STAT_TOP])
        bx1 = bx0 + int(stats[best_idx, cv2.CC_STAT_WIDTH])
        by1 = by0 + int(stats[best_idx, cv2.CC_STAT_HEIGHT])

        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if i == best_idx:
                clean[lbls == i] = 255
            elif area >= 350:
                cx0 = int(stats[i, cv2.CC_STAT_LEFT])
                cy0 = int(stats[i, cv2.CC_STAT_TOP])
                cx1 = cx0 + int(stats[i, cv2.CC_STAT_WIDTH])
                cy1 = cy0 + int(stats[i, cv2.CC_STAT_HEIGHT])
                dx = max(0, cx0 - bx1, bx0 - cx1)
                dy = max(0, cy0 - by1, by0 - cy1)
                if dx <= 22 and dy <= 22:
                    clean[lbls == i] = 255

    ys_fg, xs_fg = np.where(clean > 0)
    if len(ys_fg) > 0:
        by0, by1 = int(ys_fg.min()), int(ys_fg.max()) + 1
        bx0, bx1 = int(xs_fg.min()), int(xs_fg.max()) + 1
        prop_h = max(1, by1 - by0)

        # 1. Preserve white/light parts in top 45% over bright windows, while stripping lower-zone floor gaps cleanly
        inv = (clean == 0).astype(np.uint8)
        hn, hlbls, hstats, _ = cv2.connectedComponentsWithStats(inv, 4)
        for hi in range(1, hn):
            hx0 = int(hstats[hi, cv2.CC_STAT_LEFT])
            hy0 = int(hstats[hi, cv2.CC_STAT_TOP])
            hx1 = hx0 + int(hstats[hi, cv2.CC_STAT_WIDTH])
            hy1 = hy0 + int(hstats[hi, cv2.CC_STAT_HEIGHT])
            touches_border = (hx0 == 0) or (hy0 == 0) or (hx1 >= pw) or (hy1 >= ph)
            if not touches_border:
                h_area = int(hstats[hi, cv2.CC_STAT_AREA])
                h_mask = hlbls == hi
                cy_mid = (hy0 + hy1) * 0.5
                diff_med = float(np.median(diff_l2[h_mask]))
                lum_b_med = float(np.median(lum_b[h_mask]))
                shadow_med = float(np.median(d_shadow[h_mask]))

                if h_area <= 140:
                    clean[h_mask] = 255
                elif hy1 <= by0 + int(0.45 * prop_h) and h_area <= 4500:
                    clean[h_mask] = 255
                elif cy_mid >= by0 + 0.45 * prop_h and (diff_med < 46.0 or shadow_med < 38.0) and lum_b_med < 220.0:
                    clean[h_mask] = 0
                elif cy_mid >= by0 + 0.35 * prop_h and (diff_med < 36.0 or shadow_med < 28.0) and lum_b_med < 220.0:
                    clean[h_mask] = 0
                elif h_area <= 1800 and diff_med >= 40.0:
                    clean[h_mask] = 255

        # Also strip lower-half enclosed or semi-enclosed floor pockets matching floor hue (under crossbars/legs)
        low_band = np.zeros((ph, pw), dtype=bool)
        low_band[by0 + int(0.55 * prop_h):by1, :] = True

        # Sample untouched surrounding floor pixels next to the base (catches shaded floor even under bright sunbeams)
        ext_floor_mask = low_band & (clean == 0)
        floor_match = np.zeros((ph, pw), dtype=bool)
        if np.sum(ext_floor_mask) >= 100:
            fl_samples = a_f[ext_floor_mask]
            fl_med_rgb = np.median(fl_samples, axis=0)
            b_fl_med_rgb = np.median(b_f[ext_floor_mask], axis=0)
            dist_to_ext_floor = np.linalg.norm(a_f - fl_med_rgb[None, None, :], axis=2)
            before_is_floor = np.linalg.norm(b_f - b_fl_med_rgb[None, None, :], axis=2) < 85.0
            # Strip only if BOTH after matches floor AND before was also floor (never strips orange crates over green walls!)
            floor_match = (dist_to_ext_floor < 40.0) & before_is_floor & (lum_a >= 75.0) & (~new_edge)

        shadowed_floor_pockets = (
            low_band
            & (
                ((diff_l2 < 46.0) & (d_shadow < 34.0) & (delta_chroma < 24.0) & (k >= 0.35) & (k <= 1.12))
                | floor_match
            )
            & (~new_edge)
        )
        # Only strip lower-band floor pockets if they connect to open exterior floor (clean == 0)
        # so solid matching-wood crate/podium slats sealed inside black ink outlines are never punched out!
        pocket_plus_ext = ((clean == 0) | shadowed_floor_pockets).astype(np.uint8)
        sn, slbls, sstats, _ = cv2.connectedComponentsWithStats(pocket_plus_ext, 4)
        for si in range(1, sn):
            sx_l = int(sstats[si, cv2.CC_STAT_LEFT])
            sy_t = int(sstats[si, cv2.CC_STAT_TOP])
            sx_r = sx_l + int(sstats[si, cv2.CC_STAT_WIDTH])
            sy_b = sy_t + int(sstats[si, cv2.CC_STAT_HEIGHT])
            if (sx_l == 0) or (sy_t == 0) or (sx_r >= pw) or (sy_b >= ph):
                strip_p = (slbls == si) & shadowed_floor_pockets
                clean[strip_p] = 0

        # 2. Exterior-connected flood-fill through low-diff / cast-shadow channels opens desk kneeholes & leg openings
        # Protect newly drawn edges so narrow matching-color wooden borders aren't eaten inward
        cav_passable = ((clean == 0) | (((diff_l2 < 24.0) | is_cast_shadow) & (~new_edge))).astype(np.uint8)
        cn, clbls, cstats, _ = cv2.connectedComponentsWithStats(cav_passable, 4)
        for ci in range(1, cn):
            cx0 = int(cstats[ci, cv2.CC_STAT_LEFT])
            cy0 = int(cstats[ci, cv2.CC_STAT_TOP])
            cx1 = cx0 + int(cstats[ci, cv2.CC_STAT_WIDTH])
            cy1 = cy0 + int(cstats[ci, cv2.CC_STAT_HEIGHT])
            touches_ext = (cx0 == 0) or (cy0 == 0) or (cx1 >= pw) or (cy1 >= ph)
            if touches_ext:
                c_mask = clbls == ci
                strip = c_mask & ((diff_l2 < 24.0) | is_cast_shadow) & (~new_edge)
                clean[strip] = 0

        # 3. Column-Support-Aware Dark Cast-Shadow Puddle Trimmer (bottom 29%, tight pitch-black hatch only)
        sup_y0 = by0 + int(0.12 * prop_h)
        sup_y1 = max(sup_y0 + 1, by1 - int(0.28 * prop_h))
        col_support = np.mean(clean[sup_y0:sup_y1, :] > 0, axis=0)
        col_support_max = cv2.dilate(col_support[None, :].astype(np.float32), np.ones((1, 11), np.float32), iterations=1)[0]
        bot_start = max(0, by1 - int(0.29 * prop_h))
        bot_band = np.zeros((ph, pw), dtype=bool)
        bot_band[bot_start:by1, :] = True

        no_body_above = (col_support_max < 0.22)[None, :]
        black_shadow_cand = (clean > 0) & bot_band & (max_a < 50.0) & (k < 0.80) & no_body_above
        if np.any(black_shadow_cand):
            hatch_region = ((clean > 0) & bot_band & (max_a < 56.0) & (k < 0.85) & no_body_above).astype(np.uint8)
            bn, blbls, bstats, _ = cv2.connectedComponentsWithStats(hatch_region, 8)
            for bi in range(1, bn):
                b_mask = blbls == bi
                bw = int(bstats[bi, cv2.CC_STAT_WIDTH])
                if int(bstats[bi, cv2.CC_STAT_AREA]) >= 25 and bw >= 22 and np.any(b_mask & black_shadow_cand):
                    clean[b_mask] = 0

        # Also seal top-half paper/screen regions where background window nearly matched white foreground
        inv2 = (clean == 0).astype(np.uint8)
        hn2, hlbls2, hstats2, _ = cv2.connectedComponentsWithStats(inv2, 4)
        for hi in range(1, hn2):
            hx0 = int(hstats2[hi, cv2.CC_STAT_LEFT])
            hy0 = int(hstats2[hi, cv2.CC_STAT_TOP])
            hx1 = hx0 + int(hstats2[hi, cv2.CC_STAT_WIDTH])
            hy1 = hy0 + int(hstats2[hi, cv2.CC_STAT_HEIGHT])
            touches_border = (hx0 == 0) or (hy0 == 0) or (hx1 >= pw) or (hy1 >= ph)
            if (not touches_border) and hy1 <= by0 + int(0.45 * prop_h) and int(hstats2[hi, cv2.CC_STAT_AREA]) <= 4500:
                clean[hlbls2 == hi] = 255

    # Re-prune tiny detached shadow/fringe specks left after wing trimming (keep main prop + nearby valid parts)
    rn, rlbls, rstats, _ = cv2.connectedComponentsWithStats((clean > 0).astype(np.uint8), 8)
    pruned = np.zeros_like(clean)
    main_i = -1
    main_a = 0
    for ri in range(1, rn):
        ra = int(rstats[ri, cv2.CC_STAT_AREA])
        if ra > main_a:
            main_a = ra
            main_i = ri
    if main_i > 0:
        pruned[rlbls == main_i] = 255
        for ri in range(1, rn):
            if ri != main_i and int(rstats[ri, cv2.CC_STAT_AREA]) >= 220:
                pruned[rlbls == ri] = 255
        clean = pruned

    # Shave 1-2px outer boundary pixels where RGB matches Stage-1 floor (eliminates terracotta/white border dots)
    clean_b = clean > 0
    inner = cv2.erode(clean_b.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    outer_ring = clean_b & (~inner)
    fringe = outer_ring & (
        ((diff_l2 < 40.0) & (lum_a > 90.0))
        | ((d_shadow < 28.0) & (delta_chroma < 22.0) & (lum_a > 65.0))
        | is_cast_shadow
    )
    clean[fringe] = 0

    # Keep only largest solid component + valid attached parts >= 120px after outer fringe shave
    fn, flbls, fstats, _ = cv2.connectedComponentsWithStats((clean > 0).astype(np.uint8), 8)
    clean_final = np.zeros_like(clean)
    for fi in range(1, fn):
        if int(fstats[fi, cv2.CC_STAT_AREA]) >= 100:
            clean_final[flbls == fi] = 255
    clean = clean_final

    # Guided 1px outer edge anti-alias feather while keeping solid interior opaque (255)
    blurred = cv2.GaussianBlur(clean.astype(np.float32), (3, 3), sigmaX=0.55)
    interior_solid = cv2.erode((clean > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    alpha = np.where(interior_solid, 255.0, blurred)
    alpha = np.where(clean == 0, 0.0, alpha)

    rgba = np.dstack([a_patch, np.clip(np.round(alpha), 0, 255).astype(np.uint8)])
    rgba = alpha_bleed_pixelfix(rgba, iterations=6)

    ys, xs = np.where(rgba[:, :, 3] > 8)
    if len(xs) == 0 or len(ys) == 0:
        crop_x0, crop_y0, crop_x1, crop_y1 = 0, 0, pw, ph
    else:
        crop_x0 = max(0, int(xs.min()) - 2)
        crop_y0 = max(0, int(ys.min()) - 2)
        crop_x1 = min(pw, int(xs.max()) + 3)
        crop_y1 = min(ph, int(ys.max()) + 3)

    cropped = Image.fromarray(rgba[crop_y0:crop_y1, crop_x0:crop_x1], mode="RGBA")
    placement = {
        "x0": sx0 + crop_x0,
        "y0": sy0 + crop_y0,
        "w": crop_x1 - crop_x0,
        "h": crop_y1 - crop_y0,
    }
    return cropped, placement


def prepare_space_dir(space_dir: Path, keep_backgrounds: bool, force: bool, partial_slots: bool = False) -> dict[str, Path]:
    bg_dir = space_dir / "backgrounds"
    guide_dir = space_dir / "guides_v5"
    after_dir = space_dir / "after_raw"
    prop_dir = space_dir / "props_inroom"
    init_marker = space_dir / ".v5_initialized"

    if (force and not partial_slots) or not init_marker.exists():
        # Clear stale v4 outputs so old v4 images/masks are never mixed with v5
        for stale_dir in (guide_dir, after_dir, prop_dir):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        if not keep_backgrounds and bg_dir.exists():
            shutil.rmtree(bg_dir)
        for stale_file in [
            space_dir / "manifest.json",
            space_dir / "contact_sheet_v4.png",
            *[space_dir / f"preview_v4_s{s}_t{s}.png" for s in range(1, 5)],
        ]:
            stale_file.unlink(missing_ok=True)
        for d in (bg_dir, guide_dir, after_dir, prop_dir):
            d.mkdir(parents=True, exist_ok=True)
        init_marker.write_text("v5\n", encoding="utf-8")
    else:
        for d in (bg_dir, guide_dir, after_dir, prop_dir):
            d.mkdir(parents=True, exist_ok=True)

    return {"bg": bg_dir, "guide": guide_dir, "after": after_dir, "prop": prop_dir}


def rebuild_space_previews_and_sheet(space_dir: Path, bg_dir: Path, prop_dir: Path, prefix: str, manifest: dict) -> None:
    for stage in range(1, 5):
        bg = Image.open(bg_dir / f"{prefix}_s{stage}.png").convert("RGBA").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        for slot in Z_ORDER:
            k = f"{slot}_t{stage}"
            p_img = Image.open(prop_dir / f"{k}.png").convert("RGBA")
            pos = manifest["props"][k]
            bg.alpha_composite(p_img, (pos["x0"], pos["y0"]))
        bg.save(space_dir / f"preview_v4_s{stage}_t{stage}.png")

    cell_w, cell_h = 420, 360
    sheet = Image.new("RGBA", (cell_w * 4, cell_h * 4), (34, 38, 46, 255))
    sq = 24
    arr = np.array(sheet)
    yy, xx = np.indices((cell_h * 4, cell_w * 4))
    arr[((yy // sq) + (xx // sq)) % 2 == 0] = [44, 49, 58, 255]
    sheet = Image.fromarray(arr, mode="RGBA")

    for r, slot in enumerate(Z_ORDER):
        for c in range(1, 5):
            im = Image.open(prop_dir / f"{slot}_t{c}.png").convert("RGBA")
            im.thumbnail((cell_w - 16, cell_h - 16), Image.Resampling.LANCZOS)
            cx = (c - 1) * cell_w + (cell_w - im.width) // 2
            cy = r * cell_h + (cell_h - im.height) // 2
            sheet.alpha_composite(im, (cx, cy))
    sheet.save(space_dir / "contact_sheet_v4.png")


def run_space_regen_clipped(
    client: LocalComfyImageClient,
    space_id: str,
    slots_filter: list[str] | None = None,
) -> int:
    """Regenerate only props whose existing after_raw clipped at the subwindow border or are in FORCE_REGEN_PROPS."""
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    bg_dir = space_dir / "backgrounds"
    guide_dir = space_dir / "guides_v5"
    after_dir = space_dir / "after_raw"
    s1_path = bg_dir / f"{prefix}_s1.png"
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    manifest_path = space_dir / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_windows = old_manifest.get("slot_windows", {})

    slots_to_run = slots_filter if slots_filter else Z_ORDER
    regen_count = 0
    for slot in slots_to_run:
        old_win = tuple(old_windows.get(slot, get_slot_window(space_id, slot)))
        for tier_idx, item_desc in enumerate(spec["props"][slot], start=1):
            key = f"{slot}_t{tier_idx}"
            after_path = after_dir / f"{key}.png"
            needs_regen = not after_path.exists() or ((space_id, key) in FORCE_REGEN_PROPS)
            if not needs_regen:
                after_rgb = np.array(Image.open(after_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
                b_touch = compute_border_touch(clean_s1_rgb, after_rgb, old_win)
                if b_touch > 25:
                    print(f"   [CLIPPED DETECTED] {space_id}/{key} old_border_touch={b_touch} -> regenerating in 640x480")
                    needs_regen = True
            if needs_regen:
                regen_count += 1
                guide_path = guide_dir / f"{key}_guide.png"
                generate_prop_guided(client, space_id, item_desc, clean_s1_rgb, guide_path, slot, tier_idx, after_path, max_attempts=3)
    print(f"[REGEN CLIPPED] {space_id}: regenerated {regen_count} props")
    return regen_count


def reextract_under_bridge_v6(sess) -> list[dict]:
    """Re-extract all 16 UnderBridge props (ub_bed..ub_pet) using BiRefNet+Superposition v6.1."""
    ub_dir = OUT_ROOT.parent / "under_bridge_v4"
    bg_dir = ub_dir / "backgrounds"
    after_dir = ub_dir / "after_raw"
    prop_dir = ub_dir / "props_inroom"
    prop_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import generate_under_bridge_v4_inroom as ub_mod

    s1_rgb = np.array(Image.open(bg_dir / "under_bridge_s1.png").convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    manifest_path = ub_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audits = []

    for slot in ub_mod.Z_ORDER:
        anchor = ub_mod.SLOT_ANCHORS[slot]
        for tier_idx in range(1, 5):
            key = f"{slot}_t{tier_idx}"
            after_rgb = np.array(Image.open(after_dir / f"{key}.png").convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
            diff = np.linalg.norm(after_rgb.astype(np.float32) - s1_rgb.astype(np.float32), axis=2) > 36.0
            ys, xs = np.where(diff)
            if len(xs) > 0:
                wx0 = max(0, int(xs.min()) - 80)
                wy0 = max(0, int(ys.min()) - 80)
                wx1 = min(CANVAS_W, int(xs.max()) + 80)
                wy1 = min(CANVAS_H, int(ys.max()) + 80)
            else:
                wx0, wy0, wx1, wy1 = 0, 140, CANVAS_W, CANVAS_H
            win = (wx0, wy0, wx1, wy1)
            tgt = (wx0 + 16, wy0 + 16, wx1 - 16, wy1 - 16)

            cut_img, _, audit = extract_prop_birefnet_superposition(sess, s1_rgb, after_rgb, win, tgt)
            placed_img, placement = ub_mod.place_prop_at_anchor(cut_img, anchor)
            placed_img.save(prop_dir / f"{key}.png", format="PNG", optimize=True)
            manifest["props"][key] = placement
            audits.append({"space": "UnderBridge", "prop": key, **audit})
            print(f"   [V6.1 UB] {key} -> {placement['w']}x{placement['h']} clip={audit['border_clip_run']} wf={audit['white_fringe_ratio']}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Rebuild previews + checkerboard contact sheet
    for stage in range(1, 5):
        bg = Image.open(bg_dir / f"under_bridge_s{stage}.png").convert("RGBA").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        for slot in ub_mod.Z_ORDER:
            k = f"{slot}_t{stage}"
            p_img = Image.open(prop_dir / f"{k}.png").convert("RGBA")
            pos = manifest["props"][k]
            bg.alpha_composite(p_img, (pos["x0"], pos["y0"]))
        bg.save(ub_dir / f"preview_v4_s{stage}_t{stage}.png")

    cell_w, cell_h = 420, 360
    sheet = Image.new("RGBA", (cell_w * 4, cell_h * 4), (34, 38, 46, 255))
    sq = 24
    arr = np.array(sheet)
    yy, xx = np.indices((cell_h * 4, cell_w * 4))
    arr[((yy // sq) + (xx // sq)) % 2 == 0] = [44, 49, 58, 255]
    sheet = Image.fromarray(arr, mode="RGBA")
    for r, slot in enumerate(ub_mod.Z_ORDER):
        for c in range(1, 5):
            im = Image.open(prop_dir / f"{slot}_t{c}.png").convert("RGBA")
            im.thumbnail((cell_w - 16, cell_h - 16), Image.Resampling.LANCZOS)
            cx = (c - 1) * cell_w + (cell_w - im.width) // 2
            cy = r * cell_h + (cell_h - im.height) // 2
            sheet.alpha_composite(im, (cx, cy))
    sheet.save(ub_dir / "contact_sheet_v4.png")
    print(f"[DONE V6.1] UnderBridge -> {ub_dir}")
    return audits


def reextract_space_birefnet(
    sess,
    space_dir: Path,
    space_id: str,
    prefix: str,
    slots_filter: list[str] | None = None,
) -> list[dict]:
    """Re-extract all props in space_dir using BiRefNet + Superposition and rebuild previews + contact sheet."""
    bg_dir = space_dir / "backgrounds"
    after_dir = space_dir / "after_raw"
    prop_dir = space_dir / "props_inroom"
    prop_dir.mkdir(parents=True, exist_ok=True)
    s1_path = bg_dir / f"{prefix}_s1.png"
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))

    manifest_path = space_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "canvas_w": CANVAS_W,
        "canvas_h": CANVAS_H,
        "z_order": Z_ORDER,
        "props": {},
    }
    manifest["pipeline_version"] = "v6"
    if space_id in SPACE_SPECS:
        space_windows = {s: get_zero_clip_window(space_id, s) for s in Z_ORDER}
        space_targets = {s: get_slot_target(space_id, s) for s in Z_ORDER}
        manifest["slot_windows"] = space_windows
        manifest["slot_targets"] = space_targets
    else:
        space_windows = {s: tuple(manifest["slot_windows"][s]) for s in Z_ORDER} if "slot_windows" in manifest else {
            s: get_zero_clip_window(space_id, s) for s in Z_ORDER
        }
        space_targets = {s: tuple(manifest["slot_targets"][s]) for s in Z_ORDER} if "slot_targets" in manifest else {
            s: SLOT_TARGETS[s] for s in Z_ORDER
        }

    audits = []
    slots_to_run = slots_filter if slots_filter else Z_ORDER
    for slot in slots_to_run:
        win = tuple(space_windows[slot])
        tgt = tuple(space_targets[slot])
        for tier_idx in range(1, 5):
            key = f"{slot}_t{tier_idx}"
            after_path = after_dir / f"{key}.png"
            out_prop = prop_dir / f"{key}.png"
            after_rgb = np.array(Image.open(after_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
            cut_img, placement, audit = extract_prop_birefnet_superposition(sess, clean_s1_rgb, after_rgb, win, tgt)
            cut_img.save(out_prop, format="PNG", optimize=True)
            manifest["props"][key] = placement
            audits.append({"space": space_id, "prop": key, **audit})
            print(f"   [V6 BIREFNET] {space_id}/{key} -> {placement['w']}x{placement['h']} clip={audit['border_clip_run']} wf={audit['white_fringe_ratio']}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rebuild_space_previews_and_sheet(space_dir, bg_dir, prop_dir, prefix, manifest)
    print(f"[DONE V6] {space_id} -> {space_dir}")
    return audits


def run_space(
    client: LocalComfyImageClient,
    space_id: str,
    keep_backgrounds: bool = False,
    force: bool = False,
    backgrounds_only: bool = False,
    s1_only: bool = False,
    pilot_tier1: bool = False,
    slots_filter: list[str] | None = None,
) -> None:
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    dirs = prepare_space_dir(space_dir, keep_backgrounds=keep_backgrounds, force=force, partial_slots=bool(slots_filter))
    bg_dir, guide_dir, after_dir, prop_dir = dirs["bg"], dirs["guide"], dirs["after"], dirs["prop"]

    print(f"\n================ {space_id} (keep_backgrounds={keep_backgrounds}) ================")

    # 1. Stage 1..4 backgrounds
    s1_path = bg_dir / f"{prefix}_s1.png"
    if not keep_backgrounds or not s1_path.exists():
        if not s1_path.exists():
            generate_s1_style_gated(client, spec["s1"], s1_path, max_attempts=2)
        if s1_only:
            print(f"[DONE S1 ONLY] {space_id} -> {s1_path}")
            return
        for st in (2, 3, 4):
            prev_path = bg_dir / f"{prefix}_s{st - 1}.png"
            out_bg = bg_dir / f"{prefix}_s{st}.png"
            if not out_bg.exists():
                generate_bg_stage_locked(
                    client, spec[f"s{st}"], prev_path, s1_path, out_bg, guidance=2.5, min_resp=0.65, max_attempts=2
                )
    else:
        for st in range(1, 5):
            p = bg_dir / f"{prefix}_s{st}.png"
            if not p.exists():
                raise FileNotFoundError(f"--keep-backgrounds specified but missing {p}")

    if backgrounds_only:
        print(f"[DONE BACKGROUNDS] {space_id} s1..s4 ready -> {bg_dir}")
        return

    # 2. In-Room Guided Props (strictly inside perspective sub-windows & targets)
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    space_windows = {s: get_slot_window(space_id, s) for s in Z_ORDER}
    space_targets = {s: get_slot_target(space_id, s) for s in Z_ORDER}
    manifest_path = space_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["pipeline_version"] = "v5.2"
        manifest["slot_windows"] = space_windows
        manifest["slot_targets"] = space_targets
        manifest.setdefault("props", {})
    else:
        manifest = {
            "pipeline_version": "v5.2",
            "canvas_w": CANVAS_W,
            "canvas_h": CANVAS_H,
            "z_order": Z_ORDER,
            "slot_windows": space_windows,
            "slot_targets": space_targets,
            "props": {},
        }

    tiers_to_run = [1] if pilot_tier1 else [1, 2, 3, 4]
    slots_to_run = slots_filter if slots_filter else Z_ORDER
    total_props = len(slots_to_run) * len(tiers_to_run)
    prop_idx = 0
    for slot in slots_to_run:
        for tier_idx, item_desc in enumerate(spec["props"][slot], start=1):
            if tier_idx not in tiers_to_run:
                continue
            prop_idx += 1
            key = f"{slot}_t{tier_idx}"
            fname = f"{key}.png"
            guide_path = guide_dir / f"{key}_guide.png"
            after_path = after_dir / fname
            out_prop = prop_dir / fname

            if force or not after_path.exists():
                print(f"[PROP {prop_idx}/{total_props}] {space_id} -> {fname}")
                generate_prop_guided(client, space_id, item_desc, clean_s1_rgb, guide_path, slot, tier_idx, after_path, max_attempts=3)

            after_rgb = np.array(Image.open(after_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
            cut_img, placement = extract_superposition_v5(clean_s1_rgb, after_rgb, space_id, slot, tier_idx)
            cut_img.save(out_prop, format="PNG", optimize=True)
            manifest["props"][key] = placement
            print(f"   [NATIVE EXTRACT] {fname} -> x0={placement['x0']}, y0={placement['y0']}, {placement['w']}x{placement['h']}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if pilot_tier1:
        bg = Image.open(bg_dir / f"{prefix}_s1.png").convert("RGBA").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        for slot in Z_ORDER:
            k = f"{slot}_t1"
            p_img = Image.open(prop_dir / f"{k}.png").convert("RGBA")
            pos = manifest["props"][k]
            bg.alpha_composite(p_img, (pos["x0"], pos["y0"]))
        bg.save(space_dir / "preview_v4_s1_t1.png")
        print(f"[PILOT TIER 1 DONE] {space_id} -> {space_dir / 'preview_v4_s1_t1.png'}")
        return

    # 3. Build Stage 1..4 Composites using exact native coordinates
    for stage in range(1, 5):
        bg = Image.open(bg_dir / f"{prefix}_s{stage}.png").convert("RGBA").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        for slot in Z_ORDER:
            k = f"{slot}_t{stage}"
            p_img = Image.open(prop_dir / f"{k}.png").convert("RGBA")
            pos = manifest["props"][k]
            bg.alpha_composite(p_img, (pos["x0"], pos["y0"]))
        bg.save(space_dir / f"preview_v4_s{stage}_t{stage}.png")

    # 4. Build checkerboard contact sheet (makes any white or floor fringe blatantly obvious)
    cell_w, cell_h = 420, 360
    sheet = Image.new("RGBA", (cell_w * 4, cell_h * 4), (34, 38, 46, 255))
    # Subtle dark checkerboard so white fringes AND black ink are both clearly visible
    sq = 24
    arr = np.array(sheet)
    yy, xx = np.indices((cell_h * 4, cell_w * 4))
    checker = ((yy // sq) + (xx // sq)) % 2 == 0
    arr[checker] = [44, 49, 58, 255]
    sheet = Image.fromarray(arr, mode="RGBA")

    for r, slot in enumerate(Z_ORDER):
        for c in range(1, 5):
            im = Image.open(prop_dir / f"{slot}_t{c}.png").convert("RGBA")
            im.thumbnail((cell_w - 16, cell_h - 16), Image.Resampling.LANCZOS)
            cx = (c - 1) * cell_w + (cell_w - im.width) // 2
            cy = r * cell_h + (cell_h - im.height) // 2
            sheet.alpha_composite(im, (cx, cy))
    sheet.save(space_dir / "contact_sheet_v4.png")
    print(f"[DONE] {space_id} complete -> {space_dir}")



def run_v7_gen(
    client: LocalComfyImageClient,
    space_id: str,
    tiers: list[int],
    slots_filter: list[str] | None = None,
    force: bool = False,
) -> None:
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    bg_dir = space_dir / "backgrounds"
    guide_dir = space_dir / "guides_v7"
    after_dir = space_dir / "after_raw_v7"
    guide_dir.mkdir(parents=True, exist_ok=True)
    after_dir.mkdir(parents=True, exist_ok=True)

    s1_path = bg_dir / f"{prefix}_s1.png"
    if not s1_path.exists():
        raise FileNotFoundError(f"Missing s1 background: {s1_path}")
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))

    slots_to_run = slots_filter if slots_filter else Z_ORDER
    for slot in slots_to_run:
        for tier_idx, item_desc in enumerate(spec["props"][slot], start=1):
            if tier_idx not in tiers:
                continue
            key = f"{slot}_t{tier_idx}"
            guide_path = guide_dir / f"{key}_pin.png"
            after_path = after_dir / f"{key}.png"
            if force or not after_path.exists():
                print(f"[V7 GEN] {space_id}/{key}: {item_desc}")
                generate_prop_fullroom_pinned(client, space_id, item_desc, clean_s1_rgb, guide_path, slot, after_path, max_attempts=3)
            else:
                print(f"[V7 GEN SKIP] {after_path} exists")


def run_v7_extract(
    sess,
    space_id: str,
    tiers: list[int],
    slots_filter: list[str] | None = None,
) -> list[dict]:
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    bg_dir = space_dir / "backgrounds"
    after_dir = space_dir / "after_raw_v7"
    prop_dir = space_dir / "props_inroom"
    prop_dir.mkdir(parents=True, exist_ok=True)

    s1_path = bg_dir / f"{prefix}_s1.png"
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))

    manifest_path = space_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "canvas_w": CANVAS_W,
        "canvas_h": CANVAS_H,
        "z_order": Z_ORDER,
        "props": {},
    }
    manifest["pipeline_version"] = "v7"
    manifest["slot_pins"] = {s: get_slot_pin(space_id, s) for s in Z_ORDER}

    audits = []
    slots_to_run = slots_filter if slots_filter else Z_ORDER
    for slot in slots_to_run:
        pin_xy = get_slot_pin(space_id, slot)
        for tier_idx in tiers:
            key = f"{slot}_t{tier_idx}"
            after_path = after_dir / f"{key}.png"
            out_prop = prop_dir / f"{key}.png"
            after_rgb = np.array(Image.open(after_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
            cut_img, placement, audit = extract_by_background_diff(sess, clean_s1_rgb, after_rgb, pin_xy=pin_xy, margin=64)
            if slot == "slot4" and (placement["w"] > 330 or placement["h"] > 280):
                scale = min(320.0 / placement["w"], 270.0 / placement["h"])
                new_w = max(1, int(round(placement["w"] * scale)))
                new_h = max(1, int(round(placement["h"] * scale)))
                cut_img = cut_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                px, py = pin_xy
                bot_y = min(CANVAS_H - 36, max(py + 25, placement["y0"] + placement["h"] - 20))
                new_x0 = max(895, min(CANVAS_W - new_w - 24, px - new_w // 2))
                new_y0 = max(0, bot_y - new_h)
                placement = {"x0": new_x0, "y0": new_y0, "w": new_w, "h": new_h}
            cut_img.save(out_prop, format="PNG", optimize=True)
            manifest["props"][key] = placement
            audits.append({"space": space_id, "prop": key, **audit})
            print(f"   [V7 EXTRACT] {space_id}/{key} -> x0={placement['x0']}, y0={placement['y0']}, {placement['w']}x{placement['h']} clip={audit['border_clip_run']} wf={audit['white_fringe_ratio']}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for stage in tiers:
        bg = Image.open(bg_dir / f"{prefix}_s{stage}.png").convert("RGBA").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS)
        for slot in Z_ORDER:
            k = f"{slot}_t{stage}"
            p_path = prop_dir / f"{k}.png"
            if p_path.exists() and k in manifest["props"]:
                p_img = Image.open(p_path).convert("RGBA")
                pos = manifest["props"][k]
                bg.alpha_composite(p_img, (pos["x0"], pos["y0"]))
        preview_out = space_dir / f"preview_v4_s{stage}_t{stage}.png"
        bg.save(preview_out)
        print(f"[V7 PREVIEW] {preview_out}")

    return audits


def get_lane_pins(space_id: str) -> dict[str, tuple[int, int]]:
    if space_id in SPACE_LANE_PINS:
        return SPACE_LANE_PINS[space_id]
    return {s: get_slot_pin(space_id, s) for s in Z_ORDER}


def paint_tier_4pins(
    s1_rgb: np.ndarray,
    space_id: str,
    out_path: Path,
) -> dict[str, tuple[int, int]]:
    """Paint 4 small (r=10px) color-coded floor lane pins on s1.png."""
    lane_pins = get_lane_pins(space_id)
    guided = s1_rgb.copy()
    for slot, (px, py) in lane_pins.items():
        rgb_col, _ = PIN_COLORS_RGB[slot]
        cv2.circle(guided, (px, py), 10, rgb_col, thickness=-1)
        cv2.circle(guided, (px, py), 10, (255, 255, 255), thickness=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(guided, mode="RGB").save(out_path, format="PNG")
    return lane_pins


def _check_pin_residual(after_rgb: np.ndarray, px: int, py: int, rgb_col: tuple[int, int, int]) -> float:
    x0, y0 = max(0, px - 14), max(0, py - 14)
    x1, y1 = min(CANVAS_W, px + 15), min(CANVAS_H, py + 15)
    patch = after_rgb[y0:y1, x0:x1].astype(np.int16)
    dist = np.abs(patch[:, :, 0] - rgb_col[0]) + np.abs(patch[:, :, 1] - rgb_col[1]) + np.abs(patch[:, :, 2] - rgb_col[2])
    return float(np.mean(dist < 55))


def _analyze_4lane_islands(
    clean_s1_rgb: np.ndarray,
    after_rgb: np.ndarray,
    lane_pins: dict[str, tuple[int, int]],
) -> tuple[dict[str, int], set[str], np.ndarray]:
    diff = np.linalg.norm(after_rgb.astype(np.float32) - clean_s1_rgb.astype(np.float32), axis=2) > 30.0
    diff_clean = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1) > 0

    ordered = sorted(lane_pins.keys(), key=lambda s: lane_pins[s][0])
    mids = [0.5 * (lane_pins[ordered[k]][0] + lane_pins[ordered[k + 1]][0]) for k in range(len(ordered) - 1)]
    bounds = [0.0, *mids, float(CANVAS_W)]
    lane_ranges = {ordered[k]: (bounds[k], bounds[k + 1]) for k in range(len(ordered))}

    n, lbls, stats, centroids = cv2.connectedComponentsWithStats(diff_clean.astype(np.uint8), 8)
    slot_pixels = {s: 0 for s in lane_pins}
    merged_slots: set[str] = set()

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 250:
            continue
        cx = float(centroids[i][0])
        assigned = ordered[0]
        for s in ordered:
            if lane_ranges[s][0] <= cx < lane_ranges[s][1]:
                assigned = s
                break
        slot_pixels[assigned] += area

        # Only flag as merged if a single connected component covers >= 1500px near TWO different pins
        c_mask = lbls == i
        xs = np.where(c_mask)[1]
        pin_hits = []
        for s, (px, _) in lane_pins.items():
            near_pin = int(np.sum((xs >= px - 85) & (xs <= px + 85)))
            if near_pin >= 1500:
                pin_hits.append(s)
        if len(pin_hits) >= 2:
            merged_slots.update(pin_hits)

    return slot_pixels, merged_slots, diff_clean


def get_lane_bounds_x(space_id: str) -> dict[str, tuple[int, int]]:
    if space_id == "Mansion":
        return {
            "slot3": (16, 436),
            "slot1": (446, 662),
            "slot2": (672, 900),
            "slot4": (910, 1264),
        }
    lane_pins = get_lane_pins(space_id)
    ordered = sorted(lane_pins.keys(), key=lambda s: lane_pins[s][0])
    bounds: dict[str, tuple[int, int]] = {}
    for idx, s in enumerate(ordered):
        px = lane_pins[s][0]
        lx0 = 16 if idx == 0 else int(0.5 * (lane_pins[ordered[idx - 1]][0] + px)) + 6
        lx1 = CANVAS_W - 16 if idx == len(ordered) - 1 else int(0.5 * (px + lane_pins[ordered[idx + 1]][0])) - 6
        bounds[s] = (lx0, lx1)
    return bounds


def generate_single_slot_fallback_v8(
    client: LocalComfyImageClient,
    space_id: str,
    slot: str,
    tier_idx: int,
    clean_s1_rgb: np.ndarray,
    guide_path: Path,
    out_path: Path,
    max_attempts: int = 3,
) -> None:
    """Lane-confined sub-window fallback so a repaired slot physically cannot drift into adjacent lanes."""
    lane_pins = get_lane_pins(space_id)
    lane_bounds = get_lane_bounds_x(space_id)
    px, py = lane_pins[slot]
    lane_x0, lane_x1 = lane_bounds[slot]
    rgb_col, col_label = PIN_COLORS_RGB[slot]
    item_desc = SPACE_SPECS[space_id]["props"][slot][tier_idx - 1]

    lane_w = lane_x1 - lane_x0
    sw = max(352, min(512, ((lane_w + 48 + 15) // 16) * 16))
    sh = 480
    wx0 = max(0, min(CANVAS_W - sw, (((lane_x0 + lane_x1) // 2 - sw // 2) // 16) * 16))
    wx1 = wx0 + sw
    wy0 = max(0, min(CANVAS_H - sh, ((py - 350) // 16) * 16))
    wy1 = wy0 + sh

    px_sub = max(28, min(sw - 28, px - wx0))
    py_sub = max(28, min(sh - 28, py - wy0))

    sub_s1 = clean_s1_rgb[wy0:wy1, wx0:wx1].copy()
    guided = sub_s1.copy()
    cv2.circle(guided, (px_sub, py_sub), 8, rgb_col, thickness=-1)
    cv2.circle(guided, (px_sub, py_sub), 8, (255, 255, 255), thickness=1)
    guide_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(guided, mode="RGB").save(guide_path, format="PNG")

    max_w = max(160, lane_w - 24)
    prompt = (
        f"Edit this {sw}x{sh} room crop: completely remove the small {col_label} floor pin, "
        f"and draw ONLY a single compact {item_desc} (width <= {max_w}px, centered on that pinned floor spot, "
        f"with wide empty floor margin around all 4 edges so nothing touches the left or right borders). "
        f"Use {EDIT_COMIC_LOCK}. Keep all walls, background stairs, carpet, and surrounding floor 100% identical."
    )

    border_mask = np.zeros((sh, sw), dtype=bool)
    border_mask[:18, :] = True
    border_mask[-18:, :] = True
    border_mask[:, :18] = True
    border_mask[:, -18:] = True

    ix0 = max(0, lane_x0 - wx0)
    ix1 = min(sw, lane_x1 - wx0)
    best_score = -1e9
    best_sub: np.ndarray | None = None
    tmp_path = out_path.with_suffix(".fb.tmp.png")

    for attempt in range(1, max_attempts + 1):
        seed = random.randint(1, 2**31 - 1)
        print(f"   [V8 SUB-FALLBACK {sw}x{sh}] {space_id}/{slot}_t{tier_idx} lane=[{lane_x0},{lane_x1}] wx=[{wx0},{wx1}] attempt={attempt}/{max_attempts}...")
        run_kontext_edit(
            client,
            prompt=prompt,
            reference_image=guide_path,
            output_path=tmp_path,
            width=sw,
            height=sh,
            steps=22,
            guidance=2.6,
            seed=seed,
            lora_name=None,
        )
        sub_after = np.array(Image.open(tmp_path).convert("RGB").resize((sw, sh), Image.Resampling.LANCZOS))
        ext_mad = float(np.mean(np.abs(sub_after[border_mask].astype(np.float32) - sub_s1[border_mask].astype(np.float32))))
        diff = np.linalg.norm(sub_after.astype(np.float32) - sub_s1.astype(np.float32), axis=2) > 32.0
        changed_total = int(np.sum(diff))
        changed_in = int(np.sum(diff[:, ix0:ix1]))
        occ = float(changed_in) / max(1, changed_total)

        clip_diff = np.linalg.norm(sub_after.astype(np.float32) - sub_s1.astype(np.float32), axis=2) > 42.0
        border_touch = max(
            int(clip_diff[2:7, :].sum()),
            int(clip_diff[-7:-2, :].sum()),
            int(clip_diff[:, 2:7].sum()),
            int(clip_diff[:, -7:-2].sum()),
        )
        pin_res = _check_pin_residual(sub_after, px_sub, py_sub, rgb_col)
        ok = (ext_mad <= 18.0) and (changed_in >= 1200) and (occ >= 0.82) and (border_touch <= 8) and (pin_res < 0.05)
        score = occ - ext_mad * 0.04 - border_touch * 0.015 - pin_res * 10.0
        print(
            f"   [V8 FB GATE] ext_mad={ext_mad:.1f}, in_px={changed_in}, occ={occ:.2f}, clip={border_touch}, pin={pin_res:.3f} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            full_after = clean_s1_rgb.copy()
            full_after[wy0:wy1, wx0:wx1] = sub_after
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(full_after, mode="RGB").save(out_path, format="PNG")
            tmp_path.unlink(missing_ok=True)
            return
        if score > best_score:
            best_score = score
            best_sub = sub_after.copy()
        tmp_path.unlink(missing_ok=True)

    if best_sub is not None:
        print(f"   [WARN] Keeping best sub-fallback for {out_path.name} (score={best_score:.3f})")
        full_after = clean_s1_rgb.copy()
        full_after[wy0:wy1, wx0:wx1] = best_sub
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(full_after, mode="RGB").save(out_path, format="PNG")


def generate_tier_scene_v8(
    client: LocalComfyImageClient,
    space_id: str,
    tier_idx: int,
    clean_s1_rgb: np.ndarray,
    guide_path: Path,
    out_path: Path,
    max_attempts: int = 3,
) -> dict[str, tuple[int, int]]:
    """Generate all 4 props of Tier t simultaneously in one 1280x720 room scene."""
    lane_pins = paint_tier_4pins(clean_s1_rgb, space_id, guide_path)
    ordered = sorted(lane_pins.keys(), key=lambda s: lane_pins[s][0])
    lane_names = ["far-left foreground", "mid-left midground", "mid-right midground", "far-right foreground"]

    placements_desc = []
    for slot, lane_desc in zip(ordered, lane_names):
        _, col_label = PIN_COLORS_RGB[slot]
        item_desc = SPACE_SPECS[space_id]["props"][slot][tier_idx - 1]
        placements_desc.append(f"at the {col_label} {lane_desc} pin draw {item_desc}")

    prompt = (
        "Edit this 1280x720 room illustration: completely remove all 4 small colored floor pins and draw all 4 items "
        "together in the room at their pinned floor spots, separated by wide open floor space with ZERO overlap between items: "
        + "; ".join(placements_desc)
        + f". Keep every item at realistic relative room scale with natural subtle comic floor contact shadows underneath, "
        f"drawn in {EDIT_COMIC_LOCK}. Keep all walls, ceiling, windows, carpet, and background architecture 100% identical."
    )

    ext_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=bool)
    ext_mask[:220, :] = True
    lab_s1 = cv2.cvtColor(clean_s1_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)

    best_score = -1e9
    best_rgb: np.ndarray | None = None
    best_missing_or_merged: set[str] = set()
    tmp_path = out_path.with_suffix(".v8.tmp.png")

    for attempt in range(1, max_attempts + 1):
        seed = random.randint(1, 2**31 - 1)
        print(f"   [V8 TIER SCENE 1280x720] {space_id}/tier_{tier_idx} (attempt {attempt}/{max_attempts}, seed={seed})...")
        run_kontext_edit(
            client,
            prompt=prompt,
            reference_image=guide_path,
            output_path=tmp_path,
            width=CANVAS_W,
            height=CANVAS_H,
            steps=22,
            guidance=2.8,
            seed=seed,
            lora_name=None,
        )
        after_rgb = np.array(Image.open(tmp_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        cam_ok, dx, dy, resp = check_camera_lock(clean_s1_rgb, after_rgb, zone=(60, 240, 1220, 700), min_resp=0.60)
        align_ok = cam_ok and (abs(dx) <= 1.5) and (abs(dy) <= 1.5)

        lab_aft = cv2.cvtColor(after_rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
        ext_dl = abs(float(np.mean(lab_aft[ext_mask, 0]) - np.mean(lab_s1[ext_mask, 0])))
        light_ok = ext_dl <= 4.5

        pin_max = max(_check_pin_residual(after_rgb, px, py, PIN_COLORS_RGB[s][0]) for s, (px, py) in lane_pins.items())
        pins_ok = pin_max < 0.08

        slot_pixels, merged_slots, diff_clean = _analyze_4lane_islands(clean_s1_rgb, after_rgb, lane_pins)
        missing_slots = {s for s, cnt in slot_pixels.items() if cnt < 1200}
        islands_ok = (len(missing_slots) == 0) and (len(merged_slots) == 0)

        prop_ink = measure_prop_comic_ink_ratio(after_rgb, diff_clean)
        comic_ok = prop_ink >= 0.50

        ok = align_ok and light_ok and pins_ok and islands_ok and comic_ok
        score = (
            (1.0 if align_ok else -2.0)
            + (0.5 if light_ok else -ext_dl * 0.1)
            + prop_ink
            - len(missing_slots) * 1.5
            - len(merged_slots) * 1.0
            - pin_max * 5.0
        )
        print(
            f"   [V8 GATE] dx={dx:.2f}, dy={dy:.2f}, ext_dL={ext_dl:.1f}, ink={prop_ink:.2f}, "
            f"pin_res={pin_max:.3f}, px={slot_pixels}, merged={sorted(merged_slots)} -> {'PASS' if ok else 'RETRY'}"
        )
        if ok:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(after_rgb, mode="RGB").save(out_path, format="PNG")
            tmp_path.unlink(missing_ok=True)
            return lane_pins

        if score > best_score:
            best_score = score
            best_rgb = after_rgb.copy()
            best_missing_or_merged = missing_slots | merged_slots
        tmp_path.unlink(missing_ok=True)

    if best_rgb is not None:
        print(f"   [WARN] Keeping best v8 tier scene for {out_path.name} (score={best_score:.3f}, repair={sorted(best_missing_or_merged)})")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(best_rgb, mode="RGB").save(out_path, format="PNG")
        for s in sorted(best_missing_or_merged):
            fb_guide = guide_path.parent / f"tier_{tier_idx}_{s}_fb_pin.png"
            fb_out = out_path.parent / f"tier_{tier_idx}_{s}_fallback.png"
            generate_single_slot_fallback_v8(client, space_id, s, tier_idx, clean_s1_rgb, fb_guide, fb_out, max_attempts=2)
    return lane_pins


def run_v8_gen(
    client: LocalComfyImageClient,
    space_id: str,
    tiers: list[int],
    force: bool = False,
) -> None:
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    bg_dir = space_dir / "backgrounds"
    guide_dir = space_dir / "guides_v8"
    after_dir = space_dir / "after_raw_v8"
    guide_dir.mkdir(parents=True, exist_ok=True)
    after_dir.mkdir(parents=True, exist_ok=True)

    s1_path = bg_dir / f"{prefix}_s1.png"
    if not s1_path.exists():
        raise FileNotFoundError(f"Missing s1 background: {s1_path}")
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))

    for tier_idx in tiers:
        guide_path = guide_dir / f"tier_{tier_idx}_4pins.png"
        after_path = after_dir / f"tier_{tier_idx}.png"
        if force or not after_path.exists():
            print(f"[V8 GEN] {space_id}/tier_{tier_idx} (4 props simultaneously)")
            generate_tier_scene_v8(client, space_id, tier_idx, clean_s1_rgb, guide_path, after_path, max_attempts=3)
        else:
            print(f"[V8 GEN SKIP] {after_path} exists")


def run_v8_extract(
    sess,
    space_id: str,
    tiers: list[int],
) -> list[dict]:
    spec = SPACE_SPECS[space_id]
    prefix = spec["prefix"]
    space_dir = OUT_ROOT / space_id
    bg_dir = space_dir / "backgrounds"
    after_dir = space_dir / "after_raw_v8"
    prop_dir = space_dir / "props_inroom"
    prop_dir.mkdir(parents=True, exist_ok=True)

    s1_path = bg_dir / f"{prefix}_s1.png"
    clean_s1_rgb = np.array(Image.open(s1_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
    lane_pins = get_lane_pins(space_id)

    manifest_path = space_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "canvas_w": CANVAS_W,
        "canvas_h": CANVAS_H,
        "z_order": Z_ORDER,
        "props": {},
    }
    manifest["pipeline_version"] = "v8"
    manifest["slot_pins"] = lane_pins

    audits = []
    for tier_idx in tiers:
        after_path = after_dir / f"tier_{tier_idx}.png"
        after_rgb = np.array(Image.open(after_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
        extracted = extract_tier_scene_4props(sess, clean_s1_rgb, after_rgb, lane_pins, pad=48)

        for slot in Z_ORDER:
            key = f"{slot}_t{tier_idx}"
            fb_path = after_dir / f"tier_{tier_idx}_{slot}_fallback.png"
            if fb_path.exists():
                fb_rgb = np.array(Image.open(fb_path).convert("RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.LANCZOS))
                cut_img, placement, audit = extract_by_background_diff(sess, clean_s1_rgb, fb_rgb, pin_xy=lane_pins[slot], margin=64)
            else:
                cut_img, placement, audit = extracted[slot]

            lx0, lx1 = get_lane_bounds_x(space_id)[slot]
            if placement["w"] <= (lx1 - lx0):
                if placement["x0"] < lx0:
                    placement["x0"] = lx0
                elif placement["x0"] + placement["w"] > lx1:
                    placement["x0"] = lx1 - placement["w"]
            out_prop = prop_dir / f"{key}.png"
            cut_img.save(out_prop, format="PNG", optimize=True)
            manifest["props"][key] = placement
            audits.append({"space": space_id, "prop": key, **audit})
            print(
                f"   [V8 EXTRACT] {space_id}/{key} -> x0={placement['x0']}, y0={placement['y0']}, "
                f"{placement['w']}x{placement['h']} clip={audit['border_clip_run']} wf={audit['white_fringe_ratio']}"
            )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rebuild_space_previews_and_sheet(space_dir, bg_dir, prop_dir, prefix, manifest)
    print(f"[DONE V8] {space_id} -> {space_dir}")
    return audits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spaces", nargs="+", type=str, help="One or more space ids")
    parser.add_argument("--space", type=str, help="Single space id")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--keep-backgrounds", action="store_true", help="Reuse existing s1..s4 backgrounds cleanly")
    parser.add_argument("--backgrounds-only", action="store_true", help="Generate and stop after s1..s4 backgrounds")
    parser.add_argument("--s1-only", action="store_true", help="Generate only s1.png (FLUX.1-dev) to batch without model swaps")
    parser.add_argument("--pilot-tier1", action="store_true", help="Generate only Tier 1 props (4 props) for quick visual check")
    parser.add_argument("--slots", nargs="+", type=str, help="Optional subset of slots e.g. --slots slot1")
    parser.add_argument("--fix-cutouts", action="store_true", help="Selectively regen border-clipped raw props in 640x480 and re-extract all with BiRefNet+Superposition")
    parser.add_argument("--reextract-only", action="store_true", help="Re-extract existing after_raw props with BiRefNet+Superposition (no ComfyUI required)")
    parser.add_argument("--include-underbridge", action="store_true", help="Also re-extract UnderBridge in under_bridge_v4")
    parser.add_argument("--force", action="store_true", help="Force clean regeneration even if v5 initialized")
    parser.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3, 4], help="Tiers to run (e.g. --tiers 4)")
    parser.add_argument("--v7-gen-only", action="store_true", help="Run v7 full-room 1280x720 generation only (ComfyUI)")
    parser.add_argument("--v7-extract-only", action="store_true", help="Run v7 background-diff BiRefNet extraction only")
    parser.add_argument("--v8-gen", action="store_true", help="Run v8 simultaneous 4-prop Tier scene generation (ComfyUI)")
    parser.add_argument("--v8-extract", action="store_true", help="Run v8 4-island shadow-aware BiRefNet extraction")
    parser.add_argument("--regen-backgrounds", action="store_true", help="Regenerate s1..s4 backgrounds before v7 generation")
    args = parser.parse_args()

    if args.spaces:
        targets = args.spaces
    elif args.space:
        targets = [args.space]
    elif args.all:
        targets = list(SPACE_SPECS.keys())
    else:
        raise ValueError("Specify --spaces, --space, or --all")

    for sid in targets:
        if sid not in SPACE_SPECS:
            raise ValueError(f"Unknown space id: {sid}")

    if args.v8_gen:
        client = LocalComfyImageClient()
        if not client.is_alive():
            raise RuntimeError("ComfyUI is not running on 127.0.0.1:8188")
        for sid in targets:
            if args.regen_backgrounds:
                run_space(client, sid, keep_backgrounds=False, force=True, backgrounds_only=True)
            run_v8_gen(client, sid, tiers=args.tiers, force=args.force)
        client.free_vram()
        return 0

    if args.v8_extract:
        sess = load_birefnet_session()
        all_audits = []
        for sid in targets:
            all_audits.extend(run_v8_extract(sess, sid, tiers=args.tiers))
        unload_birefnet()
        bad_clip = [a for a in all_audits if a["border_clip_run"] > 4]
        bad_wf = [a for a in all_audits if a["white_fringe_ratio"] >= 0.01]
        print(f"\n[V8 AUDIT] total={len(all_audits)} | border_clipped(>4px)={len(bad_clip)} | white_fringe(>=0.01)={len(bad_wf)}")
        for b in bad_clip + bad_wf:
            print("  ISSUE:", b)
        return 0

    if args.v7_gen_only:
        client = LocalComfyImageClient()
        if not client.is_alive():
            raise RuntimeError("ComfyUI is not running on 127.0.0.1:8188")
        for sid in targets:
            if args.regen_backgrounds:
                run_space(client, sid, keep_backgrounds=False, force=True, backgrounds_only=True)
            run_v7_gen(client, sid, tiers=args.tiers, slots_filter=args.slots, force=args.force)
        client.free_vram()
        return 0

    if args.v7_extract_only:
        sess = load_birefnet_session()
        all_audits = []
        for sid in targets:
            all_audits.extend(run_v7_extract(sess, sid, tiers=args.tiers, slots_filter=args.slots))
        unload_birefnet()
        bad_clip = [a for a in all_audits if a["border_clip_run"] > 8]
        print(f"\n[V7 AUDIT] total={len(all_audits)} | border_clipped(>8px)={len(bad_clip)}")
        for b in bad_clip:
            print("  CLIP:", b)
        return 0

    if args.fix_cutouts:
        client = LocalComfyImageClient()
        if not client.is_alive():
            raise RuntimeError("ComfyUI is not running on 127.0.0.1:8188")
        for sid in targets:
            run_space_regen_clipped(client, sid, slots_filter=args.slots)
        client.free_vram()

    if args.fix_cutouts or args.reextract_only:
        sess = load_birefnet_session()
        all_audits = []
        if args.include_underbridge:
            all_audits.extend(reextract_under_bridge_v6(sess))
        for sid in targets:
            all_audits.extend(reextract_space_birefnet(sess, OUT_ROOT / sid, sid, SPACE_SPECS[sid]["prefix"], slots_filter=args.slots))
        unload_birefnet()
        bad_clip = [a for a in all_audits if a["border_clip_run"] > 8]
        print(f"\n[V6 AUDIT] total={len(all_audits)} | border_clipped(>8px)={len(bad_clip)}")
        for b in bad_clip:
            print("  CLIP:", b)
        return 0

    client = LocalComfyImageClient()
    if not client.is_alive():
        raise RuntimeError("ComfyUI is not running on 127.0.0.1:8188")

    for sid in targets:
        run_space(
            client,
            sid,
            keep_backgrounds=args.keep_backgrounds,
            force=args.force,
            backgrounds_only=args.backgrounds_only,
            s1_only=args.s1_only,
            pilot_tier1=args.pilot_tier1,
            slots_filter=args.slots,
        )

    client.free_vram()
    print("\nALL REQUESTED V5 SPACES COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

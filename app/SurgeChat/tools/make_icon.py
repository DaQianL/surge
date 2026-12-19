"""Draw the 涌澜之心 / SurgeMind icon from scratch and export SVG / PNG / ICO.

Theme: quiet midnight-ocean rounded square, one calm luminous wave ribbon
(teal -> azure -> indigo), a thinner echo wave behind it, and a small warm
pearl-light above the crest.  Minimal, no text, no stock assets; every shape
below is generated from geometry + colour constants.

Run with a Python that has Pillow + numpy:
    C:\\Users\\Lenovo\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe tools\\make_icon.py

Outputs (into ../assets):
    icon_wave.svg         readable vector source (same geometry / palette)
    icon_wave_512.png     raster master (RGBA, 512 x 512, supersampled)
    icon_wave_256.png, icon_wave_128.png, icon_wave_64.png, icon_wave_32.png, icon_wave_16.png
    icon_wave.ico         multi-size Windows icon (16/24/32/48/64/128/256)
    icon_wave_preview.png QA contact sheet (enlarged small sizes)
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter
import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
ASSETS = APP_ROOT / "assets"

SIZE = 512
SS = 3
S = SIZE * SS
PLATE_R = 0.225 * SIZE

# colour palette (RGB)
BG_TOP = np.array([5, 19, 34], dtype=np.float32)       # #051322
BG_MID = np.array([7, 31, 50], dtype=np.float32)       # #071F32
BG_BOT = np.array([10, 46, 68], dtype=np.float32)      # #0A2E44
GLOW = np.array([32, 151, 176], dtype=np.float32)      # deep teal halo
WAVE_STOPS = [
    (0.00, np.array([125, 255, 236], dtype=np.float32)),  # #7DFFEC
    (0.42, np.array([52, 209, 255], dtype=np.float32)),   # #34D1FF
    (0.72, np.array([74, 164, 255], dtype=np.float32)),   # #4AA4FF
    (1.00, np.array([104, 124, 255], dtype=np.float32)),  # #687CFF
]
ECHO_STOPS = [
    (0.00, np.array([113, 152, 255], dtype=np.float32)),
    (1.00, np.array([146, 118, 255], dtype=np.float32)),
]
PEARL = np.array([255, 238, 205], dtype=np.float32)     # warm pearl
PEARL_GLOW = np.array([255, 198, 120], dtype=np.float32)


def _stop_color(stops, t):
    t = max(0.0, min(1.0, float(t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return c0 * (1 - u) + c1 * u
    return stops[-1][1]


def wave_y(t, base, amp, phase=0.0, freq=1.15, wobble=0.0):
    """Smooth wave centre in design coordinates (0..512)."""
    return base + amp * math.sin(2 * math.pi * freq * t + phase) + wobble * math.sin(2 * math.pi * 2.3 * t + 0.8)


def main_wave_points(n=420):
    pts = []
    for i in range(n):
        t = i / (n - 1)
        x = 0.115 + 0.77 * t
        y = wave_y(t, base=0.585, amp=0.086, phase=-0.35, freq=1.10, wobble=0.012)
        pts.append((x, y))
    return pts


def echo_wave_points(n=360):
    pts = []
    for i in range(n):
        t = i / (n - 1)
        x = 0.150 + 0.70 * t
        y = wave_y(t, base=0.720, amp=0.058, phase=2.15, freq=0.95, wobble=0.010)
        pts.append((x, y))
    return pts


def _ribbon_mask(points, base_half_px, taper=0.42):
    """Union of circles along the centre line -> tapered ribbon (white on black)."""
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    n = len(points)
    for i, (x, y) in enumerate(points):
        t = i / (n - 1)
        env = math.sin(math.pi * t) ** 0.55
        r = base_half_px * (1.0 - taper + taper * env)
        cx, cy = x * S, y * S
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    return im


def _mask_to_rgba(mask, stops, alpha=255):
    arr = np.asarray(mask, dtype=np.uint8).copy()
    if alpha < 255:
        arr = (arr.astype(np.float32) * (alpha / 255.0)).astype(np.uint8)
    xs = np.linspace(0.0, 1.0, S, dtype=np.float32)
    rgb = np.stack([_stop_color(stops, x) for x in xs], axis=0)  # (S,3)
    rgb_full = np.broadcast_to(rgb[None, :, :], (S, S, 3)).astype(np.uint8)
    rgba = np.dstack([rgb_full, arr])
    return Image.fromarray(rgba, "RGBA")


def _glow(mask, color, radius_px, strength):
    blur = mask.filter(ImageFilter.GaussianBlur(radius=radius_px))
    b = np.asarray(blur, dtype=np.float32) / 255.0 * strength
    b = np.clip(b, 0.0, 1.0)
    rgba = np.zeros((S, S, 4), dtype=np.uint8)
    rgba[..., 0] = int(color[0]); rgba[..., 1] = int(color[1]); rgba[..., 2] = int(color[2])
    rgba[..., 3] = (b * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def build_raster():
    # ---------- background gradient + soft teal halo
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S
    top_to_bot = np.clip(yy * 1.10 - 0.05, 0.0, 1.0)
    bg = np.where(top_to_bot[..., None] < 0.5,
                  BG_TOP + (BG_MID - BG_TOP) * (top_to_bot[..., None] * 2),
                  BG_MID + (BG_BOT - BG_MID) * ((top_to_bot[..., None] - 0.5) * 2))
    # subtle diagonal lift (top-left deeper, bottom-right airier)
    diag = np.clip((xx * 0.35 + yy * 0.65), 0, 1)
    bg = bg + (BG_BOT - BG_MID) * (diag[..., None] * 0.18)
    # radial halo around the wave
    dist2 = (xx - 0.50) ** 2 + (yy - 0.62) ** 2
    halo = np.exp(-dist2 / (2 * 0.36 ** 2)) * 0.55
    bg = bg + (GLOW - bg) * halo[..., None] * 0.55
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    plate = Image.fromarray(np.dstack([bg, np.full((S, S), 255, dtype=np.uint8)]), "RGBA")

    # ---------- subtle inner edge highlight
    edge = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ed = ImageDraw.Draw(edge)
    inset = 0.013 * S
    ed.rounded_rectangle((inset, inset, S - inset, S - inset), radius=PLATE_R * SS - inset * 0.5,
                         outline=(150, 236, 255, 30), width=max(2, int(0.004 * S)))
    plate = Image.alpha_composite(plate, edge)

    # ---------- echo wave (behind)
    ep = echo_wave_points()
    em = _ribbon_mask(ep, base_half_px=0.0135 * S, taper=0.55)
    plate = Image.alpha_composite(plate, _glow(em, (88, 130, 255), 0.050 * S, 0.42))
    plate = Image.alpha_composite(plate, _mask_to_rgba(em, ECHO_STOPS, alpha=195))

    # ---------- main wave ribbon
    mp = main_wave_points()
    mm = _ribbon_mask(mp, base_half_px=0.041 * S, taper=0.42)
    plate = Image.alpha_composite(plate, _glow(mm, (48, 205, 255), 0.070 * S, 0.50))
    plate = Image.alpha_composite(plate, _mask_to_rgba(mm, WAVE_STOPS, alpha=255))

    # bright inner core line (very thin, gives the ribbon a living highlight)
    core = _ribbon_mask([(x + 0.004, y - 0.014) for x, y in mp], base_half_px=0.0075 * S, taper=0.75)
    core_rgba = _mask_to_rgba(core, [(0.0, np.array([232, 255, 252])), (1.0, np.array([188, 226, 255]))], alpha=145)
    plate = Image.alpha_composite(plate, core_rgba)

    # ---------- warm pearl above the crest
    px, py, pr = 0.685 * S, 0.300 * S, 0.030 * S
    pearl_glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pearl_glow)
    pd.ellipse((px - pr * 2.1, py - pr * 2.1, px + pr * 2.1, py + pr * 2.1),
               fill=(int(PEARL_GLOW[0]), int(PEARL_GLOW[1]), int(PEARL_GLOW[2]), 135))
    pearl_glow = pearl_glow.filter(ImageFilter.GaussianBlur(radius=0.036 * S))
    plate = Image.alpha_composite(plate, pearl_glow)
    pearl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pd2 = ImageDraw.Draw(pearl)
    pd2.ellipse((px - pr, py - pr, px + pr, py + pr), fill=(int(PEARL[0]), int(PEARL[1]), int(PEARL[2]), 255))
    pd2.ellipse((px - pr * 0.50, py - pr * 0.55, px - pr * 0.05, py - pr * 0.15),
                fill=(255, 255, 250, 210))
    plate = Image.alpha_composite(plate, pearl)

    # tiny secondary sparkle far upper-left for balance (very subtle)
    sp = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sp)
    sx, sy, sr = 0.285 * S, 0.275 * S, 0.009 * S
    sd.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(196, 248, 255, 165))
    sp = sp.filter(ImageFilter.GaussianBlur(radius=0.004 * S))
    plate = Image.alpha_composite(plate, sp)

    # ---------- rounded-square mask
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, S - 1, S - 1), radius=PLATE_R * SS, fill=255)
    plate.putalpha(mask)
    return plate


def _svg_path(points, base_half, taper=0.42):
    """Filled ribbon polygon path in 512 viewBox units."""
    n = len(points)
    top, bot = [], []
    for i, (x, y) in enumerate(points):
        t = i / (n - 1)
        env = math.sin(math.pi * t) ** 0.55
        r = base_half * (1.0 - taper + taper * env)
        # normal is roughly vertical; good enough for these gentle slopes
        top.append((x * 512, y * 512 - r * 512))
        bot.append((x * 512, y * 512 + r * 512))
    pts = top + bot[::-1]
    d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"
    return d


def build_svg():
    main_d = _svg_path(main_wave_points(160), base_half=0.041, taper=0.42)
    echo_d = _svg_path(echo_wave_points(140), base_half=0.0135, taper=0.55)
    core_d = _svg_path([(x + 0.004, y - 0.014) for x, y in main_wave_points(160)], base_half=0.0075, taper=0.75)
    return f'''<!-- 涌澜之心 / SurgeMind icon - generated by tools/make_icon.py (no stock assets). -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="涌澜之心 SurgeMind">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0.3" y2="1">
      <stop offset="0" stop-color="#051322"/>
      <stop offset="0.5" stop-color="#071F32"/>
      <stop offset="1" stop-color="#0A2E44"/>
    </linearGradient>
    <radialGradient id="halo" cx="0.5" cy="0.62" r="0.52">
      <stop offset="0" stop-color="#2097B0" stop-opacity="0.55"/>
      <stop offset="0.55" stop-color="#0A5A70" stop-opacity="0.22"/>
      <stop offset="1" stop-color="#0A2E44" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="wave" x1="0.10" y1="0" x2="0.90" y2="0">
      <stop offset="0" stop-color="#7DFFEC"/>
      <stop offset="0.42" stop-color="#34D1FF"/>
      <stop offset="0.72" stop-color="#4AA4FF"/>
      <stop offset="1" stop-color="#687CFF"/>
    </linearGradient>
    <linearGradient id="echo" x1="0.12" y1="0" x2="0.88" y2="0">
      <stop offset="0" stop-color="#7198FF"/>
      <stop offset="1" stop-color="#9276FF"/>
    </linearGradient>
    <linearGradient id="core" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#E8FFFC"/>
      <stop offset="1" stop-color="#BCE2FF"/>
    </linearGradient>
    <radialGradient id="pearl" cx="0.40" cy="0.36" r="0.7">
      <stop offset="0" stop-color="#FFFBE8"/>
      <stop offset="0.55" stop-color="#FFEECF"/>
      <stop offset="1" stop-color="#FFD796"/>
    </radialGradient>
    <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="11"/>
    </filter>
    <filter id="glowS" x="-60%" y="-60%" width="220%" height="220%">
      <feGaussianBlur stdDeviation="3.2"/>
    </filter>
    <clipPath id="plate"><rect x="0" y="0" width="512" height="512" rx="115.2"/></clipPath>
  </defs>
  <g clip-path="url(#plate)">
    <rect width="512" height="512" fill="url(#bg)"/>
    <rect width="512" height="512" fill="url(#halo)"/>
    <rect x="6.6" y="6.6" width="498.8" height="498.8" rx="110" fill="none" stroke="#96ECFF" stroke-opacity="0.12" stroke-width="2"/>
    <path d="{echo_d}" fill="url(#echo)" opacity="0.72" filter="url(#glowS)"/>
    <path d="{echo_d}" fill="url(#echo)" opacity="0.82"/>
    <path d="{main_d}" fill="#30CDFF" opacity="0.50" filter="url(#glow)"/>
    <path d="{main_d}" fill="url(#wave)"/>
    <path d="{core_d}" fill="url(#core)" opacity="0.60"/>
    <circle cx="350.7" cy="153.6" r="24" fill="#FFC678" opacity="0.45" filter="url(#glowS)"/>
    <circle cx="350.7" cy="153.6" r="15.4" fill="url(#pearl)"/>
    <circle cx="345.6" cy="148.7" r="3.6" fill="#FFFFFF" opacity="0.75"/>
    <circle cx="145.9" cy="140.8" r="4.2" fill="#C4F8FF" opacity="0.62" filter="url(#glowS)"/>
  </g>
</svg>
'''


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    big = build_raster()
    master = big.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    master.save(ASSETS / "icon_wave_512.png", "PNG", optimize=True)
    out = {"icon_wave_512.png": (512, 512)}
    for sz in (256, 128, 64, 32, 24, 16):
        im = big.resize((sz, sz), Image.Resampling.LANCZOS)
        im.save(ASSETS / f"icon_wave_{sz}.png", "PNG", optimize=True)
        out[f"icon_wave_{sz}.png"] = (sz, sz)
    ico_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    big.save(ASSETS / "icon_wave.ico", format="ICO", sizes=ico_sizes)
    out["icon_wave.ico"] = tuple(f"{w}x{h}" for w, h in ico_sizes)
    (ASSETS / "icon_wave.svg").write_text(build_svg(), encoding="utf-8")
    out["icon_wave.svg"] = "vector source (涌澜之心 / SurgeMind)"
    # QA contact sheet: 16/32/64/128 + 256 + 512 on dark/light halves
    sheet = Image.new("RGB", (1180, 360), (18, 23, 34))
    dr = ImageDraw.Draw(sheet)
    dr.rectangle((590, 0, 1180, 360), fill=(238, 241, 246))
    x = 26
    for sz in (16, 32, 64, 128, 256):
        im = master.resize((sz, sz), Image.Resampling.LANCZOS) if sz != 512 else master
        if sz == 256:
            sheet.paste(im, (x, 52), im)
            x += 266
        else:
            sheet.paste(im, (x, 180 - sz // 2), im)
            x += sz + 22
    # 512 and 256 on the light half
    big512 = master.resize((330, 330), Image.Resampling.LANCZOS)
    sheet.paste(big512, (614, 15), big512)
    small = master.resize((120, 120), Image.Resampling.LANCZOS)
    sheet.paste(small, (990, 120), small)
    sheet.save(ASSETS / "icon_wave_preview.png", "PNG", optimize=True)
    out["icon_wave_preview.png"] = "QA sheet"
    print("wrote icon assets:", ", ".join(out.keys()))


if __name__ == "__main__":
    main()

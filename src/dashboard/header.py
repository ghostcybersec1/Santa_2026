"""An original SVG winter landscape. All assets are local."""

from base64 import b64encode
from random import Random


def banner():
    rng = Random(26)

    def pine(x, y, h, color):
        layers = []
        for center, w in [(0, 0.15), (0.19, 0.205), (0.38, 0.255), (0.58, 0.31)]:
            layers.append(
                f'<path d="M0 {center*100} L{w*100} {(center+.42)*100} L{-w*100} {(center+.42)*100} Z"/>'
            )
        return (
            f'<g transform="translate({x} {y-h}) scale({h/100})" fill="{color}">'
            + "".join(layers)
            + "</g>"
        )

    flakes = "".join(
        f'<circle cx="{rng.randint(24,616)}" cy="{rng.randint(0,170)}" r="{rng.choice([0.7,1,1.4])}" fill="white" opacity="{rng.uniform(.25,.8):.2f}"/>'
        for _ in range(60)
    )
    trees = "".join(
        pine(x, 184 - (x - 210) * 0.07, rng.randint(17, 52), "#337765") for x in range(210, 664, 16)
    )
    near = "".join(
        pine(x, y, h, "#123f36")
        for x, y, h in [
            (149, 221, 48),
            (182, 222, 85),
            (225, 221, 60),
            (244, 220, 38),
            (477, 216, 78),
            (514, 221, 129),
            (566, 214, 157),
            (616, 218, 102),
        ]
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 220" preserveAspectRatio="xMaxYMax slice" aria-hidden="true">
    <defs><radialGradient id="glow"><stop stop-color="#fef3c2" stop-opacity=".24"/><stop offset="1" stop-color="#fef3c2" stop-opacity="0"/></radialGradient></defs>
    {flakes}<circle cx="465" cy="78" r="100" fill="url(#glow)"/><circle cx="465" cy="78" r="34" fill="#ffe2a2"/>
    <path d="M92 212L256 118L294 139L358 93L387 107L430 75L536 144L640 111V220Z" fill="#458979"/>
    <path d="M393 104L430 75L480 108L438 93L430 100L421 93L408 104Z" fill="#d2e6d6"/>
    <path d="M262 171L401 127L443 147L551 77L640 119V220H228Z" fill="#29685a"/>
    {trees}<path d="M54 220Q168 143 333 177T660 155V220Z" fill="#8cc2ae"/>
    <path d="M112 220Q258 171 343 190T642 149V220Z" fill="#d1e5ce"/>
    <path d="M0 221Q168 180 291 207Q380 229 570 184L655 192V226Z" fill="#123f36"/>
    {near}<g fill="#f4eac2"><path d="M315 33l2 8 8 2-8 2-2 8-2-8-8-2 8-2Z"/><path d="M562 7l2 7 7 2-7 2-2 7-2-7-7-2 7-2Z"/></g>
    </svg>"""
    payload = b64encode(svg.encode()).decode()
    return f"""<div class="hero"><div class="cut" style="background-image:url(data:image/svg+xml;base64,{payload});background-size:cover;background-position:right bottom"></div>
    <div class="brand"><span class="glint">✦</span>SANTA &nbsp; 2026</div>
    <div class="title">The Elf Calculator</div><div class="sub">Build the shortest arithmetic programs with 48 registers.</div></div>"""

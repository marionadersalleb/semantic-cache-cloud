"""Builds docs/architecture.drawio (AWS 2024 icon set, editable in draw.io / app.diagrams.net)
and docs/architecture.svg (a preview with the same layout) from one layout description.

usage: python docs/make_diagram.py      (then open the .drawio in app.diagrams.net -> File -> Export as -> PNG)
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).parent
W, H = 1500, 930

# ------------------------------------------------------------------ groups: id, label, x, y, w, h, kind
GROUPS = [
    ("cloud", "AWS Cloud (personal account)", 170, 20, 1310, 890, "cloud"),
    ("region", "Region eu-north-1 (Stockholm)", 195, 60, 1265, 830, "region"),
    ("vpc", "VPC semcache-vpc  10.20.0.0/16", 285, 105, 760, 760, "vpc"),
    ("aza", "Availability Zone a", 320, 145, 345, 700, "az"),
    ("azb", "Availability Zone b", 680, 145, 345, 700, "az"),
    ("puba", "Public subnet 10.20.1.0/24", 340, 185, 305, 205, "public"),
    ("pubb", "Public subnet 10.20.2.0/24", 700, 185, 305, 205, "public"),
    ("priva", "Private subnet 10.20.11.0/24", 340, 425, 305, 400, "private"),
    ("privb", "Private subnet 10.20.12.0/24", 700, 425, 305, 400, "private"),
    ("asg", "Auto Scaling group semcache-web-asg  (min 1 · desired 2 · max 4, target CPU 50 %)",
     355, 470, 635, 185, "asg"),
]

# ------------------------------------------------------------------ nodes: id, label, x, y, icon, colour
S = 56  # icon size
NODES = [
    ("users", "Users / demo page\n(browser, CloudShell)", 50, 255, "users", "#232F3E"),
    ("gemini", "Google Gemini API\ngemini-3.1-flash-lite", 40, 640, "external", "#4285F4"),
    ("igw", "Internet gateway", 257, 255, "internet_gateway", "#8C4FFF"),
    ("alb", "Application Load Balancer :80\n/health check · sticky sessions", 647, 255, "application_load_balancer", "#8C4FFF"),
    ("nat", "NAT gateway", 572, 300, "nat_gateway", "#8C4FFF"),
    ("web1", "EC2 c7i-flex.large\nFastAPI :8000 + FAISS", 465, 540, "instance2", "#ED7100"),
    ("web2", "EC2 c7i-flex.large\nFastAPI :8000 + FAISS", 825, 540, "instance2", "#ED7100"),
    ("worker", "Experiment EC2 m7i-flex.large\nrun_offline.py, stops itself", 465, 710, "instance2", "#ED7100"),
    ("s3", "S3 semcache-<acct>-<region>\nversioned · encrypted · private\ndata/ artifacts/ results/ logs/", 1105, 150, "s3", "#7AA116"),
    ("lambda", "Lambda semcache-summary\nresults.json -> summary.md", 1300, 150, "lambda", "#ED7100"),
    ("cw", "CloudWatch\ndashboard · logs /semcache\n2 alarms · custom metrics", 1300, 370, "cloudwatch_2", "#E7157B"),
    ("ssm", "Systems Manager\nSession Manager (no SSH)", 1105, 600, "systems_manager", "#E7157B"),
    ("iam", "IAM\ninstance role · Lambda role\none user per member", 1105, 760, "identity_and_access_management", "#DD344C"),
    ("cfn", "CloudFormation\nstacks semcache, semcache-team", 1300, 760, "cloudformation", "#E7157B"),
]
LABEL_TOP = {"alb", "igw"}
LABEL_LEFT = {"nat"}

# ------------------------------------------------------------------ edges: src, dst, label, dashed, waypoints, end point
EDGES = [
    ("users", "igw", "HTTP :80", False, [], None),
    ("igw", "alb", "", False, [], None),
    ("alb", "web1", ":8000", False, [(675, 410), (493, 410)], None),
    ("alb", "web2", ":8000", False, [(675, 410), (853, 410)], None),
    ("web1", "nat", "cache miss", False, [(600, 568)], None),
    ("nat", "igw", "", False, [(540, 350), (285, 350)], None),
    ("igw", "gemini", "LLM call (miss only)", False, [(250, 330), (250, 670)], None),
    ("worker", "s3", "all instances: data · models · results.json", False, [(1075, 738), (1075, 178)], None),
    ("s3", "lambda", "ObjectCreated", False, [], None),
    ("lambda", "cw", "metrics", False, [], None),
    ("web2", "cw", "logs · CacheHit · LatencyMs", False, [(1220, 568), (1220, 398)], None),
    ("ssm", "web2", "shell", True, [], (990, 628)),
    ("iam", "web2", "instance role (no keys)", True, [(960, 788)], (960, 655)),
    ("cfn", "iam", "builds everything", True, [], None),
]

GROUP_STYLE = {
    "cloud": "shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.group_aws_cloud_alt;strokeColor=#232F3E;fillColor=none;fontColor=#232F3E;",
    "region": "shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.group_region;strokeColor=#00A4A6;fillColor=none;fontColor=#147EBA;dashed=1;",
    "vpc": "shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.group_vpc2;strokeColor=#8C4FFF;fillColor=none;fontColor=#8C4FFF;",
    "az": "strokeColor=#147EBA;fillColor=none;fontColor=#147EBA;dashed=1;",
    "public": "shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.group_security_group;grStroke=0;strokeColor=#7AA116;fillColor=#F2F6E8;fontColor=#248814;",
    "private": "shape=mxgraph.aws4.group;grIcon=mxgraph.aws4.group_security_group;grStroke=0;strokeColor=#00A4A6;fillColor=#E6F6F7;fontColor=#147EBA;",
    "asg": "shape=mxgraph.aws4.groupCenter;grIcon=mxgraph.aws4.group_auto_scaling_group;grStroke=1;strokeColor=#D86613;fillColor=none;fontColor=#D86613;dashed=1;",
}
PREVIEW = {  # stroke, fill, dashed, text colour
    "cloud": ("#232F3E", "none", False, "#232F3E"), "region": ("#00A4A6", "none", True, "#147EBA"),
    "vpc": ("#8C4FFF", "none", False, "#8C4FFF"), "az": ("#147EBA", "none", True, "#147EBA"),
    "public": ("#7AA116", "#F2F6E8", False, "#248814"), "private": ("#00A4A6", "#E6F6F7", False, "#147EBA"),
    "asg": ("#D86613", "none", True, "#D86613"),
}
RESOURCE_ICONS = {"s3", "lambda", "cloudwatch_2", "systems_manager", "identity_and_access_management", "cloudformation"}


def node_style(icon: str, colour: str) -> str:
    base = ("sketch=0;outlineConnect=0;fontColor=#232F3E;gradientColor=none;strokeColor=none;dashed=0;"
            "verticalLabelPosition=bottom;verticalAlign=top;align=center;html=1;fontSize=11;aspect=fixed;pointerEvents=1;")
    if icon == "external":
        return "rounded=1;whiteSpace=wrap;html=1;fillColor=#E8F0FE;strokeColor=#4285F4;fontColor=#1A3D7C;fontSize=11;"
    if icon in RESOURCE_ICONS:
        return base + f"shape=mxgraph.aws4.resourceIcon;resIcon=mxgraph.aws4.{icon};fillColor={colour};strokeColor=#ffffff;"
    return base + f"shape=mxgraph.aws4.{icon};fillColor={colour};"


def centre(nid: str) -> tuple[float, float]:
    n = next(n for n in NODES if n[0] == nid)
    if n[4] == "external":
        return n[2] + 60, n[3] + 30
    return n[2] + S / 2, n[3] + S / 2


def drawio() -> str:
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    common = ("points=[];outlineConnect=0;gradientColor=none;html=1;whiteSpace=wrap;fontSize=12;fontStyle=1;"
              "container=1;pointerEvents=0;collapsible=0;recursiveResize=0;verticalAlign=top;align=left;spacingLeft=30;")
    for gid, label, x, y, w, h, kind in GROUPS:
        style = common + GROUP_STYLE[kind] + ("spacingLeft=6;" if kind == "az" else "")
        if kind == "asg":
            style += "align=center;spacingLeft=0;verticalAlign=bottom;"
        cells.append(f'<mxCell id="{gid}" value="{escape(label)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for nid, label, x, y, icon, colour in NODES:
        value = escape(label).replace("\n", "&lt;br&gt;")
        w, h = (120, 60) if icon == "external" else (S, S)
        st = node_style(icon, colour) + ("verticalLabelPosition=top;verticalAlign=bottom;" if nid in LABEL_TOP else "") \
            + ("labelPosition=left;verticalLabelPosition=middle;align=right;verticalAlign=middle;" if nid in LABEL_LEFT else "")
        cells.append(f'<mxCell id="{nid}" value="{value}" style="{st}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for i, (a, b, label, dashed, pts, end) in enumerate(EDGES):
        style = ("edgeStyle=none;rounded=1;html=1;endArrow=block;endFill=1;strokeColor=#545B64;"
                 "fontSize=10;labelBackgroundColor=#FFFFFF;" + ("dashed=1;" if dashed else ""))
        cells.append(f'<mxCell id="e{i}" value="{escape(label)}" style="{style}" edge="1" parent="1" source="{a}"{'' if end else f' target="{b}"'}>'
                     '<mxGeometry relative="1" as="geometry">'
                     + (f'<mxPoint x="{end[0]}" y="{end[1]}" as="targetPoint"/>' if end else "")
                     + ('<Array as="points">' + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts) + '</Array>' if pts else "")
                     + '</mxGeometry></mxCell>')
    body = "".join(cells)
    return ('<mxfile host="app.diagrams.net"><diagram id="semcache-v2" name="Semantic cache - AWS architecture">'
            f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" guides="1" page="1" pageWidth="{W}" pageHeight="{H}" '
            f'math="0" shadow="0"><root>{body}</root></mxGraphModel></diagram></mxfile>\n')


def svg() -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           'font-family="Helvetica, Arial, sans-serif">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#545B64"/></marker></defs>',
           f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    for gid, label, x, y, w, h, kind in GROUPS:
        stroke, fill, dashed, tc = PREVIEW[kind]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
        if kind == "asg":
            out.append(f'<text x="{x + w / 2}" y="{y + h - 8}" font-size="11.5" font-weight="700" fill="{tc}" text-anchor="middle">{escape(label)}</text>')
        else:
            if kind != "az":
                out.append(f'<rect x="{x}" y="{y}" width="24" height="24" fill="{stroke}"/>')
            tx = x + (8 if kind == "az" else 32)
            out.append(f'<text x="{tx}" y="{y + 17}" font-size="12.5" font-weight="700" fill="{tc}">{escape(label)}</text>')
    import math

    def clip(p, q, r):
        d = math.hypot(q[0] - p[0], q[1] - p[1]) or 1
        return p[0] + (q[0] - p[0]) * r / d, p[1] + (q[1] - p[1]) * r / d

    for a, b, label, dashed, pts, end in EDGES:
        pa, pb = centre(a), (end if end else centre(b))
        path = [pa, *pts, pb]
        path[0] = clip(path[0], path[1], 62 if a == "gemini" else 32)
        if not end:
            path[-1] = clip(path[-1], path[-2], 62 if b == "gemini" else 32)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in path)
        out.append(f'<polyline points="{d}" fill="none" stroke="#545B64" stroke-width="1.6"{dash} marker-end="url(#a)"/>')
        if label:  # label on the longest segment
            seg = max(range(len(path) - 1), key=lambda i: math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]))
            mx, my = (path[seg][0] + path[seg + 1][0]) / 2, (path[seg][1] + path[seg + 1][1]) / 2
            tw = 6.1 * len(label) + 8
            out.append(f'<rect x="{mx - tw / 2:.1f}" y="{my - 9:.1f}" width="{tw:.1f}" height="16" rx="3" fill="#FFFFFF" opacity="0.95"/>')
            out.append(f'<text x="{mx:.1f}" y="{my + 3:.1f}" font-size="10.5" fill="#333" text-anchor="middle">{escape(label)}</text>')
    for nid, label, x, y, icon, colour in NODES:
        lines = label.split("\n")
        if icon == "external":
            out.append(f'<rect x="{x}" y="{y}" width="120" height="60" rx="8" fill="#E8F0FE" stroke="#4285F4" stroke-width="1.5"/>')
            for i, ln in enumerate(lines):
                out.append(f'<text x="{x + 60}" y="{y + 26 + i * 15}" font-size="11" fill="#1A3D7C" text-anchor="middle" '
                           f'font-weight="{700 if i == 0 else 400}">{escape(ln)}</text>')
            continue
        out.append(f'<rect x="{x}" y="{y}" width="{S}" height="{S}" rx="{6 if icon in RESOURCE_ICONS else 28}" fill="{colour}"/>')
        glyph = {"users": "U", "internet_gateway": "IGW", "application_load_balancer": "ALB", "nat_gateway": "NAT",
                 "instance2": "EC2", "s3": "S3", "lambda": "λ", "cloudwatch_2": "CW", "systems_manager": "SSM",
                 "identity_and_access_management": "IAM", "cloudformation": "CFN"}[icon]
        out.append(f'<text x="{x + S / 2}" y="{y + S / 2 + 5}" font-size="{16 if len(glyph) < 3 else 13}" font-weight="700" '
                   f'fill="#FFFFFF" text-anchor="middle">{escape(glyph)}</text>')
        base_y = y - 8 - 13.5 * (len(lines) - 1) if nid in LABEL_TOP else y + S + 15
        tx, anchor = x + S / 2, "middle"
        if nid in LABEL_LEFT:
            base_y, tx, anchor = y + S / 2 + 4, x - 6, "end"
        for i, ln in enumerate(lines):
            out.append(f'<text x="{tx}" y="{base_y + i * 13.5}" font-size="11" fill="#232F3E" text-anchor="{anchor}" '
                       f'font-weight="{700 if i == 0 else 400}">{escape(ln)}</text>')
    out.append("</svg>\n")
    return "\n".join(out)


if __name__ == "__main__":
    (HERE / "architecture.drawio").write_text(drawio())
    (HERE / "architecture.svg").write_text(svg())
    print("wrote", HERE / "architecture.drawio", "and", HERE / "architecture.svg")

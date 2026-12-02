"""True 3D flyover: terrain mesh from real elevation, aerial photo draped on it, 3D trees, haze.

Rendered with OpenGL (moderngl). Uses the GPU when there is one, or Mesa's software renderer on
headless machines. Overlays (tracer, labels, flag...) are drawn by FrameRenderer on top, using the
same camera and the same terrain heights so everything lines up.
"""
import math

import numpy as np
from PIL import Image, ImageFilter

from .render import HAZE, SKY_BOT, SKY_TOP, FrameRenderer
from .terrain import Terrain

TERRAIN_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec2 in_uv; in vec3 in_nrm;
out vec2 uv; out vec3 nrm; out vec3 wpos;
void main(){ uv=in_uv; nrm=in_nrm; wpos=in_pos; gl_Position=mvp*vec4(in_pos,1.0); }
"""
TERRAIN_FS = """
#version 330
uniform sampler2D tex; uniform sampler2D detail; uniform vec3 sun; uniform vec3 campos; uniform vec3 haze;
uniform float fog0; uniform float fog1;
in vec2 uv; in vec3 nrm; in vec3 wpos; out vec4 color;
void main(){
  vec3 c = texture(tex, uv).rgb;
  float dn = length(wpos - campos);
  // fine grass/sand grain that hides photo pixels up close, fading out with distance
  float g = texture(detail, wpos.xy/1.7).r*0.6 + texture(detail, wpos.xy/6.3).r*0.4;
  c *= mix(0.84 + 0.32*g, 1.0, smoothstep(40.0, 260.0, dn));
  float l = 0.78 + 0.32*max(dot(normalize(nrm), sun), 0.0);
  c *= l;
  float d = length(wpos - campos);
  float f = smoothstep(fog0, fog1, d);
  color = vec4(mix(c, haze, f*0.92), 1.0);
}
"""
TREE_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos; in vec3 in_nrm;
in vec3 i_base; in vec2 i_size; in vec3 i_col;
out vec3 nrm; out vec3 col; out vec3 wpos; out float hgt;
void main(){
  vec3 p = vec3(in_pos.xy*i_size.x, in_pos.z*i_size.y) + i_base;
  nrm = normalize(vec3(in_nrm.xy/i_size.x, in_nrm.z/i_size.y));
  col = i_col; wpos = p; hgt = in_pos.z;
  gl_Position = mvp*vec4(p,1.0);
}
"""
TREE_FS = """
#version 330
uniform vec3 sun; uniform vec3 campos; uniform vec3 haze; uniform float fog0; uniform float fog1;
in vec3 nrm; in vec3 col; in vec3 wpos; in float hgt; out vec4 color;
void main(){
  vec3 c = col;
  if (hgt < 0.28) { c = vec3(0.24,0.18,0.12); }   // trunk
  float l = 0.5 + 0.65*max(dot(normalize(nrm), sun), 0.0);
  float leaf = fract(sin(dot(floor(wpos*1.3), vec3(12.9898,78.233,37.719)))*43758.5453);
  c *= l * (0.72 + 0.42*hgt) * (0.85 + 0.3*leaf);
  float f = smoothstep(fog0, fog1, length(wpos - campos));
  color = vec4(mix(c, haze, f*0.92), 1.0);
}
"""
SKY_VS = """
#version 330
in vec2 in_pos; out float t;
void main(){ t = in_pos.y*0.5+0.5; gl_Position = vec4(in_pos, 0.999, 1.0); }
"""
SKY_FS = """
#version 330
uniform vec3 top; uniform vec3 bot; in float t; out vec4 color;
void main(){ color = vec4(mix(bot, top, pow(t, 0.8)), 1.0); }
"""


def _tree_mesh(seg=14, rings=9):
    """Unit tree: trunk (z 0-0.28) + lumpy canopy blob (z 0.22-1). x,y radius 1."""
    verts, idx = [], []
    rng = np.random.default_rng(5)
    bumps = rng.uniform(0.8, 1.2, (rings + 1, seg))
    bumps[0, :] = bumps[-1, :] = 1.0
    # canopy
    for i in range(rings + 1):
        a = math.pi * i / rings
        z = 0.66 - 0.34 * math.cos(a)
        r = math.sin(a) ** 0.7 * (1.0 if i > rings // 2 else 0.8 + 0.2 * i / (rings // 2))
        for j in range(seg):
            b = 2 * math.pi * j / seg
            rr = r * bumps[i, j]
            x, y = rr * math.cos(b), rr * math.sin(b)
            n = np.array([math.cos(b) * r, math.sin(b) * r, -math.cos(a) * 0.9])
            n /= np.linalg.norm(n) + 1e-9
            verts.append([x, y, z, *n])
    for i in range(rings):
        for j in range(seg):
            a0, a1 = i * seg + j, i * seg + (j + 1) % seg
            b0, b1 = a0 + seg, a1 + seg
            idx += [a0, b0, a1, a1, b0, b1]
    # trunk
    off = len(verts)
    for z in (0.0, 0.3):
        for j in range(6):
            b = 2 * math.pi * j / 6
            verts.append([0.12 * math.cos(b), 0.12 * math.sin(b), z, math.cos(b), math.sin(b), 0])
    for j in range(6):
        a0, a1 = off + j, off + (j + 1) % 6
        idx += [a0, a0 + 6, a1, a1, a0 + 6, a1 + 6]
    return np.array(verts, np.float32), np.array(idx, np.int32)


def detect_trees(tex, hole, max_trees=4000):
    """Find tree canopies in the aerial photo: dark, saturated-green blobs that aren't fairway/green/water."""
    img = tex.image
    ppm = tex.ppm
    scale = 1.0 / ppm  # work at ~1 px per meter
    small = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.BOX)
    a = np.asarray(small, np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = (r + g + b) / 3
    greenish = (g > r * 1.02) & (g > b * 0.98)
    dark = lum < np.percentile(lum, 40)
    score = (greenish & dark).astype(np.float32) * 255
    sc = Image.fromarray(score.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0))
    mx = sc.filter(ImageFilter.MaxFilter(9))
    s, m = np.asarray(sc, np.float32), np.asarray(mx, np.float32)
    ys, xs = np.nonzero((s >= m) & (s > 150))
    # local meters
    wx = tex.minx + xs / (ppm * scale)
    wy = tex.maxy - ys / (ppm * scale)
    from shapely.geometry import Point
    from shapely.ops import unary_union
    no_tree = [f.geom for f in hole.features if f.kind in ("fairway", "green", "tee", "bunker", "water", "ocean")]
    blocked = unary_union(no_tree).buffer(2) if no_tree else None
    from shapely.prepared import prep
    pb = prep(blocked) if blocked is not None else None
    out = []
    for x, y, sv in zip(wx, wy, s[ys, xs]):
        if pb is not None and pb.contains(Point(x, y)):
            continue
        px, py = int((x - tex.minx) * ppm), int((tex.maxy - y) * ppm)
        if 0 <= px < img.width and 0 <= py < img.height:
            col = np.array(img.getpixel((px, py)), np.float32) / 255.0
        else:
            col = np.array([0.15, 0.25, 0.12])
        out.append((x, y, sv, col))
    out.sort(key=lambda t: -t[2])
    out = out[:max_trees]
    # individually mapped trees (OpenStreetMap) - e.g. a famous tree in the fairway - always go in, larger
    for f in hole.features:
        if f.kind == "woods" and f.geom.area < 150:
            c = f.geom.centroid
            px, py = int((c.x - tex.minx) * ppm), int((tex.maxy - c.y) * ppm)
            col = np.array([0.16, 0.27, 0.14]) * np.random.default_rng(abs(int(c.x * 7 + c.y))).uniform(0.85, 1.15)
            out.append((c.x, c.y, 999.0, col))
    return out


class GLRenderer(FrameRenderer):
    """FrameRenderer whose ground is a lit 3D terrain with trees, rendered by OpenGL."""

    def __init__(self, plan, tex, W, H, terrain: Terrain, trees, **kw):
        super().__init__(plan, tex, W, H, **kw)
        self.terrain = terrain
        self.trees = trees
        self._gl = None
        self.fog0, self.fog1 = 380.0, 1300.0

    # overlays sit on the terrain
    def hz(self, x, y):
        return self.terrain.height(x, y)

    def _init_gl(self):
        import moderngl
        try:
            ctx = moderngl.create_standalone_context(backend="egl")
        except Exception:  # noqa: BLE001
            ctx = moderngl.create_standalone_context()
        W, H = self.W, self.H
        t, tex = self.terrain, self.tex
        # --- terrain mesh
        xs = t.minx + np.arange(t.nx) * t.spacing
        ys = t.miny + np.arange(t.ny) * t.spacing
        X, Y = np.meshgrid(xs, ys)
        Z = t.grid
        gy, gx = np.gradient(Z, t.spacing)
        N = np.dstack([-gx, -gy, np.ones_like(Z)])
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        U = (X - tex.minx) * tex.ppm / tex.image.width
        V = (tex.maxy - Y) * tex.ppm / tex.image.height
        verts = np.dstack([X, Y, Z, U, V, N]).reshape(-1, 8).astype("f4")
        i = np.arange(t.nx * t.ny).reshape(t.ny, t.nx)
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
        idx = np.stack([a, b, c, b, d, c], -1).reshape(-1).astype("i4")
        self.prog_t = ctx.program(vertex_shader=TERRAIN_VS, fragment_shader=TERRAIN_FS)
        vbo = ctx.buffer(verts.tobytes())
        ibo = ctx.buffer(idx.tobytes())
        self.vao_t = ctx.vertex_array(self.prog_t, [(vbo, "3f 2f 3f", "in_pos", "in_uv", "in_nrm")], ibo)
        img = tex.image.convert("RGB")
        self.gltex = ctx.texture(img.size, 3, img.tobytes())
        self.gltex.build_mipmaps()
        self.gltex.anisotropy = 8.0
        self.gltex.repeat_x = self.gltex.repeat_y = False
        rng = np.random.default_rng(1)
        n = rng.random((64, 64)).astype("f4")
        n = np.asarray(Image.fromarray((n * 255).astype("u1")).resize((256, 256), Image.BICUBIC), "u1")
        self.detail = ctx.texture((256, 256), 1, n.tobytes())
        self.detail.build_mipmaps()
        self.prog_t["tex"].value = 0
        self.prog_t["detail"].value = 1
        # --- trees (instanced)
        self.vao_tr = None
        if self.trees:
            tv, ti = _tree_mesh()
            rng = np.random.default_rng(3)
            inst = []
            for (x, y, sv, col) in self.trees:
                hgt = rng.uniform(8, 13) if sv < 999 else 15.0
                rad = rng.uniform(3.2, 5.5) if sv < 999 else 8.0
                z = float(t.height(x, y))
                c = np.clip(col * rng.uniform(0.9, 1.15) + np.array([0, 0.02, 0]), 0, 1)
                inst.append([x, y, z, rad, hgt, *c])
            inst = np.array(inst, "f4")
            self.prog_tr = ctx.program(vertex_shader=TREE_VS, fragment_shader=TREE_FS)
            self.vao_tr = ctx.vertex_array(self.prog_tr, [
                (ctx.buffer(tv.tobytes()), "3f 3f", "in_pos", "in_nrm"),
                (ctx.buffer(inst.tobytes()), "3f 2f 3f/i", "i_base", "i_size", "i_col"),
            ], ctx.buffer(ti.tobytes()))
            self.n_trees = len(inst)
        # --- sky
        self.prog_s = ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4")
        self.vao_s = ctx.vertex_array(self.prog_s, [(ctx.buffer(quad.tobytes()), "2f", "in_pos")])
        self.prog_s["top"].value = tuple(c / 255 for c in SKY_TOP)
        self.prog_s["bot"].value = tuple(c / 255 for c in SKY_BOT)
        sun = np.array([-0.45, 0.35, 0.82])
        sun /= np.linalg.norm(sun)
        haze = tuple(c / 255 for c in HAZE)
        for p in [self.prog_t] + ([self.prog_tr] if self.vao_tr else []):
            p["sun"].value = tuple(sun)
            p["haze"].value = haze
            p["fog0"].value = self.fog0
            p["fog1"].value = self.fog1
        samples = 4
        self.fbo_ms = ctx.framebuffer(color_attachments=[ctx.renderbuffer((W, H), 4, samples=samples)],
                                      depth_attachment=ctx.depth_renderbuffer((W, H), samples=samples))
        self.fbo = ctx.simple_framebuffer((W, H), components=3)
        self.ctx = ctx
        self._gl = True

    def _mvp(self):
        cam = self.cam
        r, u, f, c = cam.right, cam.up, cam.fwd, cam.c
        view = np.array([
            [r[0], r[1], r[2], -r @ c],
            [u[0], u[1], u[2], -u @ c],
            [-f[0], -f[1], -f[2], f @ c],
            [0, 0, 0, 1]], np.float64)
        near, far = 2.0, 4000.0
        fy = cam.f / (self.H / 2)
        fx = cam.f / (self.W / 2)
        proj = np.array([
            [fx, 0, 0, 0],
            [0, fy, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0]], np.float64)
        return proj @ view

    def ground(self, img):
        if self._gl is None:
            self._init_gl()
        ctx = self.ctx
        self.fbo_ms.use()
        ctx.clear(*(c / 255 for c in HAZE), 1.0)
        ctx.disable(ctx.DEPTH_TEST)
        self.vao_s.render(mode=ctx.TRIANGLE_STRIP)
        ctx.enable(ctx.DEPTH_TEST)
        mvp = self._mvp().T.astype("f4").tobytes()
        campos = tuple(float(v) for v in self.cam.c)
        self.prog_t["mvp"].write(mvp)
        self.prog_t["campos"].value = campos
        self.gltex.use(0)
        self.detail.use(1)
        self.vao_t.render()
        if self.vao_tr:
            self.prog_tr["mvp"].write(mvp)
            self.prog_tr["campos"].value = campos
            self.vao_tr.render(instances=self.n_trees)
        ctx.copy_framebuffer(self.fbo, self.fbo_ms)
        frame = Image.frombytes("RGB", (self.W, self.H), self.fbo.read(components=3))
        img.paste(frame.transpose(Image.FLIP_TOP_BOTTOM), (0, 0))
        return 0

"""由实拍屏幕标定离散电压下的相对光强场。"""
from pathlib import Path
from html import escape
import base64
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "衍射预测"
# 原图缩放到 210×180 后的屏幕四角，左上开始顺时针。
CORNERS = {
    4: [(84,25),(157,26),(155,119),(84,118)],
    5: [(70,6),(165,8),(160,132),(69,131)],
    5.5: [(91,31),(159,32),(156,118),(91,118)],
    6: [(82,48),(138,49),(136,121),(82,121)],
    6.5: [(86,27),(152,29),(147,114),(86,113)],
    7: [(75,8),(164,9),(161,121),(75,121)],
    7.5: [(85,49),(147,49),(145,130),(85,130)],
    8: [(96,34),(161,35),(156,120),(95,119)],
    8.5: [(81,27),(169,28),(164,141),(80,140)],
    9: [(86,21),(157,22),(154,112),(87,112)],
    9.5: [(85,30),(147,30),(145,114),(85,113)],
    10: [(88,44),(157,45),(153,135),(86,134)],
}


def fit_field(v):
    path = ROOT / "衍射图案" / f"{v:g}V.jpg"
    photo = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"无法读取 {path}")
    h, w = photo.shape[:2]
    src = np.float32(CORNERS[v]) * np.float32([w/210, h/180])
    transform = cv.getPerspectiveTransform(src, np.float32([[0,0],[447,0],[447,511],[0,511]]))
    screen = cv.warpPerspective(photo, transform, (448,512))
    b,g,r = cv.split(screen.astype(np.float32))
    # 红色超额检测，补回红光附近过曝变白的光芯。
    red = r - 0.5*(g+b)
    signal = np.maximum(red - np.median(red) - 16, 0)
    near = cv.dilate(signal, np.ones((25,25), np.uint8)) > 45
    signal += near * np.maximum(g - np.median(g) - 25, 0) * 2
    # 以规则网格上的高斯基函数重建，去除像素级噪声。
    weights = cv.resize(signal, (224,256), interpolation=cv.INTER_AREA)
    field = cv.GaussianBlur(weights, (0,0), 1.1)
    if field.max() < 10:
        raise ValueError(f"{path} 未检测到有效光斑")
    return field / field.max()


def render(field):
    x = cv.resize(field, (448,512), interpolation=cv.INTER_CUBIC).clip(0,1)
    light = np.log1p(28*x)/np.log(29)
    rgb = np.stack([6+249*np.minimum(light*1.65,1), 8+245*light**3,
                    15+231*light**3], axis=-1)
    return cv.imencode(".png", rgb[:,:,::-1].astype(np.uint8))[1].tobytes()


class Gallery:
    def __init__(self):
        OUT.mkdir(exist_ok=True)
        self.cache = {}
        self.cards = []

    def add(self, name, labels):
        v = float(labels[0])
        if v not in CORNERS:
            raise ValueError(f"{v:g} V 缺少衍射标定")
        path = OUT / f"{v:g}V.png"
        if v not in self.cache:
            data = render(fit_field(v))
            path.write_bytes(data)
            self.cache[v] = base64.b64encode(data).decode()
        alt = f"次选 {labels[1]:g} V" if len(labels)>1 else ""
        self.cards.append(f'<article><div>{escape(name)}</div><p><b>{v:g} V</b> {alt}</p>'
                          f'<img alt="{v:g} V 衍射图案" src="data:image/png;base64,{self.cache[v]}"></article>')
        return path

    def save(self, title, show=False):
        path = ROOT / (title + ".html")
        path.write_text(f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{background:#eff3f6;color:#16273a;font:16px system-ui;margin:4% auto;width:92%;max-width:1300px}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:18px}}
article{{background:white;padding:16px;border-radius:14px;overflow-wrap:anywhere;break-inside:avoid}}
b{{font-size:25px;margin-right:18px;color:#006863}}img{{width:100%;max-width:448px;border-radius:8px}}
p{{color:#536578;margin:8px 0 14px}}</style><h1>{title}</h1>
<p>共 {len(self.cards)} 张 · 图案按首选电压匹配。每档亮度单独归一化，亮白表示相对强度最高，不能跨图比较绝对光强。</p>
<main>{''.join(self.cards)}</main></html>""", encoding="utf-8")
        print(f"图文结果 {path}")
        if show:
            import webbrowser
            webbrowser.open(path.as_uri())
        return path


if __name__ == "__main__":
    gallery = Gallery()
    for voltage in CORNERS:
        gallery.add(f"{voltage:g}V.jpg", [voltage])
    gallery.save("衍射标定图谱")

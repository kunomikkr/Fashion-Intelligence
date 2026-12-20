import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFont
import torch
from models import Detector, HumanParser, ClothesParser

ROOT = Path(__file__).resolve().parent


def draw_boxes(image, rows):
    result = image.copy()
    pen = ImageDraw.Draw(result)
    size = max(12, min(38, image.width // 38))
    font = ImageFont.load_default(size=size)
    for row in rows:
        x, y, x2, y2 = row['box']
        pen.rectangle((x, y, x2, y2), outline='#ffbd26', width=max(2, size//6))
        text = f"{row['label']} {row['score']:.0%}"
        u = max(0, min(x, image.width - pen.textlength(text, font=font)-6))
        v = max(0, y-size-7)
        pen.rectangle((u,v,u+pen.textlength(text,font=font)+6,v+size+6),fill='#ffbd26')
        pen.text((u+3,v+1), text, font=font, fill='black')
    return result


def export(folder, image, rows, mask, names):
    folder.mkdir(exist_ok=True, parents=True)
    colors = ['#00bfad','#f46036','#8449dc','#339aff','#ec4588','#8bc34a',
              '#ffc400','#bf7d49','#87ceeb','#ad3059','#5662df']
    layer = image.copy()
    legend = {}
    for (idx, name), color in zip(names.items(), colors):
        hit = mask == idx
        if hit.any():
            layer.paste(color, (0,0,*image.size), Image.fromarray(hit))
            legend[idx] = dict(label=name, color=color, pixels=int(hit.sum()))
    seg = Image.blend(image, layer, .53)
    boxes = draw_boxes(image, rows)
    combined = draw_boxes(seg, rows)
    Image.fromarray(mask).save(folder/'mask.png')
    board = Image.new('RGB', (1080, 1140), '#eef2f5')
    for i, (title, panel) in enumerate(zip(
            ['Original','Detection','Segmentation','Combined'],[image,boxes,seg,combined])):
        panel.save(folder/(title.lower()+'.png'))
        x, y = i%2*540, i//2*540
        thumb = ImageOps.contain(panel, (524,490))
        board.paste(thumb,(x+(540-thumb.width)//2,y+40+(490-thumb.height)//2))
        ImageDraw.Draw(board).text((x+12,y+9),title,font=ImageFont.load_default(size=20),fill='#183449')
    pen = ImageDraw.Draw(board)
    for i, item in enumerate(legend.values()):
        x,y = 12+i%6*177,1082+i//6*26
        pen.rectangle((x,y,x+16,y+16),fill=item['color'])
        pen.text((x+22,y),item['label'],fill='black',font=ImageFont.load_default(size=15))
    board.save(folder/'comparison.jpg',quality=94)
    (folder/'details.json').write_text(json.dumps(dict(detections=rows,legend=legend),
                                                  indent=2),encoding='utf8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('source', nargs='?', type=Path, default=ROOT/'examples')
    p.add_argument('--threshold', type=float, default=.55)
    p.add_argument('--clothes', action='store_true')
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args()
    if not 0 <= a.threshold <= 1:
        p.error('阈值范围为 0 到 1')
    files = sorted(a.source.iterdir()) if a.source.is_dir() else [a.source]
    files = [f for f in files if f.is_file() and f.suffix.lower() in
             ('.jpg','.jpeg','.png','.webp','.bmp')]
    if not files:
        p.error('请先在 examples 中放入图片，或指定正确的图片路径')
    device = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    torch.set_num_threads(min(4,torch.get_num_threads()))
    print('设备:',device)
    detect = Detector(device)
    parsers = {'deeplab':HumanParser(device)}
    if a.clothes:
        parsers['clothes'] = ClothesParser(device)
    for f in files:
        with Image.open(f) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        image.thumbnail((1800,1800))
        rows = detect(image,a.threshold)
        for key, parser in parsers.items():
            folder = ROOT/'results'/f.name/key
            export(folder,image,rows,*parser(image))
            print(f.name, len(rows), '个检测框',folder/'comparison.jpg')


if __name__ == '__main__':
    main()

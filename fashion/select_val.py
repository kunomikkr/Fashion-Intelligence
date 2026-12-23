"""放在 fashion/app.py 旁，在 VS Code 直接运行。仅复制原图，不改动数据集。"""
from pathlib import Path
import json, random, shutil, os
from PIL import Image

ROOT = Path(__file__).resolve().parent

def main():
    data = ROOT / 'data'
    ann = data / 'annotations' / 'instances_attributes_val2020.json'
    if not ann.is_file():
        found = list(ROOT.rglob(ann.name))
        if len(found) == 1:
            ann.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(found[0],ann)
            print('已将验证标注复制到',ann)
        else:
            print('请先将验证 JSON 放到：',ann)
            return
    with ann.open(encoding='utf-8-sig') as f:
        val = json.load(f)
    ids = {a['image_id'] for a in val['annotations'] if 0 <= a['category_id'] < 13 and a.get('segmentation')}
    names = {i['file_name']:i for i in val['images'] if i['id'] in ids}
    paths = sorted(p for p in (data/'val_test2020').rglob('*.jpg') if p.name in names)
    print('匹配的验证图片数：',len(paths))
    if not paths:
        print('请核对原始 JPG 所在目录：',data/'val_test2020')
        return
    random.Random(42).shuffle(paths)
    paths.sort(key=lambda p: names[p.name]['id']!=9873)
    dest = ROOT/'val_candidates'
    dest.mkdir(exist_ok=True)
    selected=set()
    for p in paths:
        if p.name in selected: continue
        meta=names[p.name]
        try:
            with Image.open(p) as im:
                if im.size!=(meta['width'],meta['height']) or im.getexif().get(274,1)!=1: continue
                im.load()
        except (OSError,ValueError):
            continue
        target=dest/p.name
        if not target.exists(): shutil.copy2(p,target)
        elif target.read_bytes()!=p.read_bytes(): continue
        selected.add(p.name)
        if len(selected)==16: break
    print('已核对',len(selected),'张候选图。网页选“批量识别 → 多选上传”，从这里选 5–8 张：',dest)
    if os.name=='nt': os.startfile(str(dest))

if __name__=='__main__':
    main()

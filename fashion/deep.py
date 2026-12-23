"""Fashionpedia: 原始类别 0–12 映射到检测器 1–13，0 保留给背景。"""
import json, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import ijson
from pycocotools import mask as coco

CLASSES = ['background', 'shirt, blouse', 'top, t-shirt, sweatshirt', 'sweater', 'cardigan', 'jacket', 'vest', 'pants', 'shorts', 'skirt', 'coat', 'dress', 'jumpsuit', 'cape']


def index(file):
    with file.open('rb') as stream:
        images={r['id']:r for r in ijson.items(stream,'images.item',use_float=True)}
    rows=defaultdict(list)
    with file.open('rb') as stream:
        for r in ijson.items(stream,'annotations.item',use_float=True):
            if 0<=r['category_id']<13:
                rows[r['image_id']].append(r)
    return {images[i]['file_name']:(images[i],v) for i,v in rows.items()}


def ground_truth(record,size):
    meta,rows=record
    w,h=size
    if (w,h)!=(meta['width'],meta['height']):
        raise ValueError('尺寸与标注不同，请使用未裁剪原图。')
    result=np.zeros((h,w),np.uint8)
    for r in rows:
        seg=r['segmentation']
        if isinstance(seg,list):
            if not seg:
                continue
            obj=coco.merge(coco.frPyObjects(seg,h,w))
        elif isinstance(seg['counts'],list):
            obj=coco.frPyObjects(seg,h,w)
        else:
            obj=seg
        result |= coco.decode(obj)
    return result


def split_files(root,split,limit,seed):
    folder=root/('train2020' if split=='train' else 'val_test2020')
    files={p.name:p for p in folder.rglob('*.jpg')}
    if not files:
        raise ValueError(f'请将图片解压到 {folder}')
    records=index(root/'annotations'/f'instances_attributes_{split}2020.json')
    names=sorted(files.keys() & records.keys())
    if not names:
        raise ValueError('未匹配到衣物标注，请核对文件名和数据集划分')
    random.Random(seed).shuffle(names)
    print(split,'可用',len(names),'抽取',min(limit,len(names)))
    return [(files[n],records[n]) for n in names[:limit]]


if __name__=='__main__':
    root=Path(__file__).resolve().parent/'data'
    for split in ['val','train']:
        try:
            for f,_ in split_files(root,split,5,42):
                print(f)
        except (ValueError,FileNotFoundError) as e:
            print(e)

"""保留独立预测，再以人体区域限制贴身衣物；包、围巾可以超出人体轮廓。"""
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ZH = {1:'帽子',3:'眼镜',4:'上衣',5:'裙子',6:'长裤/短裤',7:'连衣裙',
      8:'腰带',9:'左鞋',10:'右鞋',16:'包',17:'围巾'}
PALETTE = {k:c for k,c in zip(ZH,['#d88700','#1961ff','#00ad93','#b658cc',
    '#4067e1','#f04774','#ba8431','#6a4cff','#449ac2','#ef6223','#79b426'])}


def refine(labels, person):
    result = labels.copy()
    if person.any():
        result[(person == 0) & np.isin(labels, [4,5,6,7,8])] = 0
    return result


def analyze(image, labels):
    rgb = np.asarray(image)
    total = np.count_nonzero(labels)
    rows = []
    for idx in ZH:
        pixels = rgb[labels == idx]
        n = len(pixels)
        if not n:
            continue
        sample = pixels[np.random.default_rng(42).choice(n,min(n,6000),replace=False)]
        k = min(3,len(np.unique(sample,axis=0)))
        with threadpool_limits(limits=1):
            model = KMeans(n_clusters=k, random_state=42,n_init=3).fit(sample.astype(float))
        counts = np.bincount(model.labels_)
        center = model.cluster_centers_[counts.argmax()]
        rows.append({'类别':ZH[idx], '像素数':n,'可见占比%':round(100*n/total,2),
                     '主色':'#%02x%02x%02x'%tuple(np.rint(center).astype(int)),
                     '主色占该类%':round(100*counts.max()/len(sample),2)})
    return rows


def overlap(pred, truth):
    a,b = pred.astype(bool), truth.astype(bool)
    common = int((a & b).sum())
    union = int((a | b).sum())
    if not union:
        return None
    return {'IoU':round(common/union,4),'Dice':round(2*common/(union+common),4)}

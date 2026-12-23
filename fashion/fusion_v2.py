"""不读取标注：仅清理人体附近范围以外的少量游离衣物像素。"""
import numpy as np
from scipy.ndimage import maximum_filter, label

def refine(labels, person):
    result = labels.copy()
    if not person.any():
        return result
    radius = max(2, round(min(labels.shape)*0.025))
    near = maximum_filter(person.astype('uint8'), size=2*radius+1) > 0
    for k in (4,5,6,7,8):
        mask = labels == k
        if not mask.any():
            continue
        # 与扩张人体相交的连通区域整体保留，不切断长裙或衣袖。
        parts, count = label(mask, structure=np.ones((3,3),dtype=int))
        touched = np.zeros(count+1, dtype=bool)
        touched[parts[near]] = True
        remove = mask & ~touched[parts]
        if remove.sum() <= mask.sum()*0.08:
            result[remove] = 0
    return result

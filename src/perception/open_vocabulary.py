"""Dynamic-vocabulary pixel, box and mask metrics; no class-count assumptions."""
import numpy as np


def compose_labels(masks, classes, scores, shape, num_classes):
    labels=np.zeros(shape,np.uint16)
    confidence=np.full(shape,-np.inf)
    if masks.shape!=(len(classes),*shape) or len(scores)!=len(classes):
        raise ValueError('Mask/count/shape mismatch')
    for mask,category,score in zip(masks,classes,scores):
        # category == num_classes is reserved for unmatched prompt-free labels.
        if not 0<=category<=num_classes or not np.isfinite(score):raise ValueError('Invalid class or confidence')
        selected=mask&(score>confidence)
        labels[selected]=category+1
        confidence[selected]=score
    return labels


def pixel_counts(gt,prediction,num_classes,ignore_index=65535):
    if gt.shape!=prediction.shape:raise ValueError('Shape mismatch')
    valid=gt!=ignore_index
    if np.any(gt[valid]>num_classes) or np.any(prediction>num_classes+1):raise ValueError('Label out of range')
    g,p=gt[valid].astype(int),prediction[valid].astype(int)
    return np.array([np.bincount(g[g==p],minlength=num_classes+2),
                     np.bincount(g,minlength=num_classes+2),
                     np.bincount(p,minlength=num_classes+2)],dtype=np.int64)


def summarize_pixels(counts,num_classes,class_subset=None):
    counts=np.asarray(counts)
    tp,support,predicted=counts[:,1:num_classes+1].astype(float)
    union=support+predicted-tp
    iou=np.divide(tp,union,out=np.full(num_classes,np.nan),where=union>0)
    subset=np.ones(num_classes,bool)
    if class_subset is not None:
        subset[:]=False
        subset[np.asarray(class_subset,dtype=int)]=True
    present=(support>0)&subset
    return {'miou':float(np.mean(iou[present])) if np.any(present) else None,
            'fw_iou':float(np.sum(iou[present]*support[present])/support[present].sum()) if np.any(present) else None,
            'pixel_accuracy':float(tp[subset].sum()/support[subset].sum()) if support[subset].sum() else None,
            'class_iou':[float(v) if np.isfinite(v) else None for v in iou],
            'gt_present_classes':int(present.sum()),
            'predicted_classes':int((predicted>0).sum())}


def _box_iou(box,targets):
    targets=np.asarray(targets,float).reshape(-1,4)
    if not len(targets):return np.empty(0)
    wh=np.maximum(0,np.minimum(box[2:],targets[:,2:])-np.maximum(box[:2],targets[:,:2]))
    intersection=wh.prod(axis=1)
    area=np.maximum(0,targets[:,2:]-targets[:,:2]).prod(axis=1)
    union=np.maximum(0,box[2:]-box[:2]).prod()+area-intersection
    return np.divide(intersection,union,out=np.zeros_like(union),where=union>0)


def match_instances(gt,instances,masks,boxes,classes,scores,num_classes,surface_ids=(),min_pixels=100):
    """Return class-aware and class-agnostic box/mask TP/FP/FN, separately."""
    valid=gt!=65535
    targets=[]
    for instance in np.unique(instances[valid]):
        mask=(instances==instance)&valid
        if mask.sum()<min_pixels:continue
        labels=np.unique(gt[mask])
        if len(labels)!=1 or labels[0]==0:raise ValueError('Instance has ambiguous/missing native label')
        yy,xx=np.nonzero(mask)
        targets.append((int(labels[0])-1,mask,np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])))
    target_classes=np.array([t[0] for t in targets],int)
    target_boxes=np.array([t[2] for t in targets],float).reshape(-1,4)
    pred_masks=np.asarray(masks)&valid
    order=np.argsort(-np.asarray(scores),kind='stable')
    mask_areas=pred_masks.sum(axis=(1,2))
    # Box evaluation never depends on SAM masks, so A/B detection scores agree.
    box_areas=np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    surface_ids=set(surface_ids)
    output={}
    for mode in ('box','mask'):
        similarities=np.zeros((len(classes),len(targets)))
        for p in order:
            if mode=='box':similarities[p]=_box_iou(boxes[p],target_boxes)
            else:
                for j,(_,target,_) in enumerate(targets):
                    intersection=np.count_nonzero(pred_masks[p]&target)
                    union=mask_areas[p]+np.count_nonzero(target)-intersection
                    similarities[p,j]=intersection/union if union else 0
        for agnostic in (False,True):
            counts=np.zeros((num_classes+1,3),np.int64)
            remaining=set(range(len(targets)))
            for p in order:
                if (box_areas if mode=='box' else mask_areas)[p]<min_pixels:continue
                category=int(classes[p])
                candidates=[j for j in sorted(remaining) if agnostic or target_classes[j]==category]
                best=max(candidates,key=lambda j:similarities[p,j]) if candidates else None
                if best is not None and similarities[p,best]>=.5:
                    remaining.remove(best)
                    counts[target_classes[best],0]+=1
                else:counts[category,1]+=1
            for j in remaining:counts[target_classes[j],2]+=1
            output[f'{mode}_'+('agnostic' if agnostic else 'aware')]=counts
    return output


def summarize_matches(counts,class_subset=None):
    counts=np.asarray(counts)
    if class_subset is not None:counts=counts[np.asarray(class_subset,dtype=int)]
    tp,fp,fn=counts.sum(axis=0).astype(int)
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=float(tp/(tp+fp)) if tp+fp else 0.,
                recall=float(tp/(tp+fn)) if tp+fn else 0.,f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)

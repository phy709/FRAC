"""Dataset-specific benchmark aggregation and explicit native mask counts."""
from collections import defaultdict

def author_style_giou(intersection,union):
    return float(intersection/(union+1e-5) + (1.0 if union==0 else 0.0))

def scores(records, expected_count=None, author_dataset=None):
    """One record per annotation, same all/scale/reason-type partitions as papers.

    Author papers report percentages; both percentages and raw fraction returned.
    A failed prediction counts as zero (empty predicted mask), never silently skipped.
    """
    parts=defaultdict(list)
    for r in records:
        key=(str(r.get('dataset') or author_dataset),str(r.get('id')))
        for group in ('ALL',
                      'reasoning:'+str(r.get('reasoning_type','unknown'))):
            parts[group].append(r)
    result={}
    for group,rs in parts.items():
        inter=sum(int(r.get('intersection',0)) for r in rs)
        union=sum(int(r.get('union',0)) for r in rs)
        g=sum(author_style_giou(int(r.get('intersection',0)),int(r.get('union',0))) for r in rs)
        n=len(rs)
        result[group]={
            'n':n,'intersection':inter,'union':union,
            'gIoU_percent':100*g/n if n else None,
            'cIoU_percent':100*inter/(union+1e-10) if n else None,
            'errors':sum(r.get('status') in ('error','oom') for r in rs)}
    if expected_count is not None:
        result['protocol_complete']=len(records)==expected_count and all(
            r.get('status') not in ('error','oom') for r in records)
    return result
def compute_scores(records):
    groups=defaultdict(list)
    for r in records:
        for group in ('ALL','category:'+r['label']):
            groups[group].append(r)
    result={}
    for group,rs in groups.items():
        n=len(rs)
        i=sum(int(r['intersection']) for r in rs)
        u=sum(int(r['union']) for r in rs)
        values=[float(r['IoU']) for r in rs]
        result[group]={
            'n':n,
            'oIoU_percent':100*i/u if u else 0.0,
            'mIoU_percent':100*sum(values)/n if n else 0.0,
            'P_at_0.5_percent':100*sum(v>0.5 for v in values)/n,
            'P_at_0.6_percent':100*sum(v>0.6 for v in values)/n,
            'P_at_0.7_percent':100*sum(v>0.7 for v in values)/n,
            'P_at_0.8_percent':100*sum(v>0.8 for v in values)/n,
            'P_at_0.9_percent':100*sum(v>0.9 for v in values)/n,
            'empty_mask_count':sum(r['status']=='no_mask' for r in rs),
            'error_count':sum(r['status'] in ('error','oom') for r in rs),
            'intersection':i,'union':u,
        }
    return result
def score_records(dataset, split, records, expected):
    ids = [r['id'] for r in records]
    complete = len(ids) == expected and len(set(ids)) == expected
    complete = complete and all(r['status'] not in ('error', 'oom') for r in records)
    if dataset == 'DRSeg':
        metrics = scores(records, expected_count=expected, author_dataset='DRSeg')
        primary_name = 'gIoU_percent'
    else:
        metrics = compute_scores(records)
        primary_name = 'mIoU_percent'
    return {'dataset': dataset, 'split': split, 'complete': complete,
            'count': len(records), 'expected': expected, 'metrics': metrics,
            'primary_metric': primary_name,
            'primary_value': metrics['ALL'][primary_name] if complete else None}

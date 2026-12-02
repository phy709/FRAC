"""Official annotations: DRSeg polygons and RIS-LAD compressed RLE."""
import os,json
from pathlib import Path
import numpy as np

def raster_gt(row):
    """OpenCV np.int32/ fillPoly exactly as the PixDLM and FineRS author code."""
    import cv2
    import numpy as np
    width,height=int(row['width']),int(row['height'])
    mask=np.zeros((height,width),dtype=np.uint8)
    for polygon in row.get('polygons',[]):
        if len(polygon)<3:continue
        coords=np.asarray([polygon],dtype=np.int32)
        cv2.polylines(mask,coords,True,1,1)
        cv2.fillPoly(mask,coords,1)
    if not mask.any():
        raise ValueError('Empty official target polygon: '+str(row['id']))
    return mask.astype(bool)
def dr_mask(polygons, width, height):
    # Reuse the already author-aligned benchmark GT function verbatim.
    import numpy as np
    return np.ascontiguousarray(raster_gt({
        'id': 'P4_training', 'polygons': polygons,
        'width': width, 'height': height,
    }), dtype=np.uint8)

def rows_for_split(dataset,split):
    work=Path(os.environ.get("FRAC_DATA_DIR","data")).resolve()
    src=work/dataset/(split+".json")
    rows=json.loads(src.read_text(encoding="utf-8"))
    for r in rows:
        if r["dataset"]!=dataset or r["split"]!=split:
            raise ValueError("Split mismatch: "+str(r["id"]))
        r["id"]=str(r["id"])
        image=Path(r["image"])
        if not image.is_absolute():image=work/dataset/image
        r["image"]=str(image.resolve(strict=True))
    return rows

def gt_mask(row):
    if row["dataset"]=="DRSeg":
        return raster_gt(row)
    from pycocotools import mask as mask_utils
    rle=row["rle"]
    gt=mask_utils.decode({"size":rle["size"],"counts":rle["counts"].encode("ascii")})
    if gt.shape!=(int(row["height"]),int(row["width"])) or not gt.any():
        raise ValueError("Invalid RIS-LAD RLE: "+str(row["id"]))
    return np.ascontiguousarray(gt,dtype=bool)

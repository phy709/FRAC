"""Lossless COCO RLE mask adapter to official ByteDance Sa2VAFinetuneDataset.
Keep official image processors, label tokenizer, collator, model and train loop.
"""
import numpy as np
import torch
from pycocotools import mask as mask_utils
from projects.sa2va.datasets.sa2va_data_finetune import Sa2VAFinetuneDataset

class RISLADSa2VAFinetuneDataset(Sa2VAFinetuneDataset):
    def _parse_annotations(self,ann_info):
        image_path=ann_info['img_path']
        image=self._read_image(image_path)
        if image is None:return None
        width,height=image.size
        masks=[]
        questions=list(ann_info['text'])
        for rle in ann_info['mask']:
            assert list(rle['size'])==[height,width]
            encoded={'size':rle['size'],'counts':rle['counts'].encode('ascii')}
            mask=mask_utils.decode(encoded)
            assert mask.shape==(height,width) and mask.any()
            masks.append(torch.from_numpy(np.ascontiguousarray(mask,dtype=np.uint8)))
        assert len(masks)==len(questions)==1
        query=questions[0].strip()
        assert query
        # The original referring sentence is retained; [SEG] is the supervised
        # official model segmentation marker. No GT category/answer injected.
        conversation=[
            {'from':'human','value':self.begin_str+'Segment the object referred to by: '+query},
            {'from':'gpt','value':'It is [SEG].'}
        ]
        ann_info.update({'masks':torch.stack(masks,dim=0),
                         'conversations':conversation,'image':image_path})
        return ann_info

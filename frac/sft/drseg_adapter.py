"""Thin DRSeg-only adapter over official ByteDance Sa2VAFinetuneDataset.

The original image transforms, 2D polygon mask decoding and GT training losses
remain 100% in the original Sa2VA model/data code.
"""
import torch
from frac.dataset import dr_mask
from projects.sa2va.datasets.sa2va_data_finetune import Sa2VAFinetuneDataset

class DRSegSa2VAFinetuneDataset(Sa2VAFinetuneDataset):
    def load_data_list(self):
        records=super().load_data_list()
        if len(records)!=len(self.annotations):
            raise ValueError('Annotation count does not match official loader')
        for data,src in zip(records,self.annotations):
            data['p4_original_answer']=src['answer']
            data['p4_record_id']=src['record_id']
            data['p4_reasoning_type']=src['reasoning_type']
        return records

    def _parse_annotations(self,ann_info):
        questions=list(ann_info['text'])
        answers=list(ann_info['p4_original_answer'])
        record_id=ann_info['p4_record_id']
        parsed=super()._parse_annotations(ann_info)
        if parsed is None:return None
        # Keep the official parser/transforms/conversation flow, replacing only
        # dataset-specific polygon rasterization with the author's GT contract.
        height,width=parsed['masks'].shape[-2:]
        masks=torch.stack([torch.from_numpy(dr_mask(
            [[(a,b) for a,b in zip(poly[::2],poly[1::2])] for poly in obj],
            width,height)) for obj in ann_info['mask']],dim=0)
        parsed['masks']=masks
        if len(questions)!=len(answers) or len(questions)!=len(masks):
            raise ValueError('DRSeg data/GT mismatch: '+record_id)
        conversation=[]
        for i,(q,answer) in enumerate(zip(questions,answers)):
            if not isinstance(answer,str) or not answer.strip():
                raise ValueError('Missing DRSeg answer: '+record_id)
            # Six original DRSeg train answers are plain text without CoT;
            # preserve them as released, never invent synthetic reasoning.
            # Train correct DRSeg reasoning and segmentation from one response.
            user=(self.begin_str if i==0 else '') + q
            assistant=answer.strip()+'\n[SEG]'
            conversation.extend([
                {'from':'human','value':user},
                {'from':'gpt','value':assistant}
            ])
        parsed['conversations']=conversation
        return parsed

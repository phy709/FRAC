from mmengine.hooks import (DistSamplerSeedHook, IterTimerHook,
                            LoggerHook, ParamSchedulerHook)
from frac.sft.checkpoint import DataPassCheckpointHook
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from torch.optim import AdamW
from transformers import AutoTokenizer, Qwen3VLProcessor

from xtuner.dataset.samplers import LengthGroupedSampler
from xtuner.engine.runner import TrainLoop
from xtuner.utils import PROMPT_TEMPLATE

from third_parts.mmdet.models.losses import DiceLoss, CrossEntropyLoss
from peft import LoraConfig

from projects.sa2va.models import Sa2VAModel, Sam3TrackerTrainRunner, DirectResize
from projects.sa2va.datasets import sa2va_collect_fn
from projects.sa2va.datasets.data_utils import ConcatDatasetSa2VA
from projects.sa2va.models.mllm.qwen3vl import Qwen3VL
from frac.sft.rislad_adapter import RISLADSa2VAFinetuneDataset as Sa2VAFinetuneDataset


def _load_env(key, default):
    try:
        with open('.env') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and \
                        line.split('=', 1)[0].strip() == key:
                    return line.split('=', 1)[1].strip()
    except OSError:
        pass
    return default


path = _load_env('FRAC_QWEN_BASE', 'weights/qwen3vl_base')
pretrained_pth = _load_env('FRAC_PRETRAINED_PTH', 'weights/sa2va_sam3_converted.pth')
sam3_img_size = int(_load_env('SA2VA_SAM3_IMG_SIZE', '1008'))
sam3_ckpt = _load_env('SA2VA_SAM3_PATH', 'sam3.pt')

template = "qwen_chat"
prompt_template = PROMPT_TEMPLATE.qwen_chat
max_length = 8192

batch_size = 1
accumulative_counts = 8
dataloader_num_workers = 0
max_epochs = 10
optim_type = AdamW
lr = 4e-5
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1
warmup_ratio = 0.05

special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>']

tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

extra_image_processor = dict(
    type=DirectResize,
    target_length=sam3_img_size,
)

model = dict(
    type=Sa2VAModel,
    training_bs=batch_size,
    grounding_img_size=sam3_img_size,
    special_tokens=special_tokens,
    pretrained_pth=pretrained_pth,
    loss_sample_points=True,
    frozen_sam2_decoder=False,
    arch_type='qwen',
    mllm=dict(
        type=Qwen3VL,
        model_path=path,
        freeze_llm=True,
        freeze_visual_encoder=True,
        llm_lora=dict(
            type=LoraConfig,
            r=128,
            lora_alpha=256,
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM',
            modules_to_save=['lm_head', 'embed_tokens'],
            target_modules=None,
        ),
    ),
    tokenizer=tokenizer,
    grounding_encoder=dict(
        type=Sam3TrackerTrainRunner,
        ckpt_path=sam3_ckpt,
        load_checkpoint=False,
    ),
    loss_mask=dict(
        type=CrossEntropyLoss,
        use_sigmoid=True,
        reduction='mean',
        loss_weight=2.0),
    loss_dice=dict(
        type=DiceLoss,
        use_sigmoid=True,
        activate=True,
        reduction='mean',
        naive_dice=True,
        eps=1.0,
        loss_weight=0.5)
)

sa2va_default_dataset_configs = dict(
    tokenizer=tokenizer,
    special_tokens=special_tokens,
    extra_image_processor=extra_image_processor,
    prompt_template=prompt_template,
    max_length=max_length,
    arch_type='qwen',
    preprocessor=dict(
        type=Qwen3VLProcessor.from_pretrained,
        pretrained_model_name_or_path=path,
        trust_remote_code=True,
    )
)

train_dataset = dict(
    type=ConcatDatasetSa2VA,
    datasets=[
        dict(type=Sa2VAFinetuneDataset,
             name='RIS-LAD',
             data_root=_load_env('FRAC_SFT_DATA', 'data/RIS-LAD/sft/'),
             data_prefix=dict(img_path='images/'),
             ann_file='annotations.json', serialize_data=False, repeats=1,
             **sa2va_default_dataset_configs),
    ],
)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    dataset=train_dataset,
    sampler=dict(
        type=LengthGroupedSampler,
        length_property='modality_length',
        per_device_batch_size=batch_size * accumulative_counts),
    collate_fn=dict(type=sa2va_collect_fn)
)

optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale='dynamic',
    dtype='bfloat16'
)

param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=warmup_ratio * max_epochs,
        convert_to_iter_based=True),
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=warmup_ratio * max_epochs,
        end=max_epochs,
        convert_to_iter_based=True)
]

train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

custom_hooks = []

default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
    param_scheduler=dict(type=ParamSchedulerHook),
    checkpoint=dict(
        type=DataPassCheckpointHook,
        save_optimizer=True,
        by_epoch=False,
        interval=1,
        max_keep_ckpts=-1),
    sampler_seed=dict(type=DistSamplerSeedHook),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

visualizer = None
log_level = 'INFO'
load_from = None
resume = False
log_processor = dict(by_epoch=False)
randomness = dict(seed=42, deterministic=False)
work_dir = _load_env('FRAC_SFT_OUTPUT', 'work/sft')

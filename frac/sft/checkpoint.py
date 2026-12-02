"""Checkpoint at each complete data pass."""
from mmengine.hooks import CheckpointHook

class DataPassCheckpointHook(CheckpointHook):
    def __init__(self, **kwargs):
        kwargs.update(by_epoch=False, interval=1, filename_tmpl="epoch_{}.pth",
                      max_keep_ckpts=-1, save_optimizer=True)
        super().__init__(**kwargs)
        self.steps = None

    def before_train(self, runner):
        super().before_train(runner)
        self.steps = len(runner.train_loop.dataloader)
        if self.steps <= 0 or runner.max_iters % self.steps:
            raise ValueError("Invalid data-pass schedule")

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        iteration = runner.iter + 1
        if iteration % self.steps == 0:
            self._save_checkpoint_with_step(
                runner, iteration // self.steps,
                meta=dict(epoch=runner.epoch, iter=iteration,
                          virtual_epoch=iteration // self.steps,
                          iters_per_epoch=self.steps))

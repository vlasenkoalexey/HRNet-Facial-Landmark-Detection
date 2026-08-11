# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Created by Tianheng Cheng(tianhengcheng@gmail.com)
# ------------------------------------------------------------------------------

import os
import pprint
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lib.models as models
from lib.config import config, update_config
from lib.datasets import get_dataset
from lib.core import function
from lib.utils import utils


def parse_args():

    parser = argparse.ArgumentParser(description='Train Face Alignment')

    parser.add_argument('--cfg', help='experiment configuration filename',
                        required=True, type=str)
    parser.add_argument('--device', help="override cfg.DEVICE ('cuda' | 'tpu' | 'cpu')",
                        default=None, type=str)

    args = parser.parse_args()
    update_config(config, args)
    return args


def main():

    args = parse_args()

    logger, final_output_dir, tb_log_dir = \
        utils.create_logger(config, args.cfg, 'train')

    logger.info(pprint.pformat(args))
    logger.info(pprint.pformat(config))

    device = utils.get_device(config)

    # torchrun sets WORLD_SIZE; a single-process run leaves it unset.
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    is_dist = world_size > 1
    if is_dist:
        # 'tpu_dist' is registered by torch_tpu, which get_device() imported.
        dist.init_process_group(backend='tpu_dist' if device.type == 'tpu' else 'nccl')
        rank = dist.get_rank()
    else:
        rank = 0

    if device.type == 'cuda':
        cudnn.benchmark = config.CUDNN.BENCHMARK
        cudnn.determinstic = config.CUDNN.DETERMINISTIC
        cudnn.enabled = config.CUDNN.ENABLED

    model = models.get_face_alignment_net(config)

    # copy model files
    writer_dict = {
        'writer': SummaryWriter(log_dir=tb_log_dir),
        'train_global_steps': 0,
        'valid_global_steps': 0,
    }

    gpus = list(config.GPUS)
    # DataParallel is the only path that SPLITS one loader batch across devices,
    # so it is the only one where the loader batch is per-device x count. A single
    # device loads its own batch; under DDP each rank has its own loader.
    batch_scale = len(gpus) if (device.type == 'cuda' and not is_dist) else 1
    if is_dist:
        # DDP takes no device_ids on TPU: each process owns exactly one chip.
        model = DDP(model.to(device))
    elif device.type == 'cuda':
        model = nn.DataParallel(model, device_ids=gpus).cuda()
    else:
        model = model.to(device)

    # loss
    criterion = torch.nn.MSELoss(size_average=True).to(device)

    optimizer = utils.get_optimizer(config, model)
    best_nme = 100
    last_epoch = config.TRAIN.BEGIN_EPOCH
    if config.TRAIN.RESUME:
        model_state_file = os.path.join(final_output_dir,
                                        'latest.pth')
        if os.path.islink(model_state_file):
            checkpoint = torch.load(model_state_file)
            last_epoch = checkpoint['epoch']
            best_nme = checkpoint['best_nme']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint (epoch {})"
                  .format(checkpoint['epoch']))
        else:
            print("=> no checkpoint found")

    if isinstance(config.TRAIN.LR_STEP, list):
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, config.TRAIN.LR_STEP,
            config.TRAIN.LR_FACTOR, last_epoch-1
        )
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, config.TRAIN.LR_STEP,
            config.TRAIN.LR_FACTOR, last_epoch-1
        )
    dataset_type = get_dataset(config)

    train_dataset = dataset_type(config, is_train=True)
    train_sampler = DistributedSampler(train_dataset) if is_dist else None

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.TRAIN.BATCH_SIZE_PER_GPU*batch_scale,
        shuffle=config.TRAIN.SHUFFLE and train_sampler is None,
        sampler=train_sampler,
        num_workers=config.WORKERS,
        pin_memory=config.PIN_MEMORY)

    val_loader = DataLoader(
        dataset=dataset_type(config,
                             is_train=False),
        batch_size=config.TEST.BATCH_SIZE_PER_GPU*batch_scale,
        shuffle=False,
        num_workers=config.WORKERS,
        pin_memory=config.PIN_MEMORY
    )

    for epoch in range(last_epoch, config.TRAIN.END_EPOCH):
        lr_scheduler.step()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        function.train(config, train_loader, model, criterion,
                       optimizer, epoch, writer_dict)

        # Evaluate on one rank against the undivided val set: the ranks hold
        # identical weights after DDP's gradient all-reduce, so sharding the
        # val set and reducing the metric would only restate the same number.
        if rank == 0:
            nme, predictions = function.validate(config, val_loader,
                                                 getattr(model, 'module', model),
                                                 criterion, epoch, writer_dict)

            is_best = nme < best_nme
            best_nme = min(nme, best_nme)

            logger.info('=> saving checkpoint to {}'.format(final_output_dir))
            print("best:", is_best)
            utils.save_checkpoint(
                {"state_dict": model,
                 "epoch": epoch + 1,
                 "best_nme": best_nme,
                 "optimizer": optimizer.state_dict(),
                 }, predictions, is_best, final_output_dir, 'checkpoint_{}.pth'.format(epoch))
        if is_dist:
            dist.barrier()

    if rank == 0:
        final_model_state_file = os.path.join(final_output_dir,
                                              'final_state.pth')
        logger.info('saving final model state to {}'.format(
            final_model_state_file))
        torch.save(getattr(model, 'module', model).state_dict(), final_model_state_file)
        writer_dict['writer'].close()
    if is_dist:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()











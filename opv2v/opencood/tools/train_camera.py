import argparse
import os
import statistics

import torch
import tqdm
from torch.utils.data import DataLoader
try:
    from tensorboardX import SummaryWriter
except ModuleNotFoundError:
    try:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            from torch.utils.tensorboard import SummaryWriter
    except Exception:
        class SummaryWriter:
            def __init__(self, *args, **kwargs):
                pass

            def add_scalar(self, *args, **kwargs):
                pass

            def close(self):
                pass
from torch.utils.data import DataLoader, DistributedSampler

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.tools import multi_gpu_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools.train_utils import OPV2VSegEvaluator

def train_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", type=str, required=True,
                        help='data generation yaml file needed ')
    parser.add_argument('--model_dir', default='',
                        help='Continued training path')
    parser.add_argument("--half", action='store_true',
                        help="whether train with half precision")
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    parser.add_argument('--seed', default=0, type=int,
                        help='seed for training')
    parser.add_argument('--epoch_id', default=-1, type=int,help='epoch id')
    parser.add_argument('--log_path', default=None, type=str)
    parser.add_argument('--load_pretrain_path', default=None, type=str) 
    opt = parser.parse_args()
    return opt


def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)
     
    # save opt parameters to yaml hypes
    hypes['train_params']['opt'] = vars(opt)
    
    multi_gpu_utils.init_distributed_mode(opt)

    print('-----------------Seed Setting----------------------')
    seed = train_utils.init_random_seed(None if opt.seed == 0 else opt.seed)
    hypes['train_params']['seed'] = seed
    print('Set seed to %d' % seed)
    train_utils.set_random_seed(seed)

    print('-----------------Dataset Building------------------')

    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True, validate=False)
    opencood_val_dataset = build_dataset(hypes, visualize=False, train=False, validate=True)
    
    if opt.distributed:
        sampler_train = DistributedSampler(opencood_train_dataset)
        sampler_val = DistributedSampler(opencood_val_dataset, shuffle=False)

        batch_sampler_train = torch.utils.data.BatchSampler(
            sampler_train, hypes['train_params']['batch_size'], drop_last=True)

        train_loader = DataLoader(opencood_train_dataset,
                                  batch_sampler=batch_sampler_train,
                                  num_workers=2,
                                  collate_fn=opencood_train_dataset.collate_batch)
        val_loader = DataLoader(opencood_val_dataset,
                                sampler=sampler_val,
                                num_workers=2,
                                collate_fn=opencood_train_dataset.collate_batch,
                                drop_last=False)
    else:
        train_loader = DataLoader(opencood_train_dataset,
                                  batch_size=hypes['train_params'][
                                      'batch_size'],
                                  num_workers=0,
                                  collate_fn=opencood_train_dataset.collate_batch,
                                  shuffle=True,
                                  pin_memory=False,
                                  drop_last=True)
        val_loader = DataLoader(opencood_val_dataset,
                                batch_size=hypes['train_params']['batch_size'],
                                num_workers=0,
                                collate_fn=opencood_train_dataset.collate_batch,
                                shuffle=False,
                                pin_memory=False,
                                drop_last=True)

    print('---------------Creating Model------------------')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(saved_path,
                                                         model)

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes, opt.log_path)
        if opt.load_pretrain_path:
            # load single-agent pre-train weights
            assert os.path.isfile(opt.load_pretrain_path), "Error: no checkpoint in the path %s" % opt.load_pretrain_path
            checkpoint = torch.load(opt.load_pretrain_path, map_location='cpu')
            model.load_state_dict(checkpoint, strict=False)
            print("Load pre-train weights from %s" % opt.load_pretrain_path)

    # we assume gpu is necessary
    model.to(device)
    model_without_ddp = model
    sync_bn = hypes['train_params'].get('sync_batchnorm', False)
    if opt.distributed:
        if sync_bn:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = \
            torch.nn.parallel.DistributedDataParallel(model,
                                                      device_ids=[opt.gpu],
                                                      find_unused_parameters=True)
        model_without_ddp = model.module

    # define the loss
    criterion = train_utils.create_loss(hypes)

    # optimizer setup
    optimizer = train_utils.setup_optimizer(hypes, model_without_ddp)


    # record training
    writer = SummaryWriter(saved_path)
    
    evaluator = OPV2VSegEvaluator(hypes, writer, saved_path)

    # half precision training
    if opt.half:
        scaler = torch.cuda.amp.GradScaler()

    # lr scheduler setup
    epoches = hypes['train_params']['epoches']
    num_steps = len(train_loader)
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer, num_steps)

    print('Training start with num steps of %d' % num_steps)
    # used to help schedule learning rate
    for epoch in range(init_epoch, max(epoches, init_epoch)):

        for param_group in optimizer.param_groups:
            print('learning rate %.7f' % param_group["lr"])

        if opt.distributed:
            sampler_train.set_epoch(epoch)

        pbar2 = tqdm.tqdm(total=len(train_loader), leave=True)

        for i, batch_data in enumerate(train_loader):
            # the model will be evaluation mode during validation
            model.train()
            model.zero_grad()
            optimizer.zero_grad()

            batch_data = train_utils.to_device(batch_data, device)

            if not opt.half:
                output_dict = model(batch_data['ego'])
                # first argument is always your output dictionary,
                # second argument is always your label dictionary.
                batch_data['ego']['gt_static'] = output_dict.get('gt_static', batch_data['ego']['gt_static'])
                final_loss = criterion(output_dict,
                                       batch_data['ego'])
            else:
                with torch.cuda.amp.autocast():
                    output_dict = model(batch_data['ego'])
                    final_loss = criterion(output_dict, batch_data['ego'])

            criterion.logging(epoch, i, len(train_loader), writer,
                              pbar=pbar2)
            pbar2.update(1)

            # update the lr to tensorboard
            for lr_idx, param_group in enumerate(optimizer.param_groups):
                writer.add_scalar('lr_%d' % lr_idx, param_group["lr"],
                                  epoch * num_steps + i)

            if not opt.half:
                final_loss.backward()
                optimizer.step()
            else:
                scaler.scale(final_loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if hasattr(scheduler, 'step_update'):
                # for lr scheduler from timm
                scheduler.step_update(epoch * num_steps + i)
            else:
                # for lr scheduler from torch.optim.lr_scheduler
                scheduler.step()

        if epoch % hypes['train_params']['eval_freq'] == 0:
            with torch.no_grad():
                for i, batch_data in enumerate(val_loader):
                    model.eval()

                    batch_data = train_utils.to_device(batch_data, device)
                    
                    output_dict = model(batch_data['ego'])
                    batch_data['ego']['gt_static'] = output_dict.get('gt_static', batch_data['ego']['gt_static'])
                    final_loss = criterion(output_dict,
                                           batch_data['ego'])

                    if hasattr(opencood_val_dataset, 'post_process'):
                        output_dict = \
                            opencood_val_dataset.post_process(batch_data,
                                                            output_dict)
                    
                    # record the evaluation iou and loss                    
                    evaluator.update_statistic(output_dict, batch_data, final_loss.item())
                    
                    if hasattr(hypes['train_params'], 'vis_freq_iter') and \
                            i % hypes['train_params']['vis_freq_iter'] != 0:
                        continue
                    # save visualization for val data
                    evaluator.visualize(batch_data, output_dict, i, epoch, split='train')
                
                # print and log the evaluation result for current epoch
                evaluator.log_statistic(epoch)

        if epoch % hypes['train_params']['save_freq'] == 0:
            torch.save(model_without_ddp.state_dict(),
                       os.path.join(saved_path,
                                    'net_epoch%d.pth' % (epoch + 1)))

        if hasattr(opencood_train_dataset, 'reinitialize'):
            opencood_train_dataset.reinitialize()


if __name__ == '__main__':
    main()

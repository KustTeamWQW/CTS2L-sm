import os
import torch
from datetime import datetime

from utils.train_eval import train_one_epoch, val_one_epoch, get_model, get_optimizer, get_criterion, create_lr_scheduler
from datasets.common import get_dataloader

import argparse
import importlib.util
import shutil

def main(config, config_path):
    data_loader_train = get_dataloader(config.train_path_file, 
                                       config.prefix_dir, 
                                       True, 
                                       config.train_bs, 
                                       config.train_nw,
                                       config.in_c)
    data_loader_val = get_dataloader(config.val_path_file, 
                                       config.prefix_dir, 
                                       False, 
                                       config.val_bs, 
                                       config.val_nw,
                                       config.in_c)
    model = get_model(config.model_name, 
                      config.in_c,
                      config.num_classes,
                      pretrain=config.is_resume, 
                      path=config.ckpt_path, 
                      config=config)
    optimizer = get_optimizer(config.optimizer_name, 
                              [p for p in model.parameters() if p.requires_grad], 
                              config.lr, 
                              config.weight_decay, 
                              config.momentum)

    device = config.device if torch.cuda.is_available() else 'cpu'
    model.to(device)
    criterion = get_criterion(config.criterion, weight=config.loss_weight)
    if config.warm_up:
        scheduler = create_lr_scheduler(optimizer, len(data_loader_train), config.epochs, warmup=True, warmup_epochs=config.warm_epochs)
    elif config.scheduler_name is None:
        scheduler = None
    # else:
    #     # scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[70,180,250], gamma=0.5)
    #     pass

    now = datetime.now()
    formatted_now = now.strftime("%Y-%m-%d-%H-%M")

    work_dirs = [
        os.path.join('./work_dir'),
        os.path.join('./work_dir', config.data_name),
        os.path.join('./work_dir', config.data_name, config.model_name),
        os.path.join('./work_dir', config.data_name, config.model_name, formatted_now),
        os.path.join('./work_dir', config.data_name, config.model_name, formatted_now, 'checkpoints'),
    ]
    for work_dir in work_dirs:
        if not os.path.exists(work_dir):
            os.makedirs(work_dir)
    shutil.copyfile(config_path, os.path.join(work_dirs[3], 'config.py'))


    min_val_mean_loss = config.min_val_mean_loss
    for epoch in range(config.start_epoch, config.epochs):
        current_lr = round(optimizer.param_groups[0]['lr'], 12)
        train_mean_loss = train_one_epoch(model, criterion, optimizer, scheduler, data_loader_train, device, epoch)
        val_mean_loss,val_info = val_one_epoch(model, criterion, data_loader_val, config.num_classes, device, epoch)
        with open(os.path.join(work_dirs[3], 'log.txt'), mode='a') as f:
            f.write( 'epoch: {}, lr: {}, train_mean_loss: {}, val_mean_loss: {}, oa: {}, ca: {}, kappa: {}\n'.format( epoch, current_lr, train_mean_loss, val_mean_loss, val_info['acc'], val_info['precision'], val_info['kappa']) )

        if val_mean_loss < min_val_mean_loss:
            min_val_mean_loss = val_mean_loss
            torch.save(model.state_dict(), os.path.join(work_dirs[4], 'best.pth'))
        if epoch%20 == 0:
            torch.save(model.state_dict(), os.path.join(work_dirs[4], 'epoch-{}.pth'.format(epoch)))


def load_config(config_path):
    spec = importlib.util.spec_from_file_location("config", config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train model.')
    parser.add_argument('--config', type=str, default='config', help='Configuration file name')
    args = parser.parse_args()
    config = load_config(args.config)

    main(config, args.config)

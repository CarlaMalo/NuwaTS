from data_provider.data_loader_imputation import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader,Dataset_PEMS
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader
from data_provider.data_fusion import load_dataset_dataloader # All-in-one data loader
from data_provider.data_loader_forecasting import Dataset_ETT_hour as Forecasting_Dataset_ETT_hour
from data_provider.data_loader_forecasting import Dataset_ETT_minute as Forecasting_Dataset_ETT_minute
from data_provider.data_loader_forecasting import Dataset_Custom as Forecasting_Dataset_Custom
import torch
import numpy as np
import random

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'pems':Dataset_PEMS,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'ETTh1_forecasting':Forecasting_Dataset_ETT_hour,
    'ETTh2_forecasting': Forecasting_Dataset_ETT_hour,
    'ETTm1_forecasting': Forecasting_Dataset_ETT_minute,
    'ETTm2_forecasting': Forecasting_Dataset_ETT_minute,
    'custom_forecasting':Forecasting_Dataset_Custom
}

def seed_worker(worker_id):
    # Set random seed for each worker
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    
    # Create a generator for reproducible shuffling. Seed it from the current
    # global torch initial seed so its behaviour follows torch.manual_seed()
    g = torch.Generator()
    try:
        g.manual_seed(torch.initial_seed() % (2**32))
    except Exception:
        # fallback to a fixed seed if initial_seed is not available
        g.manual_seed(2023)

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        if args.task_name == 'anomaly_detection' or args.task_name == 'classification':
            batch_size = args.batch_size
        else:
            batch_size = args.batch_size  # bsz=1 for evaluation
        freq = args.freq
    else:
        shuffle_flag = True # must set to False when fewshot
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            generator=g if shuffle_flag else None,
            worker_init_fn=seed_worker if args.num_workers > 0 else None)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len),
            generator=g if shuffle_flag else None,
            worker_init_fn=seed_worker if args.num_workers > 0 else None
        )
        return data_set, data_loader

    elif args.task_name == 'allinone':
        if flag=='val':
            batch_size = batch_size*4
        data_set,data_loader = load_dataset_dataloader(input_length=args.seq_len,horizon=args.pred_len,batch_size=batch_size,num_workers=8,channel_group=1,flag=flag,origin_missrate=args.origin_missrate)
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            generator=g if shuffle_flag else None,
            worker_init_fn=seed_worker if args.num_workers > 0 else None)
        return data_set, data_loader

from lightning.pytorch.callbacks import ModelCheckpoint, DeviceStatsMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from lightning import Trainer
from scipy.io import loadmat
import torch
import glob
import os

def create_trainer_v1(args):
    load_version = 0 if args.resume else None
    if args.mode == 'train':
        mat_path_files = glob.glob(os.path.join(args.data_path, args.scname_val, args.mat_ext, '*.mat'))
        cur_fix = args.series if args.series in ['R2D2', 'R3D3'] else ''
        if len(mat_path_files) > 0 and ('a_expo' in loadmat(mat_path_files[0]) or 'expo_factor' in loadmat(mat_path_files[0])):
            monitor = "val_logSNR_epoch"
            filename = cur_fix+"{epoch:02d}-{val_logSNR_epoch:.2f}"
        else:
            monitor = "val_SNR_epoch"
            filename = cur_fix+"{epoch:02d}-{val_SNR_epoch:.2f}"
        checkpoint_callback = [ModelCheckpoint(monitor=monitor, dirpath=args.exp_dir / "checkpoints",
                                            filename=filename, save_top_k=10, mode="max")]
        logger = TensorBoardLogger(save_dir=args.exp_dir, version=load_version)
        num_epochs = args.num_epochs
        enable_progress_bar=True
    elif 'test' in args.mode:
        logger = False
        enable_progress_bar=False
        checkpoint_callback = []
        num_epochs = 0
    # if torch.backends.mps.is_available():
    #     return Trainer(
    #         logger=logger,
    #         max_epochs=num_epochs,
    #         devices=args.gpus,
    #         num_nodes=args.nodes,
    #         strategy='ddp',
    #         val_check_interval=1.,
    #         accelerator="mps",
    #         callbacks=checkpoint_callback,
    #         enable_progress_bar=enable_progress_bar
    #     )
    if torch.cuda.is_available():
        return Trainer(
            logger=logger,
            max_epochs=num_epochs,
            devices=args.gpus,
            num_nodes=args.nodes,
            strategy='ddp',
            val_check_interval=1.,
            accelerator="gpu",
            callbacks=checkpoint_callback,
            enable_progress_bar=enable_progress_bar
        )
    else:
        print('CUDA is not available. Using CPU.')
        return Trainer(
            logger=logger,
            max_epochs=num_epochs,
            val_check_interval=1.,
            accelerator="cpu",
            callbacks=checkpoint_callback,
            enable_progress_bar=enable_progress_bar,
            devices=1,

        )

def create_trainer(args):
    load_version = 0 if args.resume else None
    if args.mode == 'train':
        mat_path_files = glob.glob(os.path.join(args.data_path, args.scname_val, args.mat_ext, '*.mat'))
        cur_fix = args.series if args.series in ['R2D2', 'R3D3'] else ''
        if len(mat_path_files) > 0 and ('a_expo' in loadmat(mat_path_files[0]) or 'expo_factor' in loadmat(mat_path_files[0])):
            monitor = "val_logSNR_epoch"
            iter_tag = f"_N{args.num_iter}"  # e.g. _N3
            filename = cur_fix+"{epoch:02d}-{val_logSNR_epoch:.2f}"+iter_tag
            layer_tag = f"_{args.layers}L" if args.series == 'R3D3' else ''  # e.g. _3L
            # Replace the prefix cur_fix (R2D2 / R3D3) with a fuller prefix
            filename = filename.replace(cur_fix, f"{cur_fix}{layer_tag}")
        else:
            monitor = "val_SNR_epoch"
            iter_tag = f"_N{args.num_iter}"  # e.g. _N3
            filename = cur_fix+"{epoch:02d}-{val_SNR_epoch:.2f}"+iter_tag
            layer_tag = f"_{args.layers}L" if args.series == 'R3D3' else ''  # e.g. _3L
            # Replace the prefix cur_fix (R2D2 / R3D3) with a fuller prefix
            filename = filename.replace(cur_fix, f"{cur_fix}{layer_tag}")
        device_stats = DeviceStatsMonitor()
        checkpoint_callback = [ModelCheckpoint(monitor=monitor, dirpath=args.exp_dir / "checkpoints",
                                            filename=filename, save_top_k=4, mode="max"),
                                            device_stats
      ]
        logger = TensorBoardLogger(save_dir=args.exp_dir, version=load_version)
        num_epochs = args.num_epochs
        enable_progress_bar=True
    elif 'test' in args.mode:
        logger = False
        enable_progress_bar=False
        checkpoint_callback = []
        num_epochs = 0
    # if torch.backends.mps.is_available():
    #     return Trainer(
    #         logger=logger,
    #         max_epochs=num_epochs,
    #         devices=args.gpus,
    #         num_nodes=args.nodes,
    #         strategy='ddp',
    #         val_check_interval=1.,
    #         accelerator="mps",
    #         callbacks=checkpoint_callback,
    #         enable_progress_bar=enable_progress_bar
    #     )
    if torch.cuda.is_available():
        return Trainer(
            logger=logger,
            max_epochs=num_epochs,
            devices=args.gpus,
            num_nodes=args.nodes,
            strategy='ddp',
            val_check_interval=1.,
            accelerator="gpu",
            precision=args.precision if hasattr(args, 'precision') else "32",
            callbacks=checkpoint_callback,
            enable_progress_bar=enable_progress_bar
        )
    else:
        print('CUDA is not available. Using CPU.')
        return Trainer(
            logger=logger,
            max_epochs=num_epochs,
            val_check_interval=1.,
            accelerator="cpu",
            precision=args.precision if hasattr(args, 'precision') else "32",
            callbacks=checkpoint_callback,
            enable_progress_bar=enable_progress_bar,
            devices=1,

        )

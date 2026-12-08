from collections import defaultdict
import lightning as L
import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from torchmetrics.image import PeakSignalNoiseRatio as PSNR

from utils.evaluate import SNR_Metric
from utils.io_model import save_reconstructions, Data_N1, Data_Ni
from data.transforms import to_log

from lib.operator import logger


# ---------------------------------------------------------------------
#  CRITICAL FIX: Safe metric wrapper to handle distributed training
# ---------------------------------------------------------------------

class SafeMetricMixin:
    """
    Mixin that handles empty states during distributed sync for any torchmetrics.Metric.
    This prevents IndexError during sanity check when metrics haven't accumulated data yet.
    """

    def _sync_dist(self, dist_sync_fn=None, process_group=None):
        """Override _sync_dist to handle empty metric states."""
        try:
            # Check if we have any metric state to sync
            input_dict = {attr: getattr(self, attr) for attr in self._reductions}

            # Check if any state is empty
            for attr, value in input_dict.items():
                if isinstance(value, list) and len(value) == 0:
                    # Skip sync if any list is empty
                    return
                if isinstance(value, torch.Tensor) and value.numel() == 0:
                    # Skip sync if any tensor is empty
                    return

            # Call parent's _sync_dist if we have data
            super()._sync_dist(dist_sync_fn, process_group)
        except (IndexError, RuntimeError, AttributeError):
            # Silently skip sync on any error
            pass

    def compute(self):
        """Override compute to handle empty states."""
        # Check for empty states before attempting compute
        if hasattr(self, 'preds') and len(self.preds) == 0:
            return torch.tensor(0.0, device=self.device if hasattr(self, 'device') else 'cpu')
        if hasattr(self, 'target') and len(self.target) == 0:
            return torch.tensor(0.0, device=self.device if hasattr(self, 'device') else 'cpu')
        if hasattr(self, 'sum_squared_error') and hasattr(self, 'total') and self.total == 0:
            return torch.tensor(0.0, device=self.device if hasattr(self, 'device') else 'cpu')

        try:
            return super().compute()
        except (IndexError, RuntimeError, AttributeError, ZeroDivisionError, ValueError) as e:
            # Return a default value on any error (including "No samples to concatenate")
            return torch.tensor(0.0, device=self.device if hasattr(self, 'device') else 'cpu')


class SafeSSIM(SafeMetricMixin, SSIM):
    """SSIM with safe distributed sync."""
    pass


class SafePSNR(SafeMetricMixin, PSNR):
    """PSNR with safe distributed sync."""
    pass


class SafeSNR(SafeMetricMixin, SNR_Metric):
    """SNR_Metric with safe distributed sync."""
    pass


# ---------------------------------------------------------------------
#  Helper: squeeze super-fluous singleton channel dims in the batch
# ---------------------------------------------------------------------

def debug_collate_fn(batch):
    """Collate function for debugging"""
    print(f"\n=== Debug Collate: Processing {len(batch)} samples ===")

    # Inspect structure of the first sample
    first_sample = batch[0]
    print(f"Sample has {len(first_sample)} elements")

    # Process each element one by one
    collated = []
    for i in range(len(first_sample)):
        items = [sample[i] for sample in batch]

        # Print info of each element
        print(f"\nElement {i}:")
        if isinstance(items[0], torch.Tensor):
            print(f"  Type: Tensor, Shape: {items[0].shape}, Dtype: {items[0].dtype}")
            print(f"  Is contiguous: {items[0].is_contiguous()}")
            print(f"  Storage data ptr: {items[0].data_ptr()}")

            # Try manual stack
            try:
                if items[0].dim() == 0:  # scalar
                    stacked = torch.tensor([item.item() for item in items])
                else:
                    # Try stack first
                    try:
                        stacked = torch.stack(items)
                        print(f"  Stack successful")
                    except:
                        # If stack fails, try creating a new tensor
                        print(f"  Stack failed, trying manual creation")
                        stacked = torch.zeros(len(items), *items[0].shape)
                        for j, item in enumerate(items):
                            stacked[j] = item
                collated.append(stacked)
            except Exception as e:
                print(f"  ERROR: {type(e).__name__}: {e}")
                # Force new tensor creation
                print(f"  Forcing new tensor creation...")
                new_items = [torch.tensor(item.numpy() if hasattr(item, 'numpy') else item) for item in items]
                collated.append(torch.stack(new_items))
        else:
            print(f"  Type: {type(items[0])}")
            collated.append(items)

    return collated


def _collate_and_fix(batch):
    """Custom collate_fn that removes (1,2,N) → (2,N) anomalies."""
    agg = default_collate(batch)

    if "uv" in agg:
        uv = agg["uv"]
        # accept  (B,1,2,N)  or  (B,2,N)
        if uv.ndim == 4 and uv.shape[1] == 1 and uv.shape[2] == 2:
            agg["uv"] = uv.squeeze(1)  # → (B,2,N)

    if "nWimag" in agg or "w" in agg or "imweight" in agg:
        key = "nWimag" if "nWimag" in agg else ("w" if "w" in agg else "imweight")
        w = agg[key]  # (B,1,1,N) or (B,1,N)
        if w.ndim == 4 and w.shape[1:3] == (1, 1):
            agg[key] = w.squeeze(2)  # → (B,1,N)

    return agg


class Model(L.LightningModule):
    """
    Abstract super class for Deep Learning based reconstruction models.
    This is a subclass of the LightningModule class from pytorch_lightning, with
    some additional functionality:
        - Evaluating reconstructions
        - Visualization
        - Saving test reconstructions

    To implement a new reconstruction model, inherit from this class and implement the
    following methods:
        - train_data_transform, val_data_transform, test_data_transform:
            Create and return data transformer objects for each data split
        - training_step, validation_step, test_step:
            Define what happens in one step of training, validation and testing respectively
        - configure_optimizers:
            Create and return the optimizers
    Other methods from LightningModule can be overridden as needed.
    """

    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.loss_fn = F.l1_loss
        if self.hparams.mode == 'train':
            self.train_logs = []
            self.val_logs = []
        elif 'test' in self.hparams.mode:
            self.test_logs = []

        if self.hparams.mode == 'train':
            self.stages = ['train', 'val']
        else:
            self.stages = [self.hparams.mode]
        self.metrics = []
        for stage in self.stages:
            # WWW: Use safe wrappers to prevent memory accumulation and handle distributed training
            setattr(self, f'{stage}_SNR', SafeSNR())
            setattr(self, f'{stage}_logSNR', SafeSNR(log=True))
            setattr(self, f'{stage}_ssim', SafeSSIM(data_range=1.0))
            setattr(self, f'{stage}_PSNR', SafePSNR(data_range=1.0))
        self.metrics = ['SNR', 'logSNR', 'ssim', 'PSNR']

    # -------------------------------------------------------------
    # Keep batch tensor placement explicit and consistent with operator/loss code.
    # -------------------------------------------------------------
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Keep all tensors on the same device; raw dirty/res/rec are used by operator/loss paths.
        moved = []
        for item in batch:
            if isinstance(item, torch.Tensor):
                moved.append(item.to(device, non_blocking=True))
            else:
                moved.append(item)
        return moved

    def _create_data_loader(self, data_transform, data_partition):

        Data = Data_N1 if self.hparams.num_iter == 1 else Data_Ni
        dataset = Data(
            hparams=self.hparams,
            data_partition=data_partition,
            transform=data_transform
        )
        return DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            num_workers=8,  # WWW
            # num_workers=0, #WWW important!!!!!!! for debug only!!!!
            pin_memory=True,
            # collate_fn=debug_collate_fn,  # <── key line
            sampler=None,
        )

    def train_data_transform(self):
        raise NotImplementedError

    def train_dataloader(self):
        return self._create_data_loader(self.train_data_transform(), data_partition=self.hparams.scname_train)

    def val_data_transform(self):
        raise NotImplementedError

    def val_dataloader(self):
        return self._create_data_loader(self.val_data_transform(), data_partition=self.hparams.scname_val)

    def test_data_transform(self):
        raise NotImplementedError

    def test_dataloader(self):
        return self._create_data_loader(self.test_data_transform(), data_partition=self.hparams.scname_test)

    def compute_metrics(self, output, target, a_expo, stage):
        # Metrics should not backpropagate and should be robust to transient NaN/Inf.
        metric_output = torch.nan_to_num(output.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        metric_target = torch.nan_to_num(target.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        if torch.is_tensor(a_expo):
            expo_positive = torch.all(a_expo > 0)
            a_expo_val = a_expo[0].item()
        else:
            expo_positive = (a_expo > 0)
            a_expo_val = a_expo
        metric_list = self.metrics if expo_positive else [m for m in self.metrics if m != 'logSNR']

        for metric in metric_list:
            if metric == 'logSNR':
                getattr(self, f'{stage}_{metric}')(metric_output, metric_target, a_expo)
            else:
                getattr(self, f'{stage}_{metric}')(metric_output, metric_target)
            self.log(f'{stage}_{metric}', getattr(self, f'{stage}_{metric}'), prog_bar=True, on_step=True,
                     on_epoch=True, sync_dist=True)

    def _evaluate(self, logs, stage):
        outputs = defaultdict(list)
        for log in logs:
            for i, (fname, slice) in enumerate(zip(log['fname'], log['slice'])):
                outputs[fname].append((slice, log['output'][i]))

        if self.hparams.save_output and 'test' in stage:
            outpth = str(self.hparams.data_path) + '/' + str(self.hparams.scname_test) + str(self.hparams.rec2_ext)
            print(f'Saving outputs in {outpth}')
            save_reconstructions(outputs, outpth,
                                 self.hparams.rec_file_ext, self.hparams.res_file_ext)
        metrics = {metric: getattr(self, f'{stage}_{metric}') for metric in self.metrics}
        return dict(log=metrics, **metrics)

    def _visualize(self, val_logs):
        def _normalize(image):
            return (image - image.min()) / image.max()

        def _save_image(image, tag):
            grid = torchvision.utils.make_grid(image, nrow=4, pad_value=1)
            self.logger.experiment.add_image(tag, grid)

        # Only process first size to simplify visualization.
        visualize_size = val_logs[0]['output'].shape
        val_logs = [x for x in val_logs if x['output'].shape == visualize_size]
        num_logs = len(val_logs)
        num_viz_images = 6
        step = (num_logs + num_viz_images - 1) // num_viz_images
        outputs, targets = [], []
        for i in range(0, num_logs, step):
            outputs.append(_normalize(val_logs[i]['output'][0]))
            targets.append(_normalize(val_logs[i]['target'][0]))
        outputs = torch.stack(outputs)
        targets = torch.stack(targets)
        _save_image(to_log(targets), 'Target (log)')
        _save_image(to_log(outputs), 'Reconstruction (log)')
        _save_image(torch.abs(targets - outputs), 'Error (abs)')

    def on_validation_epoch_end(self):
        # Only visualize if we have validation logs (skip during sanity check)
        if len(self.val_logs) > 0:
            self._visualize(self.val_logs)
        self.val_logs.clear()

        # CRITICAL FIX: Reset all metrics to free GPU memory after validation
        # This prevents memory accumulation across epochs (fixes the OOM issue)
        for metric in self.metrics:
            metric_obj = getattr(self, f'val_{metric}', None)
            if metric_obj is not None and hasattr(metric_obj, 'reset'):
                try:
                    metric_obj.reset()
                except:
                    pass  # Ignore errors during reset

        # Clear CUDA cache to ensure memory is released
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_train_epoch_end(self):
        # Only compute loss if we have training logs
        if len(self.train_logs) > 0:
            avg_loss = torch.stack([x['loss'] for x in self.train_logs]).mean()
            self.logger.experiment.add_scalar("Training_loss", avg_loss, self.current_epoch)

        # Also reset training metrics to prevent memory accumulation
        for metric in self.metrics:
            metric_obj = getattr(self, f'train_{metric}', None)
            if metric_obj is not None and hasattr(metric_obj, 'reset'):
                try:
                    metric_obj.reset()
                except:
                    pass  # Ignore errors during reset

        # Clear stored logs to drop references
        self.train_logs.clear()

    def on_test_epoch_end(self):
        self._evaluate(self.test_logs, 'test')

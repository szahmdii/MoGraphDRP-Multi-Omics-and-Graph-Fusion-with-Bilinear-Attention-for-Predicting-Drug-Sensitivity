
# trainer.py

import os
import torch
import numpy as np
import logging
from sklearn.metrics import mean_absolute_error, r2_score
from utils.metrics import mse, rmse, pearson, spearman
from config import (
    DEFAULT_LEARNING_RATE, DEFAULT_PATIENCE, DEFAULT_LOG_INTERVAL,
    DEFAULT_NUM_EPOCHS,
    HARD_SAMPLE_STD_FACTOR, HARD_SAMPLE_MODE, HARD_SAMPLE_WEIGHT_FACTOR
)

class TrainerMultiOmics:
    def __init__(
        self, model, train_loader, val_loader, test_loader, device,
        lr=DEFAULT_LEARNING_RATE, log_interval=DEFAULT_LOG_INTERVAL,
        patience=DEFAULT_PATIENCE, output_dir="output",
        hard_sample_mode=HARD_SAMPLE_MODE,
        hard_sample_weight=HARD_SAMPLE_WEIGHT_FACTOR,
        resume=False
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=patience, factor=0.5
        )
        self.loss_fn = torch.nn.MSELoss(reduction='mean')
        self.log_interval = log_interval
        self.patience = patience
        self.output_dir = output_dir

        # Hard-sample settings
        self.hard_mode   = hard_sample_mode
        self.hard_weight = hard_sample_weight
        self.hard_factor = HARD_SAMPLE_STD_FACTOR

        # Prepare hard_samples.csv
        self.hard_file = os.path.join(self.output_dir, "hard_samples.csv")
        if not os.path.exists(self.hard_file):
            with open(self.hard_file, "w") as f:
                f.write("epoch,cell_id,drug_id,squared_error\n")

        # Resume settings
        self.resume = resume
        self.ckpt_path = os.path.join(self.output_dir, "checkpoint.pt")

    def train_epoch(self, epoch):
        self.model.train()
        batch_losses = []
        for batch_idx, data in enumerate(self.train_loader):
            data = data.to(self.device)
            self.optimizer.zero_grad()

            outputs, _ = self.model(data)
            targets    = data.y.view(-1,1).float().to(self.device)
            se         = (outputs - targets).pow(2).view(-1)

            se_cpu = se.detach().cpu().numpy()
            mu, sigma = se_cpu.mean(), se_cpu.std()
            thresh = mu + self.hard_factor * sigma
            hard_idxs = np.where(se_cpu > thresh)[0]

            if len(hard_idxs) > 0:
                with open(self.hard_file, "a") as f:
                    for i in hard_idxs:
                        cid = data.cell_id[i]
                        did = data.drug_id[i]
                        err = se_cpu[i]
                        f.write(f"{epoch},{cid},{did},{err:.6f}\n")

            if self.hard_mode == "ignore":
                mask = torch.tensor(se_cpu <= thresh, device=se.device, dtype=se.dtype)
                se = se * mask
            elif self.hard_mode == "weight":
                mask = torch.tensor(se_cpu > thresh, device=se.device, dtype=se.dtype)
                factor = torch.ones_like(se)
                factor[mask] = self.hard_weight
                se = se * factor

            loss = se.mean()
            loss.backward()
            self.optimizer.step()
            batch_losses.append(loss.item())

        avg_loss = float(np.mean(batch_losses))
        logging.info(f"Epoch {epoch}: avg train loss {avg_loss:.4f}")
        return avg_loss

    def evaluate(self, loader):
        self.model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                out, _ = self.model(data)
                preds.extend(out.cpu().numpy().flatten().tolist())
                labels.extend(data.y.cpu().numpy().flatten().tolist())

        preds = np.array(preds)
        labels = np.array(labels)
        return (
            mse(labels, preds),
            rmse(labels, preds),
            mean_absolute_error(labels, preds),
            r2_score(labels, preds),
            pearson(labels, preds),
            spearman(labels, preds)
        )

    def run(self, epochs=DEFAULT_NUM_EPOCHS):
        start_epoch = 1
        best_val = float('inf')
        no_imp   = 0
        history  = []

        if self.resume and os.path.exists(self.ckpt_path):
            ckpt = torch.load(self.ckpt_path, map_location=self.device)
            self.model.load_state_dict(ckpt['model_state'])
            self.optimizer.load_state_dict(ckpt['optimizer_state'])
            self.scheduler.load_state_dict(ckpt['scheduler_state'])
            best_val = ckpt['best_val']
            no_imp   = ckpt['no_imp']
            start_epoch = ckpt['epoch'] + 1
            history = ckpt.get('history', [])
            logging.info(f"Resuming from epoch {start_epoch}")

        for e in range(start_epoch, epochs + 1):
            tr_loss = self.train_epoch(e)
            val_metrics = self.evaluate(self.val_loader)
            history.append((e, tr_loss, *val_metrics))

            self.scheduler.step(val_metrics[0])
            if val_metrics[0] < best_val:
                best_val = val_metrics[0]
                no_imp   = 0
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.output_dir, "best_model.pt")
                )
                logging.info(f"Epoch {e}: improved val MSE; model saved")
            else:
                no_imp += 1
                logging.info(f"Epoch {e}: no improvement ({no_imp}/{self.patience})")
                if no_imp >= self.patience:
                    logging.info(f"Early stopping at epoch {e}")
                    break

            # save checkpoint after every epoch
            torch.save({
                'epoch':           e,
                'model_state':     self.model.state_dict(),
                'optimizer_state': self.optimizer.state_dict(),
                'scheduler_state': self.scheduler.state_dict(),
                'best_val':        best_val,
                'no_imp':          no_imp,
                'history':         history
            }, self.ckpt_path)

        # Final test eval
        self.model.load_state_dict(torch.load(
            os.path.join(self.output_dir, "best_model.pt")
        ))
        test_metrics = self.evaluate(self.test_loader)
        logging.info(
            "Test Results: MSE=%.4f RMSE=%.4f MAE=%.4f R2=%.4f PCC=%.4f SCC=%.4f",
            *test_metrics
        )
        return history, test_metrics
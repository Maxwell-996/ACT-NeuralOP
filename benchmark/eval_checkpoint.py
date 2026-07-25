"""Unified checkpoint evaluator for the ACT-NeuralOP benchmark.

Rebuilds a model, loads a checkpoint, and runs the trainer's ``validation_loop`` on a
dataset's test split — single-step and (optionally) full-trajectory rollout — reporting
MSE / NRMSE / VRMSE in physical units, using the exact same pipeline as training so
numbers are directly comparable across models.

Works for any registered Well dataset (ns, darcy, ...) and any model in
``benchmark.models``. Handles the common gotchas we hit:

* ``--max-disp``: ACT-FNO warp scale. Checkpoints trained with the legacy
  ``MultiHeadWarpBlock`` used ``max_disp=0.5``; the current ``ACTFNO`` default (``None``)
  is a one-cell bound (~0.0157 at 128x128) that mis-scales a loaded warp. Default here is
  0.5. Irrelevant when ``--no-act``.
* ``--remap-deformers``: legacy ACT-FNO checkpoints name warp blocks ``model.deformers.*``;
  current code uses ``model.act_blocks.*``. Enable to rename on load.
* ``--no-rollout``: steady-state datasets (e.g. darcy, 1->1) have no meaningful rollout.

Examples (from ACT-NeuralOP/):
    # ns pretrained ACT-FNO (legacy naming, needs remap)
    python benchmark/eval_checkpoint.py --ckpt ../ns_incom_128_T50_ckpts/act_fno_ckpt.pt \
        --dataset ns --n-steps-input 4 --model ACTFNO --use-act --max-disp 0.5 --remap-deformers

    # ns pretrained FNO
    python benchmark/eval_checkpoint.py --ckpt ../ns_incom_128_T50_ckpts/fno_ns_ckpt.pt \
        --dataset ns --n-steps-input 4 --model ACTFNO --no-act

    # our darcy ACT-FNO (steady-state, no rollout)
    python benchmark/eval_checkpoint.py \
        --ckpt experiments/darcy-act_fno_darcy-ACTFNO-0.0005/20260725_210636/checkpoints/recent.pt \
        --dataset darcy --n-steps-input 1 --model ACTFNO --use-act --max-disp 0.5 --no-rollout
"""

import argparse
import os.path as osp
import sys

PROJECT_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

import benchmark.models as models
from benchmark.metrics import MSE
from benchmark.trainer import Trainer
from data import WellDataModule
from data.normalization import ZScoreNormalization


def build_datamodule(args) -> WellDataModule:
    base = args.data_root if osp.isabs(args.data_root) else osp.join(PROJECT_ROOT, args.data_root)
    return WellDataModule(
        well_base_path=base,
        well_dataset_name=args.dataset,
        batch_size=args.batch_size,
        n_steps_input=args.n_steps_input,
        n_steps_output=1,
        use_normalization=True,
        normalization_type=ZScoreNormalization,
        min_dt_stride=1,
        max_dt_stride=1,
        data_workers=args.data_workers,
    )


def load_state(ckpt_path: str, remap_deformers: bool):
    """Load ``model_state_dict``; optionally rename legacy ``deformers`` -> ``act_blocks``."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    if remap_deformers:
        sd = {k.replace("model.deformers.", "model.act_blocks."): v for k, v in sd.items()}
    return sd, ckpt.get("epoch"), ckpt.get("validation_loss")


def build_model(args, meta):
    """Instantiate the requested model class with dims inferred from dataset metadata."""
    n_in = args.n_steps_input * meta.n_fields + meta.n_constant_fields
    model_cls = getattr(models, args.model)
    kwargs = dict(
        dim_in=n_in,
        dim_out=meta.n_fields,
        n_spatial_dims=meta.n_spatial_dims,
        spatial_resolution=meta.spatial_resolution,
        gradient_checkpointing=False,
    )
    # ACTFNO / DeformerFNO take FNO + warp hyperparameters.
    if args.model in ("ACTFNO", "DeformerFNO"):
        kwargs.update(
            modes1=args.modes,
            modes2=args.modes,
            hidden_channels=args.hidden,
            use_act=args.use_act,
            max_disp=args.max_disp,
        )
    return model_cls(**kwargs)


def grab(d, needle):
    """First value whose key holds ``needle``, aggregated over all time (``full``, ``T=all``)."""
    for k, v in d.items():
        if needle in k and "T=all" in k and "full" in k:
            return v
    return None


def run_ns_physical(trainer, dataloader, device, domain_length=1.0):
    """Average NS physical/spectral/gradient metrics over a rollout dataloader.

    Rolls each trajectory out (physical units, denormalized) and evaluates
    :func:`benchmark.metrics.ns_physical.ns_physical_report` on every (sample, time)
    vorticity snapshot, returning the mean of each metric. Assumes a single scalar field
    (vorticity) on a periodic square grid — i.e. the ns dataset.
    """
    import numpy as np
    import torch
    from collections import defaultdict
    from benchmark.metrics.ns_physical import ns_physical_report

    sums: dict[str, float] = defaultdict(float)
    count = 0
    trainer.model.eval()
    with torch.inference_mode():
        for batch in dataloader:
            y_pred, y_ref = trainer.rollout_model(
                trainer.model, batch, trainer.formatter, train=False
            )
            # (B, T, H, W, C); this path is single-field vorticity -> C == 1
            yp = y_pred.detach().float().cpu().numpy()
            yr = y_ref.detach().float().cpu().numpy()
            B, T = yp.shape[0], yp.shape[1]
            for b in range(B):
                for t in range(T):
                    wp = yp[b, t, ..., 0]
                    wt = yr[b, t, ..., 0]
                    rep = ns_physical_report(wp, wt, L=domain_length)
                    for k, v in rep.items():
                        sums[k] += float(v)
                    count += 1
    return {k: v / max(count, 1) for k, v in sums.items()}, count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="Path to a checkpoint .pt (ACT training format).")
    ap.add_argument("--dataset", required=True, help="Well dataset name, e.g. ns / darcy.")
    ap.add_argument("--data-root", default="data_root", help="Base dir holding <dataset>/.")
    ap.add_argument("--model", default="ACTFNO", help="Class name in benchmark.models.")
    ap.add_argument("--n-steps-input", type=int, default=4, help="Input frames (ns=4, darcy=1).")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--data-workers", type=int, default=6)
    # ACTFNO knobs
    ap.add_argument("--use-act", dest="use_act", action="store_true")
    ap.add_argument("--no-act", dest="use_act", action="store_false")
    ap.set_defaults(use_act=True)
    ap.add_argument("--modes", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--max-disp", type=float, default=0.5, help="ACT warp scale (ckpt-dependent).")
    ap.add_argument("--remap-deformers", action="store_true", help="Rename legacy deformers.* keys.")
    # rollout
    ap.add_argument("--no-rollout", dest="rollout", action="store_false",
                    help="Skip rollout test (steady-state datasets).")
    ap.set_defaults(rollout=True)
    ap.add_argument("--max-rollout-steps", type=int, default=200)
    ap.add_argument("--ns-physical", action="store_true",
                    help="Also report NS spectral/gradient/conservation metrics on rollout "
                         "(single-field vorticity on a periodic grid only).")
    ap.add_argument("--domain-length", type=float, default=1.0,
                    help="Physical side length L of the periodic square domain.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dm = build_datamodule(args)
    meta = dm.train_dataset_core.metadata

    model = build_model(args, meta)
    state, epoch, ck_val = load_state(args.ckpt, args.remap_deformers)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded {args.ckpt}")
    print(f"  dataset={args.dataset} model={args.model} n_steps_input={args.n_steps_input} "
          f"use_act={args.use_act} max_disp={args.max_disp} remap={args.remap_deformers}")
    print(f"  ckpt epoch={epoch} ckpt.validation_loss={ck_val}")
    print(f"  load: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  MISSING:", missing[:6])
    if unexpected:
        print("  UNEXPECTED:", unexpected[:6])
    model = model.to(device).eval()

    trainer = Trainer(
        checkpoint_folder="/tmp/eval_ckpt",
        artifact_folder="/tmp/eval_ckpt",
        viz_folder="/tmp/eval_ckpt/viz",
        formatter="channels_first_default",
        model=model,
        datamodule=dm,
        optimizer=None,
        loss_fn=MSE(),
        epochs=1,
        checkpoint_frequency=0,
        val_frequency=1,
        rollout_val_frequency=1,
        max_rollout_steps=args.max_rollout_steps,
        short_validation_length=10_000,
        make_rollout_videos=False,
        num_time_intervals=4,
        device=device,
        is_distributed=False,
    )

    test_loss, test_dict = trainer.validation_loop(
        dm.test_dataloader(), valid_or_test="test", full=True, epoch=0
    )
    print("\n==== RESULTS (physical units) ====")
    print(f"  test  MSE (single-step)   = {test_loss:.6e}")
    print(f"  test  NRMSE (single-step) = {grab(test_dict, 'NRMSE')}")
    print(f"  test  VRMSE (single-step) = {grab(test_dict, 'VRMSE')}")

    if args.rollout:
        roll_loss, roll_dict = trainer.validation_loop(
            dm.rollout_test_dataloader(), valid_or_test="rollout_test", full=True, epoch=0
        )
        print(f"  rollout test MSE   = {roll_loss:.6e}")
        print(f"  rollout test NRMSE = {grab(roll_dict, 'NRMSE')}")
        print(f"  rollout test VRMSE = {grab(roll_dict, 'VRMSE')}")

    if args.ns_physical:
        phys, n = run_ns_physical(
            trainer, dm.rollout_test_dataloader(), device, domain_length=args.domain_length
        )
        print(f"\n==== NS PHYSICAL / SPECTRAL / GRADIENT (rollout, {n} snapshots) ====")
        print("  [gradient — ratios <1 mean over-smoothing]")
        for k in ("grad_rel_err", "grad_max_ratio", "grad_p99_ratio", "TV_ratio"):
            print(f"    {k:22s}= {phys[k]:.4f}")
        print("  [spectrum — band relative error; high band = spectral bias]")
        for k in ("specerr_low", "specerr_mid", "specerr_high", "spectral_centroid_ratio"):
            print(f"    {k:22s}= {phys[k]:.4f}")
        print("  [conservation — relative errors vs ground truth]")
        for k in ("mass_abs_err", "momentum_err", "div_rms", "energy_err", "enstrophy_err"):
            print(f"    {k:22s}= {phys[k]:.4f}")


if __name__ == "__main__":
    main()



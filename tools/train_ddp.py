"""Task A, network control: training, periodic validation and the evaluations of one arm (torchrun).

2026-12-05 (package GatedFrames_MeluXina_20261203, arm GTF1000): the FR1000 trainer below, plus three strictly lossless
optional keys in trainer.speed (defaults off, keeping FR1000's exact behaviour):
- cuboid: 'fast' -> algebraic compiled compute_cuboid_loss + broadcast transform_to_primitive_frame (loss.CUBOID);
- fused_adam: true -> torch.optim.Adam(..., fused=True) (same Adam updates, fused CUDA kernel);
- defer_metrics: true -> accumulate per-step metrics and finiteness check on GPU (loss.DEFER_METRICS) and sync once
  per epoch instead of 12 per-step .item() / isfinite() stalls.
Also adds --probe-batch (local rehearsal only, with --probe) so a 16 GB laptop GPU can rehearse the probe path when
the cluster config runs at 32 objects per GPU on 40 GB A100s.

2026-12-02 (package FrameReadoutScratch_MeluXina_20261202, arm FR1000): the FR600 trainer below, plus
- 2 nodes x 4 GPUs at 16 objects per GPU (global batch 128, 243 updates per epoch, as task A's 4 x 32). The sampler
  hands global positions [128t, 128t+128) to update t on any world size, so every update sees the objects task A's
  update t saw (the last update of an epoch excepted: 8 ranks pad 4 duplicates, 48 objects instead of 44);
- trainer.reference_layout {world, per_gpu_batch}: every epoch the first batches of all ranks are gathered and the
  batch task A's rank 0 drew (global positions 0, W, 2W, ... for W = its world size) is hashed in its order:
  first_batch_sha256_reference, comparable with task A's per-epoch first_batch_sha256 (reference/TASK_A.json);
- trainer.speed may also carry the round-3 switches (outputs/EQ_Speed_20261201/round3): knn_unsorted, knn_batched,
  compile_knn, compile_direct (equivariant/lean.py) and compile_readout (superdec_control/frame_readout.py);
- START.json also records initial_base_sha256: the initial weights without the new readout's layers, which must equal
  EQ1000's initial_model_sha256 (the readout is built from a forked random stream);
- --probe N (the short 2-node test before the long job): N updates of epoch 1 in a separate folder, the time per
  update, the reference hash of epoch 1 against TASK_A.json, a validation pass on one object per class on all ranks,
  PROBE.json; no checkpoint.

2026-12-01 (package FrameReadout_Deucalion_20261201, arm FR600): the trainer of the Deucalion bundle 6fe91cf9 plus
- network `equivariant_frame` (superdec_control/frame_readout.py): EQ1000's network with sizes and exponents read in
  each primitive's own frame; its new last layer starts at zero, so it starts as EQ1000's network;
- a start from another run's model-only checkpoint: --init <epoch_K.pt> with trainer.start_epoch K. The weights are
  loaded (only the new readout's layers may be missing), the epoch count starts at K, the optimizer phase is the one
  of epoch index K (a new Adam and a new OneCycle over that phase's epochs, as the source run built at that epoch),
  and the training stream is seeded from (seed, rank, K);
- trainer.stop_epoch S: the run ends after epoch S (checkpoint, final.pt) while the phases and their OneCycle keep
  the full epoch count, so epochs K+1..S follow exactly the source run's schedule;
- trainer.speed (optional): the speed switches of equivariant/lean.py (knn, recompute, compile) and of
  superdec_control/loss.py (nearest), set before the model is built (outputs/EQ_Speed_20261201: float32-candidate kNN,
  no recompute, compiled encoder blocks, compiled nearest-pair search; same results up to float rounding).
Everything else below is unchanged.

Two arms differ only in the network (config key `network`): SuperDec's released network (SD1000) or the main-line
SO(3)-equivariant network with sixteen plain superquadrics (EQ1000). Everything else is SuperDec's released recipe and
is the same for both:
- loss: SuperDec's (cuboid 1, Chamfer 1, existence 0.01), sparsity 0.1 for epochs 1-500 and 0.6 for 501-1000;
- optimizer: two phases, split where the loss changes its sparsity weight. Each phase gets a new Adam and its own OneCycle
  (peak lr 4e-4) over the phase's 500 epochs. SuperDec trained 500 epochs at 0.1 and then another 500 at 0.6 (paper
  appendix: Adam, one-cycle, peak 4e-4, 4 GPUs, total batch 128). Its trainer resumes the weights only: the path that
  would load the optimizer uses it before creating it. The released weights carry a new Adam and a new OneCycle for
  their second phase;
- data: natural order through DistributedSampler (shuffle and no dropped samples, as SuperDec's build_dataloaders;
  sampler seed 42 here, PyTorch's default 0 there), 32 objects per GPU, 4 GPUs, 4,096 random surface points per draw,
  SuperDec's augmentation.
  The sampler's epoch is not reset at the phase boundary (SuperDec's second run started its own count from 0),
  so the second phase draws new inputs instead of repeating the first phase's.
The draws of every training item (its points and its augmentation) are seeded by (seed, epoch, object), so both arms
see exactly the same inputs in the same order, also across a resume. The model is built from torch seed `seed` on every
rank (identical initial weights); training then runs from torch seed seed + rank, as SuperDec's set_seed(cfg.seed +
local_rank), which drives the decoder's dropout. A resumed allocation draws a new stream from (seed, rank, first
epoch) instead of replaying the first allocation's.

Outputs in --out: START.json; history.jsonl (one row per epoch; validation rows every val_every epochs on a fixed
20-per-class subset); checkpoints/last.pt (model, optimizer, scheduler, their phase, epoch; overwritten every save_every epochs);
checkpoints/epoch_<k>.pt (model only) for keep_epochs (every checkpoint is written to a temporary name, then renamed); PROJECTION.json (measured time per epoch and projected hours);
evaluation_e<k>/objects.jsonl + SUMMARY.json on all validation objects, upright and with a fixed random rotation per
object, at every epoch of evaluate_epochs (500 = end of the weak-sparsity phase; 1000 = the end).
Stops cleanly (checkpoint written) when --deadline (unix seconds) is near; run again with the same --out to resume.
Rank 0 decides the stop and broadcasts it, so all ranks leave at the same epoch.
"""
import argparse
import hashlib
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

SAFETY_SECONDS = 25*60


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def log(*a):
    if rank() == 0:
        print(*a, flush=True)


def build(cfg, source):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from superflex.experiments.superdec_control.official_net import SuperDec
    from superflex.experiments.superdec_control.equivariant_net import EquivariantTensorSE
    from superflex.experiments.superdec_control.frame_readout import FrameReadoutSE
    from superflex.experiments.superdec_control.loss import SuperDecLoss
    torch.manual_seed(int(cfg.seed))
    if cfg.network == 'superdec':
        model = SuperDec(cfg.superdec)
    elif cfg.network == 'equivariant':
        model = EquivariantTensorSE(cfg.superdec)
    elif cfg.network == 'equivariant_frame':
        model = FrameReadoutSE(cfg.superdec)
    else:
        raise ValueError('Unknown network')
    return model, SuperDecLoss(cfg.loss)


def fingerprint(model, skip=()):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if k.startswith(tuple(skip)):
            continue
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def reference_positions(world, per_gpu, layout):
    """(rank, index in that rank's batch) of every item of the batch that rank 0 of the reference layout
    {world, per_gpu_batch} drew at the same update, in its order; None when the global batches differ.
    DistributedSampler gives rank r the global positions r, r+W, r+2W, ..., and an update takes per_gpu consecutive
    ones, so an update holds the same global positions on any world size W with the same global batch; the reference
    rank 0 drew positions 0, W_ref, 2*W_ref, ... of it."""
    ref_world, ref_batch = int(layout['world']), int(layout['per_gpu_batch'])
    if world*per_gpu != ref_world*ref_batch:
        return None
    return [(q % world, q // world) for q in range(0, ref_world*ref_batch, ref_world)]


def reference_hash(points, layout):
    """Collective (every rank calls it): hash of the first batch the reference layout's rank 0 drew (see
    reference_positions), comparable with that run's first_batch_sha256. Rank 0 returns it, the others None."""
    world = dist.get_world_size()
    picks = reference_positions(world, points.shape[0], layout)
    if picks is None:
        return None
    t = points.cuda().contiguous()
    gathered = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(gathered, t)
    if rank() != 0:
        return None
    return hashlib.sha256(torch.stack([gathered[r][i] for r, i in picks]).cpu().numpy().tobytes()).hexdigest()


def atomic_save(obj, path):
    """torch.save to a temporary name, then rename: a job killed mid-write never leaves a truncated checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def training_seed(seed, rank_index, start):
    """Torch seed of one rank for training (dropout): seed + rank on a fresh start, as SuperDec's set_seed(cfg.seed +
    local_rank); a resumed allocation gets a new seed from (seed, rank, first epoch index)."""
    if start == 0:
        return int(seed) + int(rank_index)
    key = f'superdec-control-dropout-v1\0{seed}\0{rank_index}\0{start}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


def item_seed(seed, epoch, index):
    key = f'superdec-control-train-v1\0{seed}\0{epoch}\0{index}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


class SeededItems(torch.utils.data.Dataset):
    """Wraps the training set: item k = epoch*len + index seeds Python's and NumPy's global generators (which the
    dataset's point draw and the augmentation use) from (seed, epoch, index), then returns dataset[index].
    Objects in `flip` (indices) get their normals negated: their stored normals point into the solid (NORMAL_FLIPS.json
    of the bundle). The augmentation rotates normals and leaves them unscaled, so negating after it equals negating
    the stored normals."""

    def __init__(self, dataset, seed, flip=()):
        self.dataset, self.seed, self.flip = dataset, int(seed), frozenset(flip)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, k):
        epoch, index = divmod(int(k), len(self.dataset))
        s = item_seed(self.seed, epoch, index)
        random.seed(s)
        np.random.seed(s % 2**32)
        item = self.dataset[index]
        # Only what the loss reads, so the batches stay small.
        normals = -item['normals'] if index in self.flip else item['normals']
        return {'points': item['points'], 'normals': normals, 'idx': item['idx']}


class EpochIndexSampler(torch.utils.data.distributed.DistributedSampler):
    """DistributedSampler (SuperDec's settings: shuffle, drop_last False) whose indices carry the epoch."""

    def __iter__(self):
        n = len(self.dataset)
        return (self.epoch*n + i for i in super().__iter__())


def val_subset(dataset, per_class, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for i, m in enumerate(dataset.models):
        by.setdefault(m['category'], []).append(i)
    keep = []
    for c in sorted(by):
        ids = by[c]
        keep += [ids[j] for j in sorted(rng.choice(len(ids), min(per_class, len(ids)), replace=False))]
    return keep


def rotation(index):
    """A fixed random rotation per validation object (uniform quaternion seeded by the object's index)."""
    q = np.random.default_rng(1000 + index).normal(size=4)
    w, x, y, z = q/np.linalg.norm(q)
    return torch.tensor([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]], dtype=torch.float32)


@torch.no_grad()
def measure(model, dataset, indices, rotated=False):
    """Per object: the official hard IoU (min SDF <= 0 over primitives with exist > 0.5, all occupancy queries) and
    the assignment structure (point share of the largest slot, slots with more than 24 points, active primitives).
    Unchanged from the 11-08 screen, whose released-model reference rows were measured with it on the same inputs."""
    from superflex.utils.evaluation import compute_ious_sdf_from_outdict
    net = model.module if hasattr(model, 'module') else model
    net.eval()
    rows = []
    for i in indices:
        item = dataset[i]
        points = torch.as_tensor(item['points']).float()[None].cuda()
        out = net(points)
        queries = torch.as_tensor(item['points_iou']).float()[None].cuda()
        occ = torch.as_tensor(item['occupancies']).bool().reshape(1, -1).cuda()
        iou = float(compute_ious_sdf_from_outdict(out, queries, occ, device='cuda')[0])
        assign = out['assign_matrix'][0]
        share = torch.bincount(assign.argmax(-1), minlength=assign.shape[1]).float()/assign.shape[0]
        m = dataset.models[i]
        extra = {}
        if rotated:
            r = rotation(i).cuda()
            out_r = net(points @ r.T)
            extra = dict(hard_iou_rotated=float(compute_ious_sdf_from_outdict(out_r, queries @ r.T, occ, device='cuda')[0]),
                         active_rotated=int((out_r['exist'][0, :, 0] > .5).sum()))
        rows.append(dict(category=m['category'], object=m['model_id'], hard_iou=iou, **extra,
                         active=int((out['exist'][0, :, 0] > .5).sum()), top_share=float(share.max()),
                         used=int((share*assign.shape[0] > 24).sum()),
                         input_sha256=hashlib.sha256(points.cpu().numpy().tobytes()).hexdigest()))
    net.train()
    return rows


def gather_rows(rows):
    if not dist.is_initialized():
        return rows
    out = [None]*dist.get_world_size()
    dist.all_gather_object(out, rows)
    return [r for part in out for r in part]


def summarize(rows):
    cats = sorted({r['category'] for r in rows})
    per = {c: float(np.mean([r['hard_iou'] for r in rows if r['category'] == c])) for c in cats}
    rotated = {}
    if rows and 'hard_iou_rotated' in rows[0]:
        rotated = dict(macro_iou_rotated=float(np.mean([np.mean([r['hard_iou_rotated'] for r in rows if r['category'] == c]) for c in cats])),
                       active_rotated=float(np.mean([r['active_rotated'] for r in rows])))
    return dict(objects=len(rows), macro_iou=float(np.mean(list(per.values()))), **rotated,
                object_iou=float(np.mean([r['hard_iou'] for r in rows])),
                active=float(np.mean([r['active'] for r in rows])), top_share=float(np.mean([r['top_share'] for r in rows])),
                used=float(np.mean([r['used'] for r in rows])), one_slot_90=float(np.mean([r['top_share'] > .9 for r in rows])),
                per_class=per)


def evaluate_all(ddp, val, indices, out, epoch_count):
    rows = gather_rows(measure(ddp, val, indices[rank()::dist.get_world_size()], rotated=True))
    if rank() == 0:
        folder = out/f'evaluation_e{epoch_count}'
        tmp = folder.with_name(folder.name + '.tmp')
        tmp.mkdir(exist_ok=True)
        with (tmp/'objects.jsonl').open('w') as f:
            for r in sorted(rows, key=lambda r: (r['category'], r['object'])):
                f.write(json.dumps(r) + '\n')
        (tmp/'SUMMARY.json').write_text(json.dumps(dict(epoch=epoch_count, **summarize(rows)), indent=1))
        if folder.exists():
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
        os.replace(tmp, folder)
        s = summarize(rows)
        print(f'EVALUATION epoch {epoch_count}: {len(rows)} objects, IoU {s["macro_iou"]:.4f}, '
              f'rotated {s["macro_iou_rotated"]:.4f}, active {s["active"]:.2f}', flush=True)


def initial_eq1000(config):
    """EQ1000's initial weights hash (task A's START.json, in reference/TASK_A.json), or None without the reference."""
    reference = Path(config).resolve().parents[1]/'reference/TASK_A.json'
    return json.loads(reference.read_text())['EQ1000_start']['initial_model_sha256'] if reference.exists() else None


def probe(a, cfg, ddp, model, loss, optimizer, scheduler, sampler, loader, val, layout, expected, out, hosts, per_gpu, base_print):
    """The short test before the long job: a.probe updates of epoch 1 (the real recipe from scratch), the time per
    update after the compilation, the reference hash of epoch 1, one validation object per class on all ranks."""
    world = dist.get_world_size()
    sampler.set_epoch(0)
    loss.set_epoch(0)
    torch.cuda.reset_peak_memory_stats()
    times, reference = [], None
    for step, batch in enumerate(loader):
        if step >= a.probe:
            break
        torch.cuda.synchronize()
        began = time.time()
        if step == 0 and layout is not None:
            reference = reference_hash(batch['points'], layout)
        value, _ = loss(batch, ddp(batch['points'].cuda(non_blocking=True).float()))
        if not torch.isfinite(value):
            raise FloatingPointError('Non-finite loss in the probe')
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        times.append(time.time() - began)
        if rank() == 0 and step % 10 == 0:
            print(f'PROBE step {step}: {times[-1]:.3f} s, loss {float(value):.4f}', flush=True)
    peak = torch.tensor([torch.cuda.max_memory_allocated()/2**30], device='cuda')
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    began = time.time()
    subset = val_subset(val, 1)
    rows = gather_rows(measure(ddp, val, subset[rank()::world], rotated=True))
    seconds_val = time.time() - began
    if rank() == 0:
        steady = sorted(times[10:]) or sorted(times)
        record = dict(world=world, per_gpu_batch=per_gpu, hosts=sorted(set(hosts)), updates=len(times),
                      first_update_seconds=times[0], median_seconds=steady[len(steady)//2],
                      p90_seconds=steady[int(0.9*(len(steady) - 1))], peak_gib_max_rank=float(peak.item()),
                      projected_hours_1000_epochs=steady[len(steady)//2]*len(loader)*1000/3600,
                      reference_hash_epoch1=reference, expected_epoch1=expected.get(1),
                      inputs_match_reference=(reference is not None and reference == expected.get(1)),
                      initial_base_sha256=base_print, initial_base_equals_eq1000=base_print == initial_eq1000(a.config),
                      validation_objects=len(rows), validation_seconds=seconds_val,
                      validation_rotated_max_gap=max(abs(r['hard_iou'] - r['hard_iou_rotated']) for r in rows),
                      nccl=list(torch.cuda.nccl.version()), torch=torch.__version__)
        (out/'PROBE.json').write_text(json.dumps(record, indent=1))
        print('PROBE_RESULT', json.dumps(record), flush=True)
        print('PROBE_OK' if record['inputs_match_reference'] and len(rows) == 16 else 'PROBE_PROBLEM', flush=True)


def main(a):
    from omegaconf import OmegaConf
    dist.init_process_group('nccl')
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    world = dist.get_world_size()
    cfg = OmegaConf.load(a.config)
    cfg.shapenet.path = str(a.data)
    if a.smoke:  # local rehearsal only: a few updates per epoch, one validation object per class
        cfg.trainer.epochs, cfg.trainer.val_every, cfg.trainer.val_per_class, cfg.trainer.save_every = 4, 1, 1, 2
        cfg.trainer.per_gpu_batch, cfg.trainer.workers = a.smoke_batch, 2
        cfg.loss.phase_epoch = 2
        cfg.trainer.keep_epochs, cfg.trainer.evaluate_epochs = [2], [2, 4]
        if cfg.trainer.get('start_epoch'):  # the FR600 path in small: start after epoch 2 (phase 1), stop after 4
            cfg.trainer.start_epoch, cfg.trainer.stop_epoch, cfg.trainer.keep_epochs, cfg.trainer.evaluate_epochs = 2, 4, [4], []
    if a.probe and a.probe_batch:
        cfg.trainer.per_gpu_batch = a.probe_batch
    out = Path(a.out)
    (out/'checkpoints').mkdir(parents=True, exist_ok=True)
    speed = {k: v for k, v in (cfg.trainer.get('speed') or {}).items()}
    fused_adam, defer_metrics = False, False
    if speed:
        if str(a.source) not in sys.path:
            sys.path.insert(0, str(a.source))
        from superflex.experiments.equivariant import lean
        from superflex.experiments.superdec_control import loss as loss_module
        required = {'knn', 'recompute', 'compile', 'nearest'}
        optional = {'knn_unsorted', 'knn_batched', 'compile_knn', 'compile_direct', 'compile_readout',
                    'cuboid', 'fused_adam', 'defer_metrics'}
        if not required <= set(speed) <= required | optional:
            raise ValueError('trainer.speed needs knn, recompute, compile and nearest, and may add the round-3/lossless switches')
        lean.KNN, lean.RECOMPUTE, lean.COMPILE = str(speed['knn']), bool(speed['recompute']), bool(speed['compile'])
        loss_module.NEAREST = str(speed['nearest'])
        if optional & set(speed):
            from superflex.experiments.superdec_control import frame_readout as readout_module
            lean.KNN_UNSORTED = bool(speed.get('knn_unsorted', False))
            lean.KNN_BATCHED = bool(speed.get('knn_batched', False))
            lean.COMPILE_KNN = bool(speed.get('compile_knn', False))
            lean.COMPILE_DIRECT = bool(speed.get('compile_direct', False))
            readout_module.COMPILE = bool(speed.get('compile_readout', False))
            loss_module.CUBOID = str(speed.get('cuboid', 'eager'))
            defer_metrics = bool(speed.get('defer_metrics', False))
            loss_module.DEFER_METRICS = defer_metrics
            fused_adam = bool(speed.get('fused_adam', False))
        log('SPEED_SWITCHES', speed)
    model, loss = build(cfg, a.source)
    start_print = fingerprint(model)
    base_print = fingerprint(model, skip=('readout.',))
    rng_after_build = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    model, loss = model.cuda(), loss.cuda()
    from superflex.data.dataloader import ShapeNet
    from superflex.experiments.superdec_control.augment import superdec_transforms
    train = ShapeNet(split='train', cfg=cfg)
    if train.transform_occlusions is not None or not cfg.trainer.augmentations:
        raise ValueError('Expected SuperDec augmentation and no occlusion')
    train.transform = superdec_transforms()
    val = ShapeNet(split='val', cfg=cfg)
    if val.transform is not None or val.fixed_validation_seed is None:
        raise ValueError('Validation must use the fixed per-object points and no augmentation')
    per_gpu = int(cfg.trainer.per_gpu_batch)
    # Outward normals for the objects whose stored normals point inward (checks/normals_survey.py; bundle file).
    flips = json.loads((Path(a.config).resolve().parents[1]/cfg.trainer.normal_flips).read_text())
    listed = set(flips['train'])
    flip = [i for i, m in enumerate(train.models) if f"{m['category']}/{m['model_id']}" in listed]
    if len(flip) != len(listed):
        raise ValueError('NORMAL_FLIPS.json lists objects that are not in the training split')
    seeded = SeededItems(train, cfg.seed, flip)
    sampler = EpochIndexSampler(seeded, shuffle=True, seed=int(cfg.seed), drop_last=False)
    workers = int(cfg.trainer.workers)
    loader = torch.utils.data.DataLoader(seeded, batch_size=per_gpu, sampler=sampler, num_workers=workers,
                                         drop_last=False, pin_memory=True, persistent_workers=workers > 0,
                                         prefetch_factor=4 if workers else None)
    updates_per_epoch, epochs = len(loader), int(cfg.trainer.epochs)
    layout = cfg.trainer.get('reference_layout')
    expected_inputs = {}
    if layout is not None:
        reference = Path(a.config).resolve().parents[1]/'reference/TASK_A.json'
        expected_inputs = {int(k): v for k, v in json.loads(reference.read_text())['first_batch_sha256'].items()}
    hosts = [None]*world
    dist.all_gather_object(hosts, socket.gethostname())
    log('WORLD', world, 'per GPU', per_gpu, 'hosts', sorted(set(hosts)), 'updates/epoch', updates_per_epoch)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False)
    # Two optimizer phases, split where the loss changes its sparsity weight: epoch indices [0, b) and [b, epochs).
    if cfg.optimizer.schedule != 'onecycle_per_phase':
        raise ValueError('Expected a new Adam and OneCycle per sparsity phase')
    boundary = int(cfg.loss.phase_epoch)
    if not 0 < boundary < epochs:
        raise ValueError('The sparsity switch must fall inside the run')
    phase_bounds = ((0, boundary), (boundary, epochs))
    first = int(cfg.trainer.get('start_epoch', 0))
    stop = int(cfg.trainer.get('stop_epoch', epochs))
    if not (0 <= first < stop <= epochs) or bool(first) != bool(a.init):
        raise ValueError('start_epoch and --init go together, and start_epoch < stop_epoch <= epochs')

    def phase_of(epoch_index):
        return 0 if epoch_index < boundary else 1

    def fresh_optimizer(phase):
        first, end = phase_bounds[phase]
        kw = dict(fused=True) if fused_adam else {}
        opt = torch.optim.Adam(ddp.parameters(), lr=float(cfg.optimizer.lr), betas=tuple(cfg.optimizer.betas),
                               weight_decay=float(cfg.optimizer.weight_decay), **kw)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg.optimizer.lr),
                                                    total_steps=(end - first)*updates_per_epoch)
        return opt, sched

    start = 0
    last = out/'checkpoints/last.pt'
    if last.exists():
        state = torch.load(last, map_location='cuda', weights_only=False)
        model.load_state_dict(state['model'])
        phase = int(state['phase'])
        if phase != phase_of(int(state['epoch'])):
            raise ValueError('Checkpoint phase does not match its epoch')
        optimizer, scheduler = fresh_optimizer(phase)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        start = int(state['epoch']) + 1
        log('RESUMED_AFTER_EPOCH', state['epoch'] + 1, 'optimizer phase', phase)
        history = out/'history.jsonl'
        if rank() == 0 and history.exists():
            # Epochs after the checkpoint (a crash between saves) are trained again; drop their old rows.
            rows = [x for x in history.read_text().splitlines() if x.strip() and json.loads(x)['epoch'] <= start]
            history.write_text(''.join(r + '\n' for r in rows))
    else:
        init = {}
        if first:
            state = torch.load(a.init, map_location='cuda', weights_only=False)
            if int(state['epoch']) != first - 1:
                raise ValueError('The --init checkpoint does not end at epoch %d' % first)
            missing, unexpected = model.load_state_dict(state['model'], strict=False)
            if unexpected or not all(k.startswith('readout.') for k in missing):
                raise ValueError('Unexpected keys in --init: %s %s' % (missing, unexpected))
            start = first
            init = dict(init_checkpoint=str(a.init), init_sha256=hashlib.sha256(Path(a.init).read_bytes()).hexdigest(),
                        start_epoch=first, stop_epoch=stop, new_parameters=sorted(missing),
                        model_after_init_sha256=fingerprint(model))
            log('STARTED_FROM', a.init, 'after epoch', first)
        phase = phase_of(start)
        optimizer, scheduler = fresh_optimizer(phase)
        if rank() == 0:
            (out/'START.json').write_text(json.dumps(dict(
                initial_model_sha256=start_print, initial_base_sha256=base_print, hosts=hosts,
                reference_layout=dict(layout) if layout is not None else None,
                rng_after_build_sha256=rng_after_build, arm=cfg.arm, speed=speed, **init,
                network=cfg.network, world_size=world, per_gpu_batch=per_gpu, updates_per_epoch=updates_per_epoch,
                total_updates=epochs*updates_per_epoch, optimizer_phases=[list(b) for b in phase_bounds],
                normals_flipped=len(flip),
                train_objects=len(train), val_objects=len(val),
                parameters=sum(p.numel() for p in model.parameters())), indent=1))
    log(f'arm {cfg.arm} network {cfg.network} start {start_print[:12]} train {len(train)} val {len(val)} '
        f'updates/epoch {updates_per_epoch} epochs {epochs} first {start} stop {stop}')
    subset = val_subset(val, int(cfg.trainer.val_per_class))
    mine = subset[rank()::world]
    everything = list(range(len(val))) if not a.smoke else subset
    keep = set(int(x) for x in cfg.trainer.keep_epochs)
    evaluate_at = set(int(x) for x in cfg.trainer.evaluate_epochs)
    epoch_seconds = []

    def save(epoch_index):
        assert phase == phase_of(epoch_index)
        atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         phase=phase, epoch=epoch_index), last)

    def stop_now(epoch):
        """Rank 0 decides (its epoch times include the checkpoint writes) and every rank follows."""
        flag = torch.zeros(1, device='cuda')
        if rank() == 0 and epoch_seconds:
            near = a.deadline and time.time() + max(epoch_seconds[-3:])*1.2 + SAFETY_SECONDS > a.deadline
            flag[0] = float(bool(near or (a.stop_after_epoch and epoch >= a.stop_after_epoch)))
        dist.broadcast(flag, 0)
        return bool(flag.item())

    # An evaluation the previous allocation did not finish. epoch_<k>.pt is written before last.pt, so a checkpoint
    # past epoch k implies epoch_<k>.pt. When last.pt ends exactly at epoch k, the current weights are epoch k's.
    for k in sorted(evaluate_at):
        if k > start or (out/f'evaluation_e{k}/SUMMARY.json').exists():
            continue
        kept = out/f'checkpoints/epoch_{k}.pt'
        if k == start:
            if rank() == 0 and k in keep and not kept.exists():
                atomic_save(dict(model=model.state_dict(), epoch=k - 1), kept)
            evaluate_all(ddp, val, everything, out, k)
        elif kept.exists():
            current = {n: t.detach().clone() for n, t in model.state_dict().items()}
            model.load_state_dict(torch.load(kept, map_location='cuda', weights_only=False)['model'])
            evaluate_all(ddp, val, everything, out, k)
            model.load_state_dict(current)
        else:
            raise RuntimeError(f'Evaluation of epoch {k} is missing and so is {kept.name}')
        dist.barrier()

    torch.manual_seed(training_seed(cfg.seed, rank(), start))
    if a.probe:
        probe(a, cfg, ddp, model, loss, optimizer, scheduler, sampler, loader, val, layout, expected_inputs, out, hosts, per_gpu,
              base_print)
        dist.barrier()
        dist.destroy_process_group()
        return
    saved = start - 1
    for epoch in range(start, stop):
        if stop_now(epoch):
            if rank() == 0 and saved < epoch - 1:
                save(epoch - 1)
            log('STOPPING_BEFORE_DEADLINE_AT_EPOCH', epoch)
            break
        if phase_of(epoch) != phase:  # the sparsity switch: a new Adam and a new OneCycle, as SuperDec's second run
            phase = phase_of(epoch)
            optimizer, scheduler = fresh_optimizer(phase)
            log('NEW_OPTIMIZER_PHASE', phase, 'at epoch', epoch + 1)
        began = time.time()
        sampler.set_epoch(epoch)
        loss.set_epoch(epoch)
        sums, count = {}, 0
        all_finite = torch.ones((), dtype=torch.bool, device='cuda') if defer_metrics else None
        for step, batch in enumerate(loader):
            if a.smoke and step >= a.smoke:
                break
            if step == 0:  # both arms must draw the same inputs: compared between the arms' histories
                first_batch = hashlib.sha256(batch['points'].numpy().tobytes()).hexdigest()
                first_reference = reference_hash(batch['points'], layout) if layout is not None else None
            output = ddp(batch['points'].cuda(non_blocking=True).float())
            value, metrics = loss(batch, output)
            if defer_metrics:
                all_finite = all_finite & torch.isfinite(value.detach())
            elif not torch.isfinite(value):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch + 1}')
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            scheduler.step()
            for k, v in metrics.items():
                if torch.is_tensor(v):
                    vd = v.detach().to(torch.float64)
                    add = torch.where(torch.isfinite(vd), vd, vd.new_zeros(()))
                    sums[k] = sums[k] + add if k in sums else add
                elif isinstance(v, (int, float)) and math.isfinite(v):
                    sums[k] = sums.get(k, 0.) + float(v)
            count += 1
        if defer_metrics and not bool(all_finite.item()):
            raise FloatingPointError(f'Non-finite loss at epoch {epoch + 1}')
        keys = sorted(sums)
        if defer_metrics:
            totals = torch.stack([sums[k] if torch.is_tensor(sums[k])
                                  else torch.tensor(sums[k], dtype=torch.float64, device='cuda') for k in keys]
                                 + [torch.tensor(float(count), dtype=torch.float64, device='cuda')])
        else:
            totals = torch.tensor([sums[k] for k in keys] + [count], dtype=torch.float64, device='cuda')
        dist.all_reduce(totals)
        adam = optimizer.state[optimizer.param_groups[0]['params'][0]]
        row = dict(epoch=epoch + 1, lr=scheduler.get_last_lr()[0], w_sps=loss.w_sps, seconds=round(time.time() - began, 1),
                   phase=phase, phase_updates=scheduler.last_epoch, adam_steps=int(adam['step']),
                   first_batch_sha256=first_batch,
                   **{f'train_{k}': float(totals[i]/totals[-1]) for i, k in enumerate(keys)})
        if first_reference is not None:
            row.update(first_batch_sha256_reference=first_reference,
                       inputs_match_reference=expected_inputs.get(epoch + 1) == first_reference)
        if (epoch + 1) % int(cfg.trainer.val_every) == 0 or epoch + 1 == stop:
            s = summarize(gather_rows(measure(ddp, val, mine)))
            row.update({f'val_{k}': v for k, v in s.items()})
        if rank() == 0:
            with (out/'history.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print(f"[epoch {epoch+1}/{stop}] {row['seconds']:.0f}s w_sps {loss.w_sps} loss {row.get('train_all', float('nan')):.4f} "
                  f"top {row.get('train_top_slot_share', float('nan')):.2f} active {row.get('train_active_primitives', float('nan')):.1f}"
                  + (f" | val IoU {row['val_macro_iou']:.4f} active {row['val_active']:.2f} top {row['val_top_share']:.2f}"
                     if 'val_macro_iou' in row else ''), flush=True)
            if (epoch + 1) in keep:  # before last.pt: a checkpoint past epoch k always finds epoch_<k>.pt
                atomic_save(dict(model=model.state_dict(), epoch=epoch), out/f'checkpoints/epoch_{epoch+1}.pt')
            if (epoch + 1) % int(cfg.trainer.save_every) == 0 or epoch + 1 == stop:
                save(epoch)
        if (epoch + 1) % int(cfg.trainer.save_every) == 0 or epoch + 1 == stop:
            saved = epoch
        epoch_seconds.append(time.time() - began)
        if rank() == 0 and len(epoch_seconds) in (2, 10):
            per_epoch = float(np.median(epoch_seconds[1:])) if len(epoch_seconds) > 1 else epoch_seconds[0]
            (out/'PROJECTION.json').write_text(json.dumps(dict(
                measured_epochs=len(epoch_seconds), first_epoch_index=start, seconds_per_epoch=per_epoch,
                seconds_per_update=per_epoch/updates_per_epoch, remaining_epochs=stop - epoch - 1,
                remaining_hours=per_epoch*(stop - epoch - 1)/3600, total_hours=per_epoch*(stop - first)/3600), indent=1))
        dist.barrier()
        if (epoch + 1) in evaluate_at:
            evaluate_all(ddp, val, everything, out, epoch + 1)
            dist.barrier()
    else:
        if rank() == 0:
            atomic_save(dict(model=model.state_dict(), epoch=stop - 1), out/'checkpoints/final.pt')
            print('ARM_TRAINING_AND_EVALUATION_COMPLETE', flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--deadline', type=float, default=0.)
    ap.add_argument('--init', type=Path, default=None, help='model-only checkpoint to start from (trainer.start_epoch)')
    ap.add_argument('--smoke', type=int, default=0, help='local rehearsal: updates per epoch')
    ap.add_argument('--smoke-batch', type=int, default=4, help='local rehearsal only: objects per GPU (a shared laptop GPU)')
    ap.add_argument('--stop-after-epoch', type=int, default=0,
                    help='local rehearsal only: stop as at a deadline once this many epochs are done')
    ap.add_argument('--probe', type=int, default=0, help='the short test: this many updates of epoch 1, then PROBE.json')
    ap.add_argument('--probe-batch', type=int, default=0,
                    help='local rehearsal only: objects per GPU during --probe (when cluster batch exceeds laptop VRAM)')
    args = ap.parse_args()
    if (args.stop_after_epoch or args.smoke_batch != 4) and not args.smoke:
        raise ValueError('--stop-after-epoch and --smoke-batch are for the local rehearsal only')
    if args.probe_batch and not args.probe:
        raise ValueError('--probe-batch is for the local rehearsal of --probe only')
    main(args)

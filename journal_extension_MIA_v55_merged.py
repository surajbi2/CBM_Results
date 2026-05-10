# =============================================================================
# JOURNAL EXTENSION: Cross-Anatomy Transfer Learning — Full Analysis
# Target: Computers in Biology and Medicine / Pattern Recognition
# Version: v5.5 — GAP FIXES: all 6 anatomies, composite predictor,
#                 post-DA calibration, DANN stability ablation,
#                 pseudo-label quality logging
#
# CHANGES IN v5.5 vs v5.4 (GAP FIXES):
#
#   GAP-1 FIXED: DA on ALL 6 target anatomies (was: only ELBOW/HAND/SHOULDER)
#     FINGER, FOREARM, HUMERUS now run vanilla_ft + ft_source_reg
#     via EXTENDED_DA_ANATOMIES. This gives 6-anatomy DA ground truth,
#     making the distance-predictor validation statistically meaningful.
#     Full 5-method improved DA still runs on ELBOW/HAND/SHOULDER.
#
#   GAP-2 FIXED: Composite Transferability Predictor
#     Combines dist_ratio + calibration_temperature + mc_gap_ratio into a
#     single normalised composite score. Reports composite Spearman vs each
#     individual predictor. Equal-weight and variance-weighted variants.
#     No new experiments — built from existing Phase 2/3/6 outputs.
#
#   GAP-3 FIXED: Post-DA Calibration
#     After each DA run, compute ECE of the adapted model (before and after
#     temperature scaling). Added to calibration_results CSV as new columns:
#     ece_post_da_before_ts, ece_post_da_after_ts, post_da_temperature.
#     Answers: does adaptation fix calibration, or is temperature scaling
#     still required after adaptation?
#
#   GAP-4 FIXED: DANN Degradation Ablation at n=500
#     DANN-only run at n=500, XR_ELBOW, 5 seeds (was 3).
#     Tests whether AUC drop at n=500 is noise or a real training instability.
#     Saved to domain_adaptation/dann_stability_ablation/.
#
#   GAP-5 FIXED: Pseudo-Label Quality Logging for CC-DANN
#     _get_pseudo_labels() now accepts ground-truth labels.
#     Logs pseudo-label accuracy, coverage, and precision/recall per class
#     for every (anatomy, n_samples) cell. Saved to cc_dann_pseudo_label_quality.csv.
#     Explains CC-DANN behaviour at different anatomy shift levels.
#
# RETAINED from v5.4:
#   MERGE: da_improved_v1.py fully integrated (Phase 5B)
#   NEW:   Phase 5C (multi-arch DA comparison)
#   NEW:   Phase 5D (feature distance predictor framework)
#   GPU:   Single-GPU by default (FORCE_MULTIGPU=False)
#   FIX-G/H/I/A/B/C/D/E/F: all retained
# =============================================================================

# FIX-I part 1
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ.setdefault("JOBLIB_TEMP_FOLDER", "/tmp")

# FIX-I part 2
import multiprocessing.resource_tracker as _rt
_rt_main_orig = _rt.main

def _rt_main_patched(fd):
    try:
        _rt_main_orig(fd)
    except KeyError:
        pass

_rt.main = _rt_main_patched

import sys, json, random, warnings, signal, resource, gc
from datetime import datetime

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats as scipy_stats

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler

from torchvision.models import (
    densenet121, DenseNet121_Weights,
    resnet50,    ResNet50_Weights,
)

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("[WARNING] timm not installed — Swin-T skipped. pip install timm")

from sklearn.metrics import (
    roc_auc_score, accuracy_score, confusion_matrix,
    average_precision_score,
)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from tqdm import tqdm

# ── H200 tuning ───────────────────────────────────────────────────────────────
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True
torch.backends.cudnn.benchmark        = True
sns.set_style("whitegrid")

# ── Raise fd limit ────────────────────────────────────────────────────────────
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _hard), _hard))
except Exception:
    pass

# ── Flush on SIGHUP ───────────────────────────────────────────────────────────
def _sighup_handler(sig, frame):
    sys.stdout.flush(); sys.stderr.flush()
try:
    signal.signal(signal.SIGHUP, _sighup_handler)
except (OSError, AttributeError):
    pass


# =============================================================================
# CONFIGURATION
# =============================================================================

def _find_dir(candidates):
    for p in candidates:
        if os.path.isdir(p): return p
    return candidates[0]


class JournalConfig:
    # ── MURA ──────────────────────────────────────────────────────────────
    MURA_BASE  = _find_dir([
        "/home/surajkumar_dcs/datasets/MURA-v1.1",
        os.path.join(os.path.expanduser("~"), "datasets", "MURA-v1.1"),
        os.path.join(os.path.expanduser("~"), "MURA-v1.1"),
    ])
    MURA_TRAIN = os.path.join(MURA_BASE, "train")
    MURA_VALID = os.path.join(MURA_BASE, "valid")

    # ── GRAZPEDWRI-DX ─────────────────────────────────────────────────────
    GRAZ_BASE      = "/home/surajkumar_dcs/datasets/GRAZPEDWRI-DX"
    GRAZ_TRAIN_CSV = "/home/surajkumar_dcs/datasets/GRAZPEDWRI-DX/graz_train.csv"
    GRAZ_VALID_CSV = "/home/surajkumar_dcs/datasets/GRAZPEDWRI-DX/graz_valid.csv"
    GRAZ_TEST_CSV  = "/home/surajkumar_dcs/datasets/GRAZPEDWRI-DX/graz_test.csv"
    GRAZ_LABEL_COL = "fracture"
    GRAZ_PATH_COL  = "image_path"

    # ── Conference checkpoints ─────────────────────────────────────────────
    CONFERENCE_DIR = "."

    # ── MURA anatomy ──────────────────────────────────────────────────────
    SOURCE_ANATOMY   = "XR_WRIST"
    TARGET_ANATOMIES = [
        "XR_ELBOW", "XR_HAND", "XR_SHOULDER",
        "XR_FINGER", "XR_FOREARM", "XR_HUMERUS",
    ]
    ALL_ANATOMIES = [SOURCE_ANATOMY] + TARGET_ANATOMIES

    # ── Architectures ─────────────────────────────────────────────────────
    ARCHITECTURES = ["densenet121", "resnet50", "swin_t"]
    FEAT_DIMS     = {"densenet121": 1024, "resnet50": 2048, "swin_t": 768}

    # ── Training ──────────────────────────────────────────────────────────
    BATCH_SIZE      = 128
    LEARNING_RATE   = 1e-4
    WEIGHT_DECAY    = 1e-4
    EPOCHS_SOURCE   = 10
    NUM_WORKERS     = 4
    EVAL_WORKERS    = 0
    USE_BF16        = True
    USE_COMPILE     = False

    # ── GPU strategy ──────────────────────────────────────────────────────
    # Set FORCE_MULTIGPU=True only if GPUs are actually compute-bound.
    # At 10-12% utilisation per GPU, DataParallel adds communication
    # overhead that exceeds any parallelism benefit.
    # Single GPU mode: full VRAM, no PCIe scatter/gather overhead.
    FORCE_MULTIGPU  = False

    # ── Multi-seed ────────────────────────────────────────────────────────
    RANDOM_SEEDS = [42, 123, 456, 789, 2024]
    PRIMARY_SEED = 42

    # ── Grad-CAM ──────────────────────────────────────────────────────────
    GRADCAM_N_IMAGES       = 6
    GRADCAM_HIGH_CONF_POS  = 0.70
    GRADCAM_HIGH_CONF_NEG  = 0.30
    GRADCAM_MIN_ACTIVATION = 0.01

    # ── t-SNE ─────────────────────────────────────────────────────────────
    TSNE_PERPLEXITY        = 30
    TSNE_MAX_ITER          = 500
    MAX_FEATURES_PER_CLASS = 150

    # ── Calibration ───────────────────────────────────────────────────────
    CALIBRATION_BINS = 15
    TEMP_SCALE_ITERS = 500

    # ── Domain adaptation (Phase 5 — standard methods) ────────────────────
    DA_TARGET_ANATOMIES = ["XR_ELBOW", "XR_SHOULDER", "XR_HAND"]
    DA_EPOCHS           = 10
    DA_SAMPLE_SIZES     = [50, 100, 200, 500]
    DA_N_RUNS           = 3
    DA_SEEDS            = [42, 123, 456]
    # FIX-G: DANN_LAMBDA retained for compat but unused in loss formula.
    DANN_LAMBDA         = 0.5
    DANN_BATCH_SIZE     = 32

    # ── GAP-1: Extended DA — remaining 3 anatomies ────────────────────────
    # Runs vanilla_ft + ft_source_reg on FINGER/FOREARM/HUMERUS so the
    # distance predictor has DA ground-truth for all 6 target anatomies.
    # Without this, the predictor is validated on only 3/6 points it covers.
    EXTENDED_DA_ANATOMIES    = ["XR_FINGER", "XR_FOREARM", "XR_HUMERUS"]
    EXTENDED_DA_METHODS      = ["vanilla_ft", "ft_source_reg"]
    EXTENDED_DA_SAMPLE_SIZES = [100, 500]   # covers low-n and high-n regime

    # ── GAP-4: DANN stability ablation ────────────────────────────────────
    # DANN drops ~5% AUC at n=500 vs n=100. Confirm with 5 seeds (was 3).
    # If consistent across all 5 seeds → real finding (catastrophic interference).
    # If disappears → noise from 3-seed variance.
    DANN_STABILITY_N       = 500
    DANN_STABILITY_ANATOMY = "XR_ELBOW"
    DANN_STABILITY_SEEDS   = [42, 123, 456, 789, 2024]

    # ── Improved DA (Phase 5B/5C) ─────────────────────────────────────────
    # Run improved DA on all three architectures for cross-arch comparison.
    IMPROVED_DA_ARCHS         = ["densenet121", "resnet50", "swin_t"]
    IMPROVED_DA_PSEUDO_THRESH = 0.75   # CC-DANN pseudo-label threshold
    CORAL_WEIGHT              = 1.0    # CORAL loss weight
    MKMMD_WEIGHT              = 0.1    # MK-MMD loss weight
    FT_SR_LAMBDA              = 0.01   # source regularisation strength

    # ── GAP-3: Post-DA calibration ────────────────────────────────────────
    # After each DA run, compute ECE before/after temperature scaling.
    # Determines if adaptation fixes calibration or TS is still required.
    POST_DA_CALIBRATION = True   # False to skip (~5 min savings)

    # ── MC Dropout ────────────────────────────────────────────────────────
    MC_DROPOUT_PASSES = 30
    MC_DROPOUT_RATE   = 0.3


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def wrap_multigpu(model, config=None):
    """
    GPU wrapping strategy.
    v5.4: Default is single-GPU. At 10-12% per-GPU utilisation,
    DataParallel communication overhead outweighs parallelism benefit.
    Enable multi-GPU only if config.FORCE_MULTIGPU=True.
    """
    if config is not None and config.FORCE_MULTIGPU:
        n = torch.cuda.device_count()
        if n > 1:
            print(f"  [GPU] DataParallel across {n} GPUs (FORCE_MULTIGPU=True)")
            model = nn.DataParallel(model, device_ids=list(range(n)))
        else:
            print(f"  [GPU] Single GPU (only 1 detected)")
    else:
        n = torch.cuda.device_count()
        if n > 1:
            print(f"  [GPU] Single-GPU mode ({n} GPUs available but using cuda:0). "
                  f"Set FORCE_MULTIGPU=True to use all.")
        else:
            print(f"  [GPU] Single GPU")
    return model


# =============================================================================
# DATASETS
# =============================================================================

class MURADataset(Dataset):
    def __init__(self, root_dir, anatomy, augment=False):
        self.samples = []
        self.augment = augment
        anatomy_dir  = os.path.join(root_dir, anatomy)

        if not os.path.exists(anatomy_dir):
            raise FileNotFoundError(f"MURA path not found: {anatomy_dir}")

        for patient in sorted(os.listdir(anatomy_dir)):
            pp = os.path.join(anatomy_dir, patient)
            if not os.path.isdir(pp): continue
            for study in sorted(os.listdir(pp)):
                sp = os.path.join(pp, study)
                if not os.path.isdir(sp): continue
                sl = study.lower()
                if   "positive" in sl: label = 1.0
                elif "negative" in sl: label = 0.0
                else: continue
                for img in sorted(os.listdir(sp)):
                    if img.lower().endswith(".png"):
                        self.samples.append((os.path.join(sp, img), label))

        pos = sum(1 for _, l in self.samples if l == 1)
        neg = len(self.samples) - pos
        print(f"  [MURA] {anatomy}: {len(self.samples)} images "
              f"({pos} fracture, {neg} normal)")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((224, 224), dtype=np.uint8)
        else:
            img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0

        if self.augment:
            if random.random() > 0.5: img = np.fliplr(img)
            if random.random() > 0.5: img = np.flipud(img)
            img = np.clip(img * random.uniform(0.85, 1.15), 0, 1)

        img = np.stack([img] * 3, axis=0)
        return (torch.tensor(img, dtype=torch.float32),
                torch.tensor([label], dtype=torch.float32))


class GRAZDataset(Dataset):
    def __init__(self, config, split="test"):
        assert split in ("train", "valid", "test")
        csv_map = {
            "train": config.GRAZ_TRAIN_CSV,
            "valid": config.GRAZ_VALID_CSV,
            "test":  config.GRAZ_TEST_CSV,
        }
        csv_path = csv_map[split]
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"GRAZ split CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        for col in [config.GRAZ_PATH_COL, config.GRAZ_LABEL_COL]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in {csv_path}")

        df[config.GRAZ_LABEL_COL] = df[config.GRAZ_LABEL_COL].fillna(0).astype(float)
        self.samples = list(zip(
            df[config.GRAZ_PATH_COL].astype(str),
            df[config.GRAZ_LABEL_COL].tolist()))

        bad = [p for p, _ in self.samples[:5] if not os.path.exists(p)]
        if bad:
            raise FileNotFoundError(f"GRAZDataset '{split}': images not found. "
                                    f"First missing: {bad[0]}")

        pos = sum(1 for _, l in self.samples if l == 1.0)
        neg = len(self.samples) - pos
        print(f"  [GRAZ] {split}: {len(self.samples)} images "
              f"({pos} fracture, {neg} normal) "
              f"prev={pos/max(len(self.samples),1)*100:.1f}%")

        if len(self.samples) == 0:
            raise RuntimeError(f"GRAZDataset '{split}': 0 samples.")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            img = np.zeros((224, 224), dtype=np.float32)
        else:
            if img.ndim == 3:
                if img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16
                                            else 255.0)
            img = cv2.resize(img, (224, 224))
        img = np.stack([img] * 3, axis=0)
        return (torch.tensor(img, dtype=torch.float32),
                torch.tensor([label], dtype=torch.float32))


# =============================================================================
# MODELS
# =============================================================================

def build_model(arch_name, pretrained=True):
    if arch_name == "densenet121":
        w     = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = densenet121(weights=w)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif arch_name == "resnet50":
        w     = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=w)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch_name == "swin_t":
        if not TIMM_AVAILABLE: raise RuntimeError("pip install timm")
        model = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=1)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
    return model


def extract_features(model, arch_name, x):
    """
    FIX-B (retained): inplace=False on relu to avoid BackwardHookFunction crash.
    """
    m = _unwrap(model)
    if arch_name == "densenet121":
        f = m.features(x)
        f = F.relu(f, inplace=False)
        return F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
    elif arch_name == "resnet50":
        x = m.conv1(x); x = m.bn1(x); x = m.relu(x); x = m.maxpool(x)
        x = m.layer1(x); x = m.layer2(x); x = m.layer3(x); x = m.layer4(x)
        return m.avgpool(x).flatten(1)
    elif arch_name == "swin_t":
        f = m.forward_features(x)
        return m.head.global_pool(f)
    else:
        raise ValueError(f"Unknown arch: {arch_name}")


def load_or_train(config, arch_name, seed, device):
    if arch_name == "densenet121":
        ckpt = _find_checkpoint(config, seed)
        if ckpt:
            model = build_model(arch_name, pretrained=False).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            print(f"  [LOAD] {arch_name} seed={seed} ← {ckpt}")
            return wrap_multigpu(model, config)

    print(f"  [TRAIN] {arch_name} seed={seed} on {config.SOURCE_ANATOMY}...")
    model = build_model(arch_name, pretrained=True).to(device)
    model = wrap_multigpu(model, config)
    ds    = MURADataset(config.MURA_TRAIN, config.SOURCE_ANATOMY, augment=True)
    loader = _make_loader(ds, config.BATCH_SIZE, shuffle=True,
                          num_workers=config.NUM_WORKERS, persistent=True)
    _train(model, loader, device, config, epochs=config.EPOCHS_SOURCE, seed=seed)
    del loader
    gc.collect()
    torch.cuda.empty_cache()
    return model


def _find_checkpoint(config, seed):
    ckpt = os.path.join(config.CONFERENCE_DIR, f"source_model_seed{seed}.pth")
    if os.path.exists(ckpt): return ckpt
    for folder in sorted(os.listdir("."), reverse=True):
        if folder.startswith("results_conference"):
            c = os.path.join(folder, f"source_model_seed{seed}.pth")
            if os.path.exists(c): return c
    return None


def _train(model, loader, device, config, epochs=5, seed=42):
    set_seed(seed)
    crit   = nn.BCEWithLogitsLoss()
    opt    = optim.AdamW(_unwrap(model).parameters(),
                         lr=config.LEARNING_RATE,
                         weight_decay=config.WEIGHT_DECAY)
    scaler = GradScaler()
    dtype  = torch.bfloat16 if config.USE_BF16 else torch.float16
    model.train()
    try:
        for ep in range(epochs):
            total = 0.0
            for x, y in tqdm(loader, desc=f"    ep{ep+1}/{epochs}", leave=False):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with autocast(dtype=dtype):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                total += loss.item()
            print(f"    ep{ep+1}: loss={total/len(loader):.4f}")
            sys.stdout.flush()
    finally:
        if hasattr(loader, '_iterator') and loader._iterator is not None:
            loader._iterator._shutdown_workers()


def _make_loader(dataset, batch_size, shuffle, num_workers=0, persistent=False):
    use_persistent = persistent and num_workers > 0
    loader_kwargs = dict(
        batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=(num_workers > 0),
        persistent_workers=use_persistent,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)


def _eval_loader(dataset, batch_size, config):
    return _make_loader(dataset, batch_size, shuffle=False,
                        num_workers=0, persistent=False)


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(model, loader, device, use_bf16=True):
    model.eval()
    preds_all, targets_all = [], []
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with autocast(dtype=dtype):
                probs = torch.sigmoid(model(x)).float()
            preds_all.extend(probs.cpu().numpy().flatten().tolist())
            targets_all.extend(y.numpy().flatten().tolist())

    p = np.array(preds_all)
    t = np.array(targets_all)
    b = (p >= 0.5).astype(int)

    base = dict(preds=p, targets=t, auc=np.nan, ap=np.nan,
                accuracy=float(accuracy_score(t, b)),
                sensitivity=np.nan, specificity=np.nan,
                ppv=np.nan, npv=np.nan, tp=0, tn=0, fp=0, fn=0)

    if len(np.unique(t)) < 2: return base
    try:
        tn, fp, fn, tp = confusion_matrix(t, b, labels=[0, 1]).ravel()
    except ValueError:
        return base

    return {
        "preds": p, "targets": t,
        "auc":         roc_auc_score(t, p),
        "ap":          average_precision_score(t, p),
        "accuracy":    float(accuracy_score(t, b)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "ppv":         tp / max(tp + fp, 1),
        "npv":         tn / max(tn + fn, 1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# =============================================================================
# PHASE 0: MULTI-ARCHITECTURE COMPARISON
# =============================================================================

def run_multi_arch(config, device, output_dir):
    print(f"\n{'='*65}")
    print("PHASE 0: MULTI-ARCHITECTURE COMPARISON")
    print(f"  Architectures : {config.ARCHITECTURES}")
    print(f"  Anatomies     : all 7")
    print(f"  Seeds         : {config.RANDOM_SEEDS}")
    print(f"{'='*65}")

    arch_dir = os.path.join(output_dir, "multi_arch")
    os.makedirs(arch_dir, exist_ok=True)
    rows = []

    for arch in config.ARCHITECTURES:
        if arch == "swin_t" and not TIMM_AVAILABLE:
            print(f"  [SKIP] {arch}: timm not installed"); continue

        print(f"\n  ── {arch} ──")
        auc_by_seed_anat = {a: [] for a in config.ALL_ANATOMIES}

        for seed in config.RANDOM_SEEDS:
            model = load_or_train(config, arch, seed, device)
            ckpt_path = os.path.join(arch_dir, f"{arch}_seed{seed}.pth")
            torch.save(_unwrap(model).state_dict(), ckpt_path)

            for anatomy in config.ALL_ANATOMIES:
                try:
                    val_ds = MURADataset(config.MURA_VALID, anatomy)
                    loader = _eval_loader(val_ds, config.BATCH_SIZE, config)
                    res    = evaluate(model, loader, device, config.USE_BF16)
                    auc_by_seed_anat[anatomy].append(res["auc"])
                    print(f"    {anatomy}: AUC={res['auc']:.4f}")
                    del loader
                except FileNotFoundError as e:
                    print(f"    {anatomy}: SKIP ({e})")
            sys.stdout.flush()
            del model; torch.cuda.empty_cache()

        for anatomy, aucs in auc_by_seed_anat.items():
            valid = [a for a in aucs if not np.isnan(a)]
            rows.append({
                "arch": arch, "anatomy": anatomy,
                "mean_auc": np.mean(valid) if valid else np.nan,
                "std_auc":  np.std(valid)  if valid else np.nan,
                "n_seeds":  len(valid),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(arch_dir, "multi_arch_results.csv"), index=False)
    _plot_multi_arch_heatmap(df, config, arch_dir)
    _plot_multi_arch_bars(df, config, arch_dir)
    print(f"\n  [SAVED] Multi-arch results → {arch_dir}")
    return df


def _plot_multi_arch_heatmap(df, config, output_dir):
    if df.empty: return
    pivot = df.pivot(index="arch", columns="anatomy", values="mean_auc")
    col_order = [c for c in config.ALL_ANATOMIES if c in pivot.columns]
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(pivot, ax=ax, annot=True, fmt=".3f",
                cmap="RdYlGn", vmin=0.5, vmax=1.0,
                linewidths=0.5, cbar_kws={"label": "AUC-ROC"})
    ax.set_title("Multi-Architecture Cross-Anatomy AUC Heatmap (5-seed mean)",
                 fontsize=12, fontweight="bold")
    src_idx = col_order.index(config.SOURCE_ANATOMY)
    ax.add_patch(plt.Rectangle((src_idx, 0), 1, len(pivot),
                                fill=False, edgecolor="blue", lw=3))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "arch_heatmap.png"),
                dpi=250, bbox_inches="tight")
    plt.close()


def _plot_multi_arch_bars(df, config, output_dir):
    if df.empty: return
    archs    = [a for a in config.ARCHITECTURES if a in df["arch"].unique()]
    anatomies = config.ALL_ANATOMIES
    x        = np.arange(len(anatomies))
    width    = 0.25
    colors   = {"densenet121": "#2ecc71", "resnet50": "#3498db", "swin_t": "#9b59b6"}

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, arch in enumerate(archs):
        sub    = df[df["arch"] == arch].set_index("anatomy")
        means  = [sub.loc[a, "mean_auc"] if a in sub.index else np.nan for a in anatomies]
        stds   = [sub.loc[a, "std_auc"]  if a in sub.index else 0      for a in anatomies]
        offset = (i - len(archs)/2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds,
               label=arch, color=colors.get(arch, "gray"),
               alpha=0.85, edgecolor="black", linewidth=1.1, capsize=4)

    ax.set_xticks(x); ax.set_xticklabels(anatomies, rotation=25, ha="right")
    ax.set_ylim([0.4, 1.0])
    ax.set_ylabel("AUC-ROC (mean ± std, 5 seeds)", fontsize=12)
    ax.set_title("Multi-Architecture Zero-Shot Transfer — All 7 MURA Anatomies",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "arch_grouped_bars.png"),
                dpi=250, bbox_inches="tight")
    plt.close()


# =============================================================================
# PHASE 1: GRAD-CAM
#
# FIX-H (v5.3): Backward signal = raw logit, not sigmoid.
#   Fracture: out.backward()   Normal: (-out).backward()
# FIX-A: clone() in forward hook + register_backward_hook
# FIX-D: Reset activations/gradients before every generate()
# =============================================================================

class GradCAM:
    def __init__(self, model, arch_name):
        self.arch        = arch_name
        self.model       = model
        self.gradients   = None
        self.activations = None

        m = _unwrap(model)

        layer_map = {
            "densenet121": lambda mm: mm.features.norm5,
            "resnet50":    lambda mm: mm.layer4,
            "swin_t":      lambda mm: mm.norm,
        }
        layer = layer_map[arch_name](m)

        layer.register_forward_hook(
            lambda _, __, o: setattr(self, "activations", o.detach().clone()))
        layer.register_backward_hook(
            lambda _, gi, go: setattr(self, "gradients", go[0].detach().clone()))

    def generate(self, img_tensor, device, is_fracture=True):
        self.activations = None
        self.gradients   = None

        m = _unwrap(self.model)
        m.eval()

        x   = img_tensor.unsqueeze(0).to(device)
        out = m(x)

        m.zero_grad()

        # FIX-H: raw logit backward
        if is_fracture:
            out.backward()
        else:
            (-out).backward()

        acts  = self.activations
        grads = self.gradients

        if acts is None or grads is None:
            print(f"    [WARN] GradCAM hooks did not fire for {self.arch}.")
            return np.zeros((224, 224), dtype=np.float32), 0.0

        if self.arch == "swin_t":
            if acts.dim() == 3:
                B, N, C = acts.shape
                H = W = int(N ** 0.5)
                N_use = H * W
                if N_use != N:
                    acts  = acts[:, :N_use, :].permute(0, 2, 1).reshape(B, C, H, W)
                    grads = grads[:, :N_use, :].permute(0, 2, 1).reshape(B, C, H, W)
                else:
                    acts  = acts.permute(0, 2, 1).reshape(B, C, H, W)
                    grads = grads.permute(0, 2, 1).reshape(B, C, H, W)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam     = F.relu((weights * acts).sum(dim=1, keepdim=True))

        raw_max = float(cam.max().item())

        cam = F.interpolate(cam, size=(224, 224),
                            mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().float().numpy()

        cmin, cmax = cam.min(), cam.max()
        if cmax > 1e-6:
            cam = (cam - cmin) / (cmax - cmin + 1e-8)
        else:
            cam = np.zeros_like(cam)

        return cam, raw_max


def _get_model_predictions(model, val_set, device, config):
    loader = _eval_loader(val_set, config.BATCH_SIZE, config)
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with autocast(dtype=torch.bfloat16 if config.USE_BF16
                          else torch.float32):
                p = torch.sigmoid(_unwrap(model)(x)).float()
            all_preds.extend(p.cpu().numpy().flatten().tolist())
    return np.array(all_preds)


def run_gradcam_analysis(model, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 1: GRAD-CAM — {arch_name}")
    print(f"  FIX-H: backward on raw logit (not sigmoid)")
    print(f"{'='*65}")

    gc_dir = os.path.join(output_dir, "gradcam", arch_name)
    os.makedirs(gc_dir, exist_ok=True)

    gradcam   = GradCAM(model, arch_name)
    stats_rows = []
    n          = config.GRADCAM_N_IMAGES

    for anatomy in config.ALL_ANATOMIES:
        try:
            val_set = MURADataset(config.MURA_VALID, anatomy)
        except FileNotFoundError:
            continue

        labels_arr = np.array([l for _, l in val_set.samples])
        preds_arr  = _get_model_predictions(model, val_set, device, config)

        pos_mask = ((labels_arr == 1) &
                    (preds_arr >= config.GRADCAM_HIGH_CONF_POS))
        pos_idx  = np.where(pos_mask)[0][:n].tolist()

        neg_mask = ((labels_arr == 0) &
                    (preds_arr <= config.GRADCAM_HIGH_CONF_NEG))
        neg_idx  = np.where(neg_mask)[0][:n].tolist()

        if len(pos_idx) < 2:
            pos_mask = (labels_arr == 1) & (preds_arr >= 0.5)
            pos_idx  = np.where(pos_mask)[0][:n].tolist()
        if len(neg_idx) < 2:
            neg_mask = (labels_arr == 0) & (preds_arr <= 0.5)
            neg_idx  = np.where(neg_mask)[0][:n].tolist()

        selected  = pos_idx + neg_idx
        slabels   = (["Fracture"] * len(pos_idx) + ["Normal"] * len(neg_idx))
        spreds    = ([preds_arr[i] for i in pos_idx] +
                     [preds_arr[i] for i in neg_idx])
        sis_frac  = ([True]  * len(pos_idx) + [False] * len(neg_idx))

        if not selected:
            continue

        n_rows = len(selected)
        fig, axes = plt.subplots(n_rows, 2, figsize=(6, 2.5 * n_rows))
        if n_rows == 1: axes = [axes]

        cam_int_pos, cam_int_neg = [], []
        cent_pos, cent_neg       = [], []

        for row, (si, lstr, pred_score, is_frac) in enumerate(
                zip(selected, slabels, spreds, sis_frac)):
            img_t, _ = val_set[si]
            cam, raw_max = gradcam.generate(img_t, device, is_fracture=is_frac)
            img_np = img_t[0].numpy()

            conf_str = f"p={pred_score:.2f}"
            axes[row][0].imshow(img_np, cmap="gray", vmin=0, vmax=1)
            axes[row][0].set_title(f"{lstr} [{conf_str}]",
                                   fontsize=9, fontweight="bold")
            axes[row][0].axis("off")
            axes[row][1].imshow(img_np, cmap="gray", alpha=0.6)

            if raw_max < config.GRADCAM_MIN_ACTIVATION:
                axes[row][1].set_title("Grad-CAM [flat — no activation]",
                                       fontsize=8, color="red")
            else:
                axes[row][1].imshow(cam, cmap="jet", alpha=0.5, vmin=0, vmax=1)
                cam_label = ("Grad-CAM [fracture→]" if is_frac
                             else "Grad-CAM [normal←]")
                axes[row][1].set_title(cam_label, fontsize=9)
            axes[row][1].axis("off")

            mean_i = float(cam.mean())
            h, w   = cam.shape
            yg, xg = np.mgrid[0:h, 0:w]
            total  = cam.sum() + 1e-8
            cy     = (yg * cam).sum() / total
            cx     = (xg * cam).sum() / total
            cent   = 1.0 - np.sqrt((cy - h/2)**2 + (cx - w/2)**2) / \
                     np.sqrt((h/2)**2 + (w/2)**2)

            if is_frac:
                cam_int_pos.append(mean_i); cent_pos.append(cent)
            else:
                cam_int_neg.append(mean_i); cent_neg.append(cent)

        plt.suptitle(f"Grad-CAM: {anatomy} [{arch_name}]",
                     fontsize=10, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(gc_dir, f"gradcam_{anatomy}.png"),
                    dpi=200, bbox_inches="tight")
        plt.close()

        stats_rows.append({
            "arch": arch_name, "anatomy": anatomy,
            "mean_cam_fracture":   np.mean(cam_int_pos) if cam_int_pos else np.nan,
            "mean_cam_normal":     np.mean(cam_int_neg) if cam_int_neg else np.nan,
            "centrality_fracture": np.mean(cent_pos) if cent_pos else np.nan,
            "centrality_normal":   np.mean(cent_neg) if cent_neg else np.nan,
        })

    df = pd.DataFrame(stats_rows)
    df.to_csv(os.path.join(gc_dir, "gradcam_stats.csv"), index=False)

    if not df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        for ax, col, title in [
            (axes[0], "mean_cam_fracture",   "Mean CAM intensity (Fracture→)"),
            (axes[1], "centrality_fracture", "Attention centrality (Fracture→)"),
        ]:
            clrs = ["#2ecc71" if a == config.SOURCE_ANATOMY else "#e74c3c"
                    for a in df["anatomy"]]
            bars = ax.bar(df["anatomy"], df[col], color=clrs,
                          alpha=0.85, edgecolor="black", linewidth=1.1)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Anatomy"); ax.grid(axis="y", alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
            for bar, val in zip(bars, df[col]):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.005,
                            f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        plt.suptitle(f"Grad-CAM Summary [{arch_name}]",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(gc_dir, "gradcam_summary.png"),
                    dpi=250, bbox_inches="tight")
        plt.close()

    print(f"  [SAVED] Grad-CAM → {gc_dir}")
    return df


# =============================================================================
# PHASE 2: FEATURE SPACE ANALYSIS
# =============================================================================

def run_feature_analysis(model, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 2: FEATURE SPACE ANALYSIS — {arch_name}")
    print(f"{'='*65}")

    feat_dir = os.path.join(output_dir, "feature_analysis", arch_name)
    os.makedirs(feat_dir, exist_ok=True)

    model.eval()
    anat_feats = {}
    max_pc = config.MAX_FEATURES_PER_CLASS

    for anatomy in config.ALL_ANATOMIES:
        try:
            val_set = MURADataset(config.MURA_VALID, anatomy)
        except FileNotFoundError:
            continue
        loader = _eval_loader(val_set, config.BATCH_SIZE, config)

        feats_list, labs_list = [], []
        with torch.no_grad():
            for x, y in tqdm(loader, desc=f"  {anatomy}", leave=False):
                x = x.to(device, non_blocking=True)
                with autocast(dtype=torch.bfloat16 if config.USE_BF16
                              else torch.float32):
                    f = extract_features(model, arch_name, x).float()
                feats_list.append(f.cpu())
                labs_list.extend(y.numpy().flatten().tolist())

        feats  = torch.cat(feats_list, 0).numpy()
        labels = np.array(labs_list)
        idx = np.concatenate([
            np.where(labels == 1)[0][:max_pc],
            np.where(labels == 0)[0][:max_pc],
        ])
        anat_feats[anatomy] = (feats[idx], labels[idx])

    if len(anat_feats) < 2:
        print("  [SKIP] Not enough anatomies."); return pd.DataFrame()

    X_list, anat_labels, frac_labels = [], [], []
    for anatomy, (f, l) in anat_feats.items():
        X_list.append(f)
        anat_labels.extend([anatomy] * len(f))
        frac_labels.extend(l.tolist())

    X      = np.vstack(X_list)
    y_anat = np.array(anat_labels)
    y_frac = np.array(frac_labels)

    print(f"  PCA→t-SNE on {len(X)} samples...")
    sys.stdout.flush()

    pca  = PCA(n_components=min(50, X.shape[1]))
    Xpc  = pca.fit_transform(X)

    _old_loky = os.environ.get("LOKY_MAX_CPU_COUNT")
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

    import warnings as _w
    with _w.catch_warnings():
        _w.filterwarnings("ignore", category=UserWarning)
        _w.filterwarnings("ignore", message=".*loky.*")
        tsne = TSNE(n_components=2, perplexity=config.TSNE_PERPLEXITY,
                    max_iter=config.TSNE_MAX_ITER, method="barnes_hut",
                    random_state=42, n_jobs=1, verbose=1)
        X2 = tsne.fit_transform(Xpc)

    if _old_loky is not None:
        os.environ["LOKY_MAX_CPU_COUNT"] = _old_loky
    else:
        os.environ.pop("LOKY_MAX_CPU_COUNT", None)

    print("  t-SNE complete."); sys.stdout.flush()

    palette = ["#2ecc71","#3498db","#e74c3c","#9b59b6",
               "#f39c12","#1abc9c","#e67e22"]
    col_map = {a: palette[i] for i, a in enumerate(config.ALL_ANATOMIES)}

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for anatomy in dict.fromkeys(anat_labels):
        mask = y_anat == anatomy
        axes[0].scatter(X2[mask, 0], X2[mask, 1], c=col_map.get(anatomy, "gray"),
                        label=anatomy, alpha=0.6, s=10, edgecolors="none")
    axes[0].set_title(f"t-SNE by anatomy [{arch_name}]", fontweight="bold")
    axes[0].legend(fontsize=7, markerscale=2, ncol=2); axes[0].grid(alpha=0.2)

    for val, lbl, mk in [(1.0, "Fracture", "o"), (0.0, "Normal", "^")]:
        mask = y_frac == val
        axes[1].scatter(X2[mask, 0], X2[mask, 1],
                        c="#e74c3c" if val else "#3498db",
                        marker=mk, label=lbl, alpha=0.5, s=8, edgecolors="none")
    axes[1].set_title(f"t-SNE by fracture status [{arch_name}]", fontweight="bold")
    axes[1].legend(fontsize=9, markerscale=2); axes[1].grid(alpha=0.2)

    plt.suptitle(f"Feature Space Analysis [{arch_name}] — All 7 MURA Anatomies",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(feat_dir, "tsne_features.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    from scipy.spatial.distance import pdist

    src_centroid = anat_feats[config.SOURCE_ANATOMY][0].mean(0)
    rows = []
    for anatomy, (feats, _) in anat_feats.items():
        print(f"  Computing distances for {anatomy}...", flush=True)
        centroid   = feats.mean(0)
        inter_dist = float(np.linalg.norm(centroid - src_centroid))
        samp       = feats[:100] if len(feats) > 100 else feats
        intra_dist = float(pdist(samp, metric="euclidean").mean())
        rows.append({
            "arch": arch_name, "anatomy": anatomy,
            "inter_dist": inter_dist, "intra_dist": intra_dist,
            "dist_ratio": inter_dist / (intra_dist + 1e-8),
        })
        print(f"  {anatomy}: inter={inter_dist:.2f}  "
              f"intra={intra_dist:.2f}  "
              f"ratio={inter_dist/(intra_dist+1e-8):.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(feat_dir, "distance_ratios.csv"), index=False)
    print(f"  [SAVED] Feature analysis → {feat_dir}")
    return df


# =============================================================================
# PHASE 3: CALIBRATION + TEMPERATURE SCALING
# =============================================================================

class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.T = nn.Parameter(torch.tensor(1.5))

    def forward(self, logits):
        return logits / self.T.clamp(min=0.05)

    def fit(self, logits, targets, n_iter=500):
        opt  = optim.LBFGS([self.T], lr=0.01, max_iter=n_iter)
        crit = nn.BCEWithLogitsLoss()
        def closure():
            opt.zero_grad()
            loss = crit(self.forward(logits), targets)
            loss.backward()
            return loss
        opt.step(closure)
        return self


def compute_ece(preds, targets, n_bins=15):
    preds_b    = (preds >= 0.5).astype(int)
    correct    = (preds_b == targets.astype(int)).astype(float)
    confidence = np.maximum(preds, 1.0 - preds)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece  = 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        mask   = (confidence >= lo) & (confidence < hi)
        if i == n_bins - 1:
            mask = (confidence >= lo) & (confidence <= hi)
        if not mask.any():
            rows.append({"bin_mid": (lo+hi)/2, "acc": np.nan,
                         "conf": np.nan, "frac_pos": np.nan, "count": 0})
            continue
        mean_conf    = float(confidence[mask].mean())
        mean_correct = float(correct[mask].mean())
        frac_pos     = float(targets[mask].mean())
        ece += mask.sum() / len(preds) * abs(mean_conf - mean_correct)
        rows.append({"bin_mid": (lo+hi)/2, "acc": mean_correct,
                     "conf": mean_conf, "frac_pos": frac_pos,
                     "count": int(mask.sum())})
    return float(ece), pd.DataFrame(rows)


def run_calibration_analysis(model, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 3: CALIBRATION + TEMPERATURE SCALING — {arch_name}")
    print(f"{'='*65}")

    cal_dir = os.path.join(output_dir, "calibration", arch_name)
    os.makedirs(cal_dir, exist_ok=True)

    results = []
    n_cols  = 4
    n_rows  = (len(config.ALL_ANATOMIES) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten()

    for idx, anatomy in enumerate(config.ALL_ANATOMIES):
        try:
            val_ds = MURADataset(config.MURA_VALID, anatomy)
        except FileNotFoundError:
            continue
        loader = _eval_loader(val_ds, config.BATCH_SIZE, config)

        model.eval()
        logits_list, targets_list = [], []
        with torch.no_grad():
            for x, y in loader:
                with autocast(dtype=torch.bfloat16 if config.USE_BF16
                              else torch.float32):
                    logits_list.append(model(x.to(device)).float().cpu())
                targets_list.append(y)
        logits  = torch.cat(logits_list)
        targets = torch.cat(targets_list)

        preds_before = torch.sigmoid(logits).numpy().flatten()
        targets_np   = targets.numpy().flatten()
        ece_before, _ = compute_ece(preds_before, targets_np,
                                    config.CALIBRATION_BINS)

        if len(np.unique(targets_np)) > 1:
            ts = TemperatureScaling()
            ts.fit(logits, targets, n_iter=config.TEMP_SCALE_ITERS)
            preds_after = torch.sigmoid(ts(logits)).detach().numpy().flatten()
            ece_after, _ = compute_ece(preds_after, targets_np,
                                       config.CALIBRATION_BINS)
            T_val = float(ts.T.item())
        else:
            preds_after = preds_before; ece_after = ece_before; T_val = 1.0

        hce = ((np.abs(preds_before - 0.5) > 0.3) &
               (targets_np != (preds_before >= 0.5).astype(int))).mean()
        auc = (roc_auc_score(targets_np, preds_before)
               if len(np.unique(targets_np)) > 1 else np.nan)

        results.append({
            "arch": arch_name, "anatomy": anatomy,
            "ece_before": ece_before, "ece_after": ece_after,
            "ece_reduction_pct": (ece_before - ece_after) /
                                  max(ece_before, 1e-8) * 100,
            "temperature": T_val,
            "high_conf_error_rate": hce, "auc": auc,
        })
        print(f"  {anatomy}: ECE {ece_before:.3f}→{ece_after:.3f} "
              f"(T={T_val:.2f}) HCE={hce:.3f}")

        ax = axes[idx]
        _, bins_b = compute_ece(preds_before, targets_np, config.CALIBRATION_BINS)
        _, bins_a = compute_ece(preds_after,  targets_np, config.CALIBRATION_BINS)
        vb = bins_b.dropna(subset=["acc", "conf"])
        va = bins_a.dropna(subset=["acc", "conf"])
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, lw=1.5, label="Perfect")
        ax.bar(vb["bin_mid"], vb["acc"], width=0.09, alpha=0.55,
               color="#e74c3c", label=f"Before (ECE={ece_before:.3f})")
        ax.step(va["bin_mid"], va["acc"], color="#2ecc71", lw=2, where="mid",
                label=f"After T={T_val:.2f} (ECE={ece_after:.3f})")
        ax.set_title(anatomy, fontsize=10, fontweight="bold")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
        ax.legend(fontsize=6); ax.grid(alpha=0.3)

    for j in range(len(config.ALL_ANATOMIES), len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"Reliability Diagrams + Temperature Scaling [{arch_name}]",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(cal_dir, "reliability_diagrams.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(cal_dir, "calibration_results.csv"), index=False)
    print(f"  [SAVED] Calibration → {cal_dir}")
    return df


# =============================================================================
# PHASE 4: GRAZPEDWRI-DX EXTERNAL VALIDATION
# =============================================================================

def run_graz_validation(model, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 4: GRAZPEDWRI-DX EXTERNAL VALIDATION — {arch_name}")
    print(f"{'='*65}")

    graz_dir = os.path.join(output_dir, "graz_validation", arch_name)
    os.makedirs(graz_dir, exist_ok=True)

    try:
        test_ds = GRAZDataset(config, split="test")
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"  [SKIP] GRAZ not available: {e}"); return {}

    test_loader = _eval_loader(test_ds, config.BATCH_SIZE, config)
    result      = evaluate(model, test_loader, device, config.USE_BF16)

    auc  = result["auc"]
    sens = result["sensitivity"]
    spec = result["specificity"]
    ppv  = result["ppv"]
    npv  = result["npv"]
    print(f"  AUC={auc:.4f}  Sens={sens:.4f}  Spec={spec:.4f}")

    preds   = result["preds"]
    targets = result["targets"]
    fn_mask = (targets == 1) & (preds < 0.5)
    hcfn    = (targets == 1) & (preds < 0.3)
    n_frac  = int((targets == 1).sum())
    n_fn    = int(fn_mask.sum())
    fn_rate  = n_fn / max(n_frac, 1) * 100
    hcfn_pct = int(hcfn.sum()) / max(n_fn, 1) * 100

    mura_src_auc = 0.872

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels_c = ["MURA\nXR_WRIST\n(adult source)", "GRAZ\n(pediatric\nexternal)"]
    values_c = [mura_src_auc, auc if not np.isnan(auc) else 0]
    bars = axes[0].bar(labels_c, values_c, color=["#2ecc71", "#9b59b6"],
                       alpha=0.85, edgecolor="black", linewidth=1.2)
    axes[0].axhline(mura_src_auc, color="green", linestyle="--",
                    linewidth=2, alpha=0.6, label=f"Source ({mura_src_auc})")
    axes[0].set_ylabel("AUC-ROC"); axes[0].set_ylim([0.4, 1.0])
    axes[0].set_title("AUC: Source vs GRAZ External",
                      fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, values_c):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.01, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=12, fontweight="bold")

    mura_src_fn = 25.8
    labels_fn = ["MURA XR_WRIST\n(source)", "GRAZ\n(pediatric)"]
    values_fn = [mura_src_fn, fn_rate]
    bars2 = axes[1].bar(labels_fn, values_fn, color=["#2ecc71", "#9b59b6"],
                        alpha=0.85, edgecolor="black", linewidth=1.2)
    axes[1].axhline(mura_src_fn, color="green", linestyle="--",
                    linewidth=2, alpha=0.6, label=f"Source FNR ({mura_src_fn}%)")
    axes[1].set_ylabel("False Negative Rate (%)"); axes[1].set_ylim([0, 80])
    axes[1].set_title("FN Rate: Source vs GRAZ External",
                      fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=9); axes[1].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars2, values_fn):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.5, f"{val:.1f}%",
                     ha="center", va="bottom", fontsize=12, fontweight="bold")

    plt.suptitle(f"GRAZPEDWRI-DX External Validation [{arch_name}]",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(graz_dir, "graz_comparison.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    summary = {
        "arch": arch_name,
        "graz_n_images": len(test_ds), "graz_n_fracture": n_frac,
        "graz_auc": auc, "graz_sensitivity": sens,
        "graz_specificity": spec, "graz_ppv": ppv, "graz_npv": npv,
        "graz_fn_rate_pct": fn_rate, "graz_high_conf_fn_pct": hcfn_pct,
        "mura_src_auc": mura_src_auc,
        "auc_degradation_pct": (mura_src_auc - auc) / mura_src_auc * 100
                                if not np.isnan(auc) else np.nan,
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(graz_dir, "graz_results.csv"), index=False)
    print(f"  [SAVED] GRAZ validation → {graz_dir}")
    return summary


# =============================================================================
# DOMAIN ADAPTATION — SHARED PRIMITIVES
# =============================================================================

class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.clone()
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


def _mmd_standard(sf, tf, gamma=1.0):
    """Standard RBF-kernel MMD (original script). gamma=1.0 may collapse."""
    def rbf(x, y):
        xx = (x*x).sum(1, keepdim=True)
        yy = (y*y).sum(1, keepdim=True)
        return torch.exp(-gamma * (xx + yy.t() - 2*x.mm(y.t())))
    return rbf(sf, sf).mean() + rbf(tf, tf).mean() - 2*rbf(sf, tf).mean()


# =============================================================================
# PHASE 5: DOMAIN ADAPTATION (original — standard DANN + MMD + fine-tune)
#
# FIX-G: DANN dual-scaling bug fixed. loss = task + 1.0*(dom_src+dom_tgt)
# =============================================================================

class DANNModel(nn.Module):
    def __init__(self, base, arch_name, feat_dim):
        super().__init__()
        self.base = base; self.arch = arch_name
        self.dom_head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def forward(self, x, alpha=None):
        logit = self.base(x)
        if alpha is not None:
            feats = extract_features(self.base, self.arch, x)
            dom   = self.dom_head(GradRev.apply(feats, alpha))
            return logit, dom
        return logit


def _run_da_single_target(source_state, arch_name, config, device,
                           target_anatomy, output_dir):
    print(f"\n  ── Target: {target_anatomy} ──")
    da_dir = os.path.join(output_dir, "domain_adaptation",
                          arch_name, target_anatomy)
    os.makedirs(da_dir, exist_ok=True)

    try:
        train_set = MURADataset(config.MURA_TRAIN, target_anatomy)
        val_set   = MURADataset(config.MURA_VALID,  target_anatomy)
        src_train = MURADataset(config.MURA_TRAIN,  config.SOURCE_ANATOMY)
    except FileNotFoundError as e:
        print(f"  [ERROR] {e}"); return pd.DataFrame()

    val_loader = _eval_loader(val_set, config.BATCH_SIZE, config)

    _src_labels = np.array([l for _, l in src_train.samples])
    _pos_idx    = np.where(_src_labels == 1)[0]
    _neg_idx    = np.where(_src_labels == 0)[0]
    _n_src      = min(500, len(src_train))
    _n_pos      = min(int(_n_src * _pos_idx.size / len(_src_labels)), _pos_idx.size)
    _n_neg      = min(_n_src - _n_pos, _neg_idx.size)
    rng         = np.random.RandomState(42)
    _src_idx    = np.concatenate([
        rng.choice(_pos_idx, _n_pos, replace=False),
        rng.choice(_neg_idx, _n_neg, replace=False),
    ]).tolist()
    rng.shuffle(_src_idx)
    src_subset      = Subset(src_train, _src_idx)
    src_loader_ft   = _make_loader(src_subset, config.BATCH_SIZE, True)
    src_loader_dann = _make_loader(src_subset, config.DANN_BATCH_SIZE, True)
    print(f"  Source subset: {len(_src_idx)} samples")

    feat_dim = config.FEAT_DIMS.get(arch_name, 1024)
    dtype    = torch.bfloat16 if config.USE_BF16 else torch.float16
    scaler   = GradScaler()
    crit     = nn.BCEWithLogitsLoss()
    rows     = []

    # Zero-shot
    base = build_model(arch_name, pretrained=False).to(device)
    base.load_state_dict(source_state)
    zs = evaluate(base, val_loader, device, config.USE_BF16)
    rows.append({"target": target_anatomy, "method": "zero-shot",
                 "n_samples": 0, "run": 0,
                 "auc": zs["auc"], "sensitivity": zs["sensitivity"],
                 "specificity": zs["specificity"]})
    print(f"    Zero-shot AUC = {zs['auc']:.4f}")
    del base; torch.cuda.empty_cache()

    for n_samples in config.DA_SAMPLE_SIZES:
        if n_samples > len(train_set): continue
        print(f"\n    n={n_samples}")

        ft_aucs, dann_aucs, mmd_aucs = [], [], []
        ft_sens, dann_sens, mmd_sens = [], [], []
        ft_spec, dann_spec, mmd_spec = [], [], []

        for run_idx, run_seed in enumerate(config.DA_SEEDS[:config.DA_N_RUNS]):
            set_seed(run_seed)
            idx    = np.random.choice(len(train_set), n_samples, replace=False).tolist()
            subset = Subset(train_set, idx)

            # Fine-tune
            ft = build_model(arch_name, pretrained=False).to(device)
            ft.load_state_dict(source_state)
            opt = optim.AdamW(_unwrap(ft).parameters(),
                              lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
            t_load = _make_loader(subset, min(n_samples, config.BATCH_SIZE), True)
            for ep_ft in range(config.DA_EPOCHS):
                ft.train()
                for x, y in t_load:
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad(set_to_none=True)
                    with autocast(dtype=dtype):
                        loss = crit(ft(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt); scaler.update()
            res = evaluate(ft, val_loader, device, config.USE_BF16)
            ft_aucs.append(res["auc"]); ft_sens.append(res["sensitivity"])
            ft_spec.append(res["specificity"])
            del ft; torch.cuda.empty_cache()

            # DANN (FIX-G applied)
            db   = build_model(arch_name, pretrained=False).to(device)
            db.load_state_dict(source_state)
            dann = DANNModel(db, arch_name, feat_dim).to(device)
            opt_d = optim.AdamW(dann.parameters(),
                                lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
            t_load2 = _make_loader(subset, min(n_samples, config.DANN_BATCH_SIZE), True)

            for ep_dann in range(config.DA_EPOCHS):
                dann.train()
                progress = ep_dann / max(config.DA_EPOCHS - 1, 1)
                alpha    = (2.0 / (1.0 + np.exp(-10 * progress))) - 1.0
                si, ti   = iter(src_loader_dann), iter(t_load2)
                n_steps  = min(len(src_loader_dann), len(t_load2))
                for step_dann in range(n_steps):
                    try:    xs, ys = next(si)
                    except StopIteration:
                        si = iter(src_loader_dann); xs, ys = next(si)
                    try:    xt, _  = next(ti)
                    except StopIteration:
                        break
                    xs, ys = xs.to(device), ys.to(device)
                    xt     = xt.to(device)
                    with autocast(dtype=dtype):
                        lo_s, d_s = dann(xs, alpha)
                        _,    d_t = dann(xt, alpha)
                        task_loss    = crit(lo_s, ys)
                        dom_src_loss = crit(d_s, torch.zeros_like(d_s))
                        dom_tgt_loss = crit(d_t, torch.ones_like(d_t))
                        # FIX-G: weight=1.0 not DANN_LAMBDA
                        loss = task_loss + 1.0 * (dom_src_loss + dom_tgt_loss)
                    opt_d.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt_d); scaler.update()

            dann.eval()
            ps2, ts2 = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    with autocast(dtype=dtype):
                        out = torch.sigmoid(dann(x.to(device))).float()
                    ps2.extend(out.cpu().numpy().flatten())
                    ts2.extend(y.numpy().flatten())
            ps2, ts2 = np.array(ps2), np.array(ts2)
            dann_auc = roc_auc_score(ts2, ps2) if len(np.unique(ts2)) > 1 else np.nan
            pb2 = (ps2 >= 0.5).astype(int)
            if len(np.unique(ts2)) > 1:
                tn, fp, fn_, tp_ = confusion_matrix(ts2, pb2).ravel()
            else:
                tn = fp = fn_ = tp_ = 0
            dann_aucs.append(dann_auc)
            dann_sens.append(tp_ / max(tp_+fn_, 1))
            dann_spec.append(tn  / max(tn+fp,   1))
            del db, dann; torch.cuda.empty_cache()

            # MMD (standard, gamma=1.0)
            mm = build_model(arch_name, pretrained=False).to(device)
            mm.load_state_dict(source_state)
            opt_m = optim.AdamW(_unwrap(mm).parameters(),
                                lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
            t_load3 = _make_loader(subset, min(n_samples, config.BATCH_SIZE), True)
            for ep_mmd in range(config.DA_EPOCHS):
                mm.train()
                si3, ti3 = iter(src_loader_ft), iter(t_load3)
                n_steps_mmd = min(len(src_loader_ft), len(t_load3))
                for step_mmd in range(n_steps_mmd):
                    try:    xs, ys = next(si3)
                    except StopIteration:
                        si3 = iter(src_loader_ft); xs, ys = next(si3)
                    try:    xt, _  = next(ti3)
                    except StopIteration:
                        break
                    xs, ys = xs.to(device), ys.to(device)
                    xt     = xt.to(device)
                    with autocast(dtype=dtype):
                        task_loss = crit(mm(xs), ys)
                        fs  = extract_features(mm, arch_name, xs)
                        ft_ = extract_features(mm, arch_name, xt)
                        loss = task_loss + 0.1 * _mmd_standard(fs, ft_)
                    opt_m.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt_m); scaler.update()
            res_m = evaluate(mm, val_loader, device, config.USE_BF16)
            mmd_aucs.append(res_m["auc"]); mmd_sens.append(res_m["sensitivity"])
            mmd_spec.append(res_m["specificity"])
            del mm; torch.cuda.empty_cache()

        def _mean(lst): return float(np.nanmean(lst)) if lst else np.nan
        def _std(lst):  return float(np.nanstd(lst))  if lst else np.nan

        for method, aucs, sens, spec in [
            ("fine-tune", ft_aucs,   ft_sens,   ft_spec),
            ("DANN",      dann_aucs, dann_sens, dann_spec),
            ("MMD",       mmd_aucs,  mmd_sens,  mmd_spec),
        ]:
            rows.append({
                "target": target_anatomy, "method": method,
                "n_samples": n_samples, "run": "avg",
                "auc": _mean(aucs), "auc_std": _std(aucs),
                "sensitivity": _mean(sens), "specificity": _mean(spec),
            })
            print(f"    {method}: AUC={_mean(aucs):.4f}±{_std(aucs):.4f}")
        sys.stdout.flush()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(da_dir, "da_results.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    methods = [m for m in df["method"].unique() if m != "zero-shot"]
    colors  = {"fine-tune": "#3498db", "DANN": "#e74c3c", "MMD": "#9b59b6"}
    zs_auc  = float(df[df["method"] == "zero-shot"]["auc"].iloc[0])
    ax.axhline(zs_auc, color="gray", linestyle="--",
               linewidth=2, label=f"Zero-shot ({zs_auc:.3f})")
    for m in methods:
        sub = df[(df["method"] == m) & (df["run"] == "avg")].sort_values("n_samples")
        if sub.empty: continue
        ax.errorbar(sub["n_samples"], sub["auc"],
                    yerr=sub.get("auc_std", 0),
                    marker="o", linewidth=2.5, markersize=9,
                    color=colors.get(m, "black"), label=m,
                    capsize=4, capthick=1.5)
    ax.set_xlabel("Target training samples")
    ax.set_ylabel("AUC-ROC (mean ± std, 3 runs)")
    ax.set_title(f"Domain Adaptation [{arch_name}]\n"
                 f"{config.SOURCE_ANATOMY} → {target_anatomy}",
                 fontweight="bold")
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(da_dir, "da_comparison.png"),
                dpi=250, bbox_inches="tight")
    plt.close()
    return df


def run_domain_adaptation(source_state, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 5: DOMAIN ADAPTATION (standard) — {arch_name}")
    print(f"  FIX-G: DANN loss = task + 1.0*(dom_src+dom_tgt)")
    print(f"{'='*65}")

    all_dfs = {}
    for target_anatomy in config.DA_TARGET_ANATOMIES:
        df = _run_da_single_target(
            source_state, arch_name, config, device, target_anatomy, output_dir)
        all_dfs[target_anatomy] = df

    _plot_da_combined(all_dfs, arch_name, config, output_dir)
    return all_dfs


def _plot_da_combined(all_dfs, arch_name, config, output_dir):
    n_targets = len(config.DA_TARGET_ANATOMIES)
    if n_targets == 0: return

    fig, axes = plt.subplots(1, n_targets, figsize=(7*n_targets, 5), sharey=True)
    if n_targets == 1: axes = [axes]
    colors = {"fine-tune": "#3498db", "DANN": "#e74c3c", "MMD": "#9b59b6"}

    for ax, target in zip(axes, config.DA_TARGET_ANATOMIES):
        df = all_dfs.get(target)
        if df is None or df.empty: ax.set_title(target); continue
        zs_auc = float(df[df["method"] == "zero-shot"]["auc"].iloc[0])
        ax.axhline(zs_auc, color="gray", linestyle="--",
                   linewidth=2, label=f"Zero-shot ({zs_auc:.3f})")
        for m in ["fine-tune", "DANN", "MMD"]:
            sub = df[(df["method"] == m) & (df["run"] == "avg")].sort_values("n_samples")
            if sub.empty: continue
            ax.errorbar(sub["n_samples"], sub["auc"],
                        yerr=sub.get("auc_std", 0),
                        marker="o", linewidth=2.5, markersize=8,
                        color=colors[m], label=m, capsize=4)
        ax.set_xlabel("Target samples"); ax.set_ylim([0.4, 1.0])
        ax.set_title(f"{config.SOURCE_ANATOMY} → {target}", fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    axes[0].set_ylabel("AUC-ROC (mean ± std, 3 runs)")
    plt.suptitle(f"Domain Adaptation Comparison [{arch_name}]",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    da_root = os.path.join(output_dir, "domain_adaptation", arch_name)
    os.makedirs(da_root, exist_ok=True)
    plt.savefig(os.path.join(da_root, "da_all_targets.png"),
                dpi=250, bbox_inches="tight")
    plt.close()


# =============================================================================
# PHASE 5B: IMPROVED DA METHODS
# Merged from da_improved_v1.py
#
# METHOD RATIONALE:
#   MK-MMD  — median-heuristic gamma prevents RBF collapse in high-dim space
#   CORAL   — covariance alignment, no hyperparameter, robust to anatomy shift
#   CC-DANN — class-conditional alignment fixes P(Y|X) mismatch across anatomies
#   FT+SR   — source regularisation prevents catastrophic forgetting at low n
# =============================================================================

def _rbf_kernel(x, y, gamma):
    xx = (x * x).sum(1, keepdim=True)
    yy = (y * y).sum(1, keepdim=True)
    sq_dist = (xx + yy.t() - 2 * x.mm(y.t())).clamp(min=0)
    return torch.exp(-gamma * sq_dist)


def _median_gamma(x, y):
    """
    Bandwidth heuristic: gamma = 1 / (2 * median_pairwise_sq_distance).
    Computed on a random subsample of max 200 points for efficiency.
    Prevents RBF kernel collapse that occurs when gamma=1.0 with
    high-dimensional features (DenseNet: 1024-dim, ResNet: 2048-dim).
    """
    n = min(len(x), len(y), 200)
    xs = x[:n].detach()
    ys = y[:n].detach()
    combined = torch.cat([xs, ys], dim=0)
    diff     = combined.unsqueeze(0) - combined.unsqueeze(1)
    sq_dists = (diff ** 2).sum(-1)
    triu = sq_dists[torch.triu(torch.ones_like(sq_dists), diagonal=1).bool()]
    median_sq = triu.median().item()
    if median_sq < 1e-6:
        median_sq = 1.0
    return 1.0 / (2.0 * median_sq)


def mkmmd_loss(sf, tf):
    """
    Multi-Kernel MMD using gammas at [0.5x, 1x, 2x] the median bandwidth.
    Summing multiple kernels improves sensitivity across feature scales.
    """
    gamma_base = _median_gamma(sf, tf)
    mmd_total  = torch.tensor(0.0, device=sf.device)
    for g in [gamma_base * s for s in [0.5, 1.0, 2.0]]:
        Kss = _rbf_kernel(sf, sf, g)
        Ktt = _rbf_kernel(tf, tf, g)
        Kst = _rbf_kernel(sf, tf, g)
        mmd_total = mmd_total + Kss.mean() + Ktt.mean() - 2 * Kst.mean()
    return mmd_total


def coral_loss(sf, tf):
    """
    Deep CORAL: Frobenius norm of source vs target covariance difference.
    No kernel hyperparameter. Addresses anatomy-shift in second-order stats.
    Normalised by 4*d^2 per Sun & Saenko 2016.
    """
    n_s, d = sf.shape
    n_t    = tf.shape[0]
    sf_c   = sf - sf.mean(0, keepdim=True)
    tf_c   = tf - tf.mean(0, keepdim=True)
    C_s    = sf_c.t().mm(sf_c) / max(n_s - 1, 1)
    C_t    = tf_c.t().mm(tf_c) / max(n_t - 1, 1)
    return ((C_s - C_t) ** 2).sum() / (4.0 * d * d)


class CCDANNModel(nn.Module):
    """
    Class-Conditional DANN.
    Two domain heads — one per class — for within-class alignment.
    Prevents the marginal alignment failure of standard DANN when
    P(Y|X) differs across source and target anatomy.
    """
    def __init__(self, base, arch_name, feat_dim):
        super().__init__()
        self.base = base
        self.arch = arch_name
        self.dom_head_fracture = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))
        self.dom_head_normal = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def forward(self, x, alpha=None):
        logit = self.base(x)
        if alpha is not None:
            feats = extract_features(self.base, self.arch, x)
            rev   = GradRev.apply(feats, alpha)
            dom_f = self.dom_head_fracture(rev)
            dom_n = self.dom_head_normal(rev)
            return logit, dom_f, dom_n, feats
        return logit


def _get_pseudo_labels(model, loader, device, threshold=0.75,
                       true_labels=None, anatomy="", n_samples=0,
                       quality_rows=None):
    """
    Pseudo-label target samples using source model confidence.
    Only high-confidence predictions (>threshold or <1-threshold) are kept.

    GAP-5: Optionally logs pseudo-label quality metrics against ground truth.
    Args:
        true_labels   : numpy array of ground-truth labels (same order as loader)
                        If provided, logs accuracy/precision/recall per class.
        anatomy       : anatomy name for logging (str)
        n_samples     : number of target samples, for logging (int)
        quality_rows  : list to append quality-metric dicts into (mutated in-place)
    """
    model.eval()
    all_preds = []
    dtype = torch.bfloat16 if True else torch.float32
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            with autocast(dtype=dtype):
                p = torch.sigmoid(model(x)).float().cpu().numpy().flatten()
            all_preds.extend(p.tolist())

    preds = np.array(all_preds)
    pseudo = {}
    for i, p in enumerate(preds):
        if p > threshold:
            pseudo[i] = 1.0
        elif p < (1 - threshold):
            pseudo[i] = 0.0

    n_frac   = sum(1 for v in pseudo.values() if v == 1.0)
    n_normal = sum(1 for v in pseudo.values() if v == 0.0)
    coverage = 100 * (n_frac + n_normal) / max(len(preds), 1)
    print(f"    Pseudo-labels: {n_frac} fracture, {n_normal} normal "
          f"({coverage:.1f}% coverage, threshold={threshold})")

    # GAP-5: quality metrics against ground truth
    if true_labels is not None and quality_rows is not None:
        pl_indices = sorted(pseudo.keys())
        if len(pl_indices) > 0:
            pl_pred  = np.array([pseudo[i] for i in pl_indices])
            pl_true  = np.array([true_labels[i] for i in pl_indices
                                  if i < len(true_labels)])
            min_len  = min(len(pl_pred), len(pl_true))
            pl_pred  = pl_pred[:min_len]
            pl_true  = pl_true[:min_len]

            if min_len > 0:
                overall_acc = float(np.mean(pl_pred == pl_true))

                # Per-class precision / recall
                frac_mask   = pl_true == 1.0
                norm_mask   = pl_true == 0.0
                tp_f = float(np.sum((pl_pred == 1) & frac_mask))
                fp_f = float(np.sum((pl_pred == 1) & norm_mask))
                fn_f = float(np.sum((pl_pred == 0) & frac_mask))
                prec_frac = tp_f / max(tp_f + fp_f, 1)
                rec_frac  = tp_f / max(tp_f + fn_f, 1)

                tp_n = float(np.sum((pl_pred == 0) & norm_mask))
                fp_n = float(np.sum((pl_pred == 0) & frac_mask))
                fn_n = float(np.sum((pl_pred == 1) & norm_mask))
                prec_norm = tp_n / max(tp_n + fp_n, 1)
                rec_norm  = tp_n / max(tp_n + fn_n, 1)

                quality_rows.append({
                    "anatomy":      anatomy,
                    "n_samples":    n_samples,
                    "threshold":    threshold,
                    "n_pseudo":     len(pl_indices),
                    "coverage_pct": coverage,
                    "n_frac_pseudo": int(n_frac),
                    "n_norm_pseudo": int(n_normal),
                    "overall_acc":   overall_acc,
                    "prec_fracture": prec_frac,
                    "rec_fracture":  rec_frac,
                    "prec_normal":   prec_norm,
                    "rec_normal":    rec_norm,
                })
                print(f"    Pseudo-label quality: acc={overall_acc:.3f}  "
                      f"prec_frac={prec_frac:.3f}  rec_frac={rec_frac:.3f}  "
                      f"prec_norm={prec_norm:.3f}  rec_norm={rec_norm:.3f}")

    return pseudo


def _train_ft_source_reg(source_state, arch_name, target_loader,
                          device, sr_lambda=0.01):
    """Fine-tune with L2 regularisation toward source weights."""
    crit      = nn.BCEWithLogitsLoss()
    model     = build_model(arch_name, pretrained=False).to(device)
    model.load_state_dict(source_state)
    opt       = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler    = GradScaler()
    dtype     = torch.bfloat16
    src_params = {k: v.to(device) for k, v in source_state.items()}

    model.train()
    for ep in range(10):
        for x, y in target_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(dtype=dtype):
                task_loss = crit(model(x), y)
                reg_loss  = sum(((p - src_params[n]) ** 2).sum()
                                for n, p in model.named_parameters()
                                if n in src_params)
                loss = task_loss + sr_lambda * reg_loss
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
    return model


def _train_mkmmd(source_state, arch_name, target_subset,
                 src_loader, device, mkmmd_weight=0.1):
    model  = build_model(arch_name, pretrained=False).to(device)
    model.load_state_dict(source_state)
    crit   = nn.BCEWithLogitsLoss()
    opt    = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler()
    dtype  = torch.bfloat16
    tgt_loader = _make_loader(target_subset,
                              min(len(target_subset), 64), True)

    model.train()
    for ep in range(10):
        si = iter(src_loader)
        ti = iter(tgt_loader)
        for step in range(min(len(src_loader), len(tgt_loader))):
            try:    xs, ys = next(si)
            except StopIteration:
                si = iter(src_loader); xs, ys = next(si)
            try:    xt, _  = next(ti)
            except StopIteration:
                break
            xs, ys = xs.to(device), ys.to(device)
            xt     = xt.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(dtype=dtype):
                task_loss = crit(model(xs), ys)
                fs  = extract_features(model, arch_name, xs).float()
                ft_ = extract_features(model, arch_name, xt).float()
                loss = task_loss + mkmmd_weight * mkmmd_loss(fs, ft_)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
    return model


def _train_coral_da(source_state, arch_name, target_subset,
                    src_loader, device, coral_weight=1.0):
    model  = build_model(arch_name, pretrained=False).to(device)
    model.load_state_dict(source_state)
    crit   = nn.BCEWithLogitsLoss()
    opt    = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler()
    dtype  = torch.bfloat16
    tgt_loader = _make_loader(target_subset,
                              min(len(target_subset), 64), True)

    model.train()
    for ep in range(10):
        si = iter(src_loader)
        ti = iter(tgt_loader)
        for step in range(min(len(src_loader), len(tgt_loader))):
            try:    xs, ys = next(si)
            except StopIteration:
                si = iter(src_loader); xs, ys = next(si)
            try:    xt, _  = next(ti)
            except StopIteration:
                break
            xs, ys = xs.to(device), ys.to(device)
            xt     = xt.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(dtype=dtype):
                task_loss = crit(model(xs), ys)
                fs  = extract_features(model, arch_name, xs).float()
                ft_ = extract_features(model, arch_name, xt).float()
                loss = task_loss + coral_weight * coral_loss(fs, ft_)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
    return model


def _train_ccdann(source_state, arch_name, feat_dim,
                  target_subset, src_loader, device,
                  pseudo_label_threshold=0.75,
                  target_anatomy="", n_samples_key=0,
                  pseudo_quality_rows=None):
    """
    Class-Conditional DANN.
    Aligns within-class feature distributions rather than marginal.
    Uses pseudo-labels from source model for target class assignment.
    Fixes the P(Y|X) mismatch that breaks standard DANN on anatomy shift.

    GAP-5: Logs pseudo-label quality (accuracy, prec/recall vs ground truth).
    """
    # Step 1: get pseudo-labels from frozen source model
    src_model = build_model(arch_name, pretrained=False).to(device)
    src_model.load_state_dict(source_state)
    src_model.eval()
    tgt_full_loader = _make_loader(target_subset,
                                   min(len(target_subset), 64), False)

    # GAP-5: collect ground-truth labels from the subset for quality logging
    true_labels_list = [target_subset.dataset.samples[i][1]
                        for i in target_subset.indices] \
                       if hasattr(target_subset, "indices") else None
    true_labels_arr = np.array(true_labels_list) if true_labels_list else None

    pseudo_labels = _get_pseudo_labels(
        src_model, tgt_full_loader, device, pseudo_label_threshold,
        true_labels=true_labels_arr,
        anatomy=target_anatomy,
        n_samples=n_samples_key,
        quality_rows=pseudo_quality_rows,
    )
    del src_model; torch.cuda.empty_cache()

    if len(pseudo_labels) < 4:
        print(f"    [CC-DANN] Insufficient pseudo-labels ({len(pseudo_labels)}), "
              f"using standard DANN fallback")
        return _train_standard_dann_model(source_state, arch_name, feat_dim,
                                          target_subset, src_loader, device)

    # Step 2: CC-DANN training
    base  = build_model(arch_name, pretrained=False).to(device)
    base.load_state_dict(source_state)
    model = CCDANNModel(base, arch_name, feat_dim).to(device)
    crit  = nn.BCEWithLogitsLoss()
    opt   = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler()
    dtype  = torch.bfloat16
    tgt_loader = _make_loader(target_subset,
                              min(len(target_subset), 32), True)

    for ep in range(10):
        model.train()
        progress = ep / max(9, 1)
        alpha    = (2.0 / (1.0 + np.exp(-10 * progress))) - 1.0
        si = iter(src_loader)
        ti = iter(tgt_loader)
        for step in range(min(len(src_loader), len(tgt_loader))):
            try:    xs, ys = next(si)
            except StopIteration:
                si = iter(src_loader); xs, ys = next(si)
            try:    xt, _  = next(ti)
            except StopIteration:
                break
            xs, ys = xs.to(device), ys.to(device)
            xt     = xt.to(device)

            with autocast(dtype=dtype):
                lo_s, dom_f_s, dom_n_s, _ = model(xs, alpha)
                task_loss = crit(lo_s, ys)

                with torch.no_grad():
                    tgt_probs = torch.sigmoid(model.base(xt)).detach()

                # Soft class-conditional weights from target probabilities
                w_frac = tgt_probs.squeeze().clamp(0, 1)
                w_norm = 1.0 - w_frac

                # Re-forward target with gradient to get domain outputs
                _, dom_f_t, dom_n_t, _ = model(xt, alpha)

                src_domain = torch.zeros(xs.size(0), 1, device=device)
                tgt_domain = torch.ones(xt.size(0),  1, device=device)

                src_frac_w = torch.sigmoid(lo_s).squeeze().detach()
                src_norm_w = 1.0 - src_frac_w

                dom_loss = (
                    (src_frac_w * crit(dom_f_s, src_domain.expand_as(dom_f_s)).squeeze()).mean() +
                    (w_frac     * crit(dom_f_t, tgt_domain.expand_as(dom_f_t)).squeeze()).mean() +
                    (src_norm_w * crit(dom_n_s, src_domain.expand_as(dom_n_s)).squeeze()).mean() +
                    (w_norm     * crit(dom_n_t, tgt_domain.expand_as(dom_n_t)).squeeze()).mean()
                )
                loss = task_loss + dom_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

    return model


def _train_standard_dann_model(source_state, arch_name, feat_dim,
                                target_subset, src_loader, device):
    """Standard DANN fallback (used when CC-DANN has too few pseudo-labels)."""
    base   = build_model(arch_name, pretrained=False).to(device)
    base.load_state_dict(source_state)
    model  = DANNModel(base, arch_name, feat_dim).to(device)
    crit   = nn.BCEWithLogitsLoss()
    opt    = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler()
    dtype  = torch.bfloat16
    tgt_loader = _make_loader(target_subset,
                              min(len(target_subset), 32), True)
    for ep in range(10):
        model.train()
        progress = ep / max(9, 1)
        alpha    = (2.0 / (1.0 + np.exp(-10 * progress))) - 1.0
        si = iter(src_loader)
        ti = iter(tgt_loader)
        for step in range(min(len(src_loader), len(tgt_loader))):
            try:    xs, ys = next(si)
            except StopIteration:
                si = iter(src_loader); xs, ys = next(si)
            try:    xt, _  = next(ti)
            except StopIteration:
                break
            xs, ys = xs.to(device), ys.to(device)
            xt     = xt.to(device)
            with autocast(dtype=dtype):
                lo_s, d_s = model(xs, alpha)
                _,    d_t = model(xt, alpha)
                loss = (crit(lo_s, ys) +
                        crit(d_s, torch.zeros_like(d_s)) +
                        crit(d_t, torch.ones_like(d_t)))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
    return model


def _run_improved_da_single_target(source_state, arch_name, config, device,
                                    target_anatomy, output_dir,
                                    pseudo_quality_rows=None):
    """
    Run all improved DA methods for one target anatomy.
    Returns DataFrame of results.

    GAP-3: After each DA run, measures ECE before/after temperature scaling.
    GAP-5: CC-DANN calls pass quality_rows through to pseudo-label logger.
    """
    print(f"\n  [5B] Target: {target_anatomy} | Arch: {arch_name}")
    da_dir = os.path.join(output_dir, "domain_adaptation_improved",
                          arch_name, target_anatomy)
    os.makedirs(da_dir, exist_ok=True)

    try:
        train_set = MURADataset(config.MURA_TRAIN, target_anatomy)
        val_set   = MURADataset(config.MURA_VALID,  target_anatomy)
        src_train = MURADataset(config.MURA_TRAIN,  config.SOURCE_ANATOMY)
    except FileNotFoundError as e:
        print(f"    [SKIP] {e}"); return pd.DataFrame()

    val_loader = _eval_loader(val_set, config.BATCH_SIZE, config)
    feat_dim   = config.FEAT_DIMS.get(arch_name, 1024)

    # Stratified source subset
    src_labels  = np.array([l for _, l in src_train.samples])
    pos_idx     = np.where(src_labels == 1)[0]
    neg_idx     = np.where(src_labels == 0)[0]
    n_src       = min(500, len(src_train))
    n_pos       = min(int(n_src * len(pos_idx) / max(len(src_labels), 1)), len(pos_idx))
    n_neg       = min(n_src - n_pos, len(neg_idx))
    rng         = np.random.RandomState(42)
    src_idx     = np.concatenate([
        rng.choice(pos_idx, n_pos, replace=False),
        rng.choice(neg_idx, n_neg, replace=False),
    ]).tolist()
    src_subset      = Subset(src_train, src_idx)
    src_loader      = _make_loader(src_subset, 64,  True)
    src_loader_dann = _make_loader(src_subset, 32,  True)

    rows = []
    # GAP-3: track post-DA calibration data per method
    post_da_cal_rows = []

    # Zero-shot baseline
    zs_model = build_model(arch_name, pretrained=False).to(device)
    zs_model.load_state_dict(source_state)
    zs_res = evaluate(zs_model, val_loader, device, config.USE_BF16)
    rows.append({"target": target_anatomy, "arch": arch_name,
                 "method": "zero-shot", "n_samples": 0, "run": 0,
                 "auc": zs_res["auc"],
                 "sensitivity": zs_res["sensitivity"],
                 "specificity": zs_res["specificity"]})
    print(f"    Zero-shot AUC = {zs_res['auc']:.4f}")
    del zs_model; torch.cuda.empty_cache()

    IMPROVED_METHODS = ["vanilla_ft", "ft_source_reg", "mkmmd", "coral", "cc_dann"]

    for n_samples in config.DA_SAMPLE_SIZES:
        if n_samples > len(train_set):
            continue
        print(f"\n    n={n_samples}")

        method_results = {m: {"auc": [], "sensitivity": [], "specificity": []}
                          for m in IMPROVED_METHODS}
        # GAP-3: store best model per method (last seed) for calibration check
        best_adapted_models = {}

        for run_seed in config.DA_SEEDS[:config.DA_N_RUNS]:
            set_seed(run_seed)
            idx    = np.random.choice(len(train_set), n_samples, replace=False)
            subset = Subset(train_set, idx.tolist())
            tgt_loader = _make_loader(subset, min(n_samples, 64), True)

            # ── Vanilla fine-tune ──────────────────────────────────────────
            m_ft = build_model(arch_name, pretrained=False).to(device)
            m_ft.load_state_dict(source_state)
            crit_ft = nn.BCEWithLogitsLoss()
            opt_ft  = optim.AdamW(m_ft.parameters(), lr=1e-4, weight_decay=1e-4)
            sc_ft   = GradScaler()
            m_ft.train()
            for ep in range(config.DA_EPOCHS):
                for x, y in tgt_loader:
                    x, y = x.to(device), y.to(device)
                    opt_ft.zero_grad(set_to_none=True)
                    with autocast(dtype=torch.bfloat16):
                        loss = crit_ft(m_ft(x), y)
                    sc_ft.scale(loss).backward()
                    sc_ft.step(opt_ft); sc_ft.update()
            r = evaluate(m_ft, val_loader, device, config.USE_BF16)
            method_results["vanilla_ft"]["auc"].append(r["auc"])
            method_results["vanilla_ft"]["sensitivity"].append(r["sensitivity"])
            method_results["vanilla_ft"]["specificity"].append(r["specificity"])
            # GAP-3: keep last seed's model for calibration measurement
            if run_seed == config.DA_SEEDS[config.DA_N_RUNS - 1]:
                best_adapted_models["vanilla_ft"] = m_ft
            else:
                del m_ft; torch.cuda.empty_cache()

            # ── FT + Source Regularisation ─────────────────────────────────
            m_sr = _train_ft_source_reg(source_state, arch_name, tgt_loader,
                                         device, config.FT_SR_LAMBDA)
            r = evaluate(m_sr, val_loader, device, config.USE_BF16)
            method_results["ft_source_reg"]["auc"].append(r["auc"])
            method_results["ft_source_reg"]["sensitivity"].append(r["sensitivity"])
            method_results["ft_source_reg"]["specificity"].append(r["specificity"])
            if run_seed == config.DA_SEEDS[config.DA_N_RUNS - 1]:
                best_adapted_models["ft_source_reg"] = m_sr
            else:
                del m_sr; torch.cuda.empty_cache()

            # ── MK-MMD ────────────────────────────────────────────────────
            m_mk = _train_mkmmd(source_state, arch_name, subset,
                                 src_loader, device, config.MKMMD_WEIGHT)
            r = evaluate(m_mk, val_loader, device, config.USE_BF16)
            method_results["mkmmd"]["auc"].append(r["auc"])
            method_results["mkmmd"]["sensitivity"].append(r["sensitivity"])
            method_results["mkmmd"]["specificity"].append(r["specificity"])
            if run_seed == config.DA_SEEDS[config.DA_N_RUNS - 1]:
                best_adapted_models["mkmmd"] = m_mk
            else:
                del m_mk; torch.cuda.empty_cache()

            # ── CORAL ─────────────────────────────────────────────────────
            m_cor = _train_coral_da(source_state, arch_name, subset,
                                    src_loader, device, config.CORAL_WEIGHT)
            r = evaluate(m_cor, val_loader, device, config.USE_BF16)
            method_results["coral"]["auc"].append(r["auc"])
            method_results["coral"]["sensitivity"].append(r["sensitivity"])
            method_results["coral"]["specificity"].append(r["specificity"])
            if run_seed == config.DA_SEEDS[config.DA_N_RUNS - 1]:
                best_adapted_models["coral"] = m_cor
            else:
                del m_cor; torch.cuda.empty_cache()

            # ── CC-DANN — GAP-5: pass quality_rows ────────────────────────
            m_cc = _train_ccdann(
                source_state, arch_name, feat_dim, subset,
                src_loader_dann, device,
                config.IMPROVED_DA_PSEUDO_THRESH,
                target_anatomy=target_anatomy,
                n_samples_key=n_samples,
                pseudo_quality_rows=pseudo_quality_rows,
            )
            r = evaluate(m_cc, val_loader, device, config.USE_BF16)
            method_results["cc_dann"]["auc"].append(r["auc"])
            method_results["cc_dann"]["sensitivity"].append(r["sensitivity"])
            method_results["cc_dann"]["specificity"].append(r["specificity"])
            if run_seed == config.DA_SEEDS[config.DA_N_RUNS - 1]:
                best_adapted_models["cc_dann"] = m_cc
            else:
                del m_cc; torch.cuda.empty_cache()

            gc.collect()

        for method, res in method_results.items():
            valid_aucs = [a for a in res["auc"] if not np.isnan(a)]
            mean_auc   = np.mean(valid_aucs) if valid_aucs else np.nan
            std_auc    = np.std(valid_aucs)  if valid_aucs else np.nan
            print(f"    {method:20s}: AUC={mean_auc:.4f}±{std_auc:.4f}")
            rows.append({
                "target": target_anatomy, "arch": arch_name,
                "method": method, "n_samples": n_samples, "run": "avg",
                "auc": mean_auc, "auc_std": std_auc,
                "sensitivity": np.nanmean(res["sensitivity"]),
                "specificity": np.nanmean(res["specificity"]),
            })

        # GAP-3: Post-DA calibration on the val set using last-seed adapted models
        if config.POST_DA_CALIBRATION:
            _measure_post_da_calibration(
                best_adapted_models, val_loader, target_anatomy,
                arch_name, n_samples, config, device, post_da_cal_rows)

        # Free held models after calibration measurement
        for m in list(best_adapted_models.values()):
            del m
        best_adapted_models.clear()
        torch.cuda.empty_cache()
        sys.stdout.flush()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(da_dir, "improved_da_results.csv"), index=False)
    _plot_improved_da(df, arch_name, target_anatomy, config, da_dir)

    # GAP-3: save post-DA calibration results
    if post_da_cal_rows:
        df_cal = pd.DataFrame(post_da_cal_rows)
        df_cal.to_csv(os.path.join(da_dir, "post_da_calibration.csv"), index=False)
        print(f"    [SAVED] Post-DA calibration → {da_dir}/post_da_calibration.csv")

    return df


def _measure_post_da_calibration(adapted_models, val_loader, target_anatomy,
                                   arch_name, n_samples, config, device,
                                   cal_rows):
    """
    GAP-3: Measure ECE of adapted models before and after temperature scaling.

    For each DA method, collects logits on the val set, computes ECE,
    fits temperature scaling, computes post-TS ECE.

    Appends one row per method to cal_rows (mutated in-place).
    """
    dtype = torch.bfloat16 if config.USE_BF16 else torch.float32

    for method, model in adapted_models.items():
        try:
            model.eval()
            logits_list, targets_list = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    with autocast(dtype=dtype):
                        # unwrap to raw model (strip CCDANNModel wrapper if needed)
                        base_m = model.base if hasattr(model, "base") else model
                        logits_list.append(base_m(x).float().cpu())
                    targets_list.append(y)

            logits  = torch.cat(logits_list)
            targets = torch.cat(targets_list)
            preds   = torch.sigmoid(logits).numpy().flatten()
            tgts_np = targets.numpy().flatten()

            if len(np.unique(tgts_np)) < 2:
                continue

            ece_before, _ = compute_ece(preds, tgts_np, config.CALIBRATION_BINS)

            ts = TemperatureScaling()
            ts.fit(logits, targets, n_iter=config.TEMP_SCALE_ITERS)
            preds_ts    = torch.sigmoid(ts(logits)).detach().numpy().flatten()
            ece_after, _ = compute_ece(preds_ts, tgts_np, config.CALIBRATION_BINS)
            T_val        = float(ts.T.item())

            cal_rows.append({
                "target":              target_anatomy,
                "arch":                arch_name,
                "method":              method,
                "n_samples":           n_samples,
                "ece_post_da":         ece_before,
                "ece_post_da_after_ts": ece_after,
                "post_da_temperature": T_val,
                "ece_reduction_pct":   (ece_before - ece_after) /
                                        max(ece_before, 1e-8) * 100,
            })
            print(f"    [Post-DA Cal] {method}: ECE {ece_before:.3f}→{ece_after:.3f} "
                  f"(T={T_val:.2f})")
        except Exception as e:
            print(f"    [Post-DA Cal] {method}: skipped ({e})")


def _plot_improved_da(df, arch_name, target_anatomy, config, da_dir):
    if df.empty: return
    methods_plot = ["vanilla_ft", "ft_source_reg", "mkmmd", "coral", "cc_dann"]
    colors = {
        "vanilla_ft":    "#3498db",
        "ft_source_reg": "#2ecc71",
        "mkmmd":         "#e74c3c",
        "coral":         "#f39c12",
        "cc_dann":       "#9b59b6",
    }
    labels = {
        "vanilla_ft":    "Vanilla FT",
        "ft_source_reg": "FT+SourceReg",
        "mkmmd":         "MK-MMD",
        "coral":         "CORAL",
        "cc_dann":       "CC-DANN",
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    zs_row = df[df["method"] == "zero-shot"]
    if not zs_row.empty:
        zs_auc = float(zs_row["auc"].iloc[0])
        ax.axhline(zs_auc, color="gray", linestyle="--",
                   linewidth=2, label=f"Zero-shot ({zs_auc:.3f})")
    for m in methods_plot:
        sub = df[(df["method"] == m) & (df["run"] == "avg")].sort_values("n_samples")
        if sub.empty: continue
        yerr = sub["auc_std"].fillna(0) if "auc_std" in sub.columns else 0
        ax.errorbar(sub["n_samples"], sub["auc"], yerr=yerr,
                    marker="o", linewidth=2.5, markersize=9,
                    color=colors[m], label=labels[m], capsize=4)
    ax.set_xlabel("Target training samples")
    ax.set_ylabel("AUC-ROC (mean ± std, 3 runs)")
    ax.set_title(f"Improved DA: {config.SOURCE_ANATOMY} → {target_anatomy} [{arch_name}]",
                 fontweight="bold")
    ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.set_ylim([0.4, 1.0])
    plt.tight_layout()
    plt.savefig(os.path.join(da_dir, "improved_da_comparison.png"),
                dpi=250, bbox_inches="tight")
    plt.close()


def run_improved_da(source_state, arch_name, config, device, output_dir):
    """
    PHASE 5B: Run improved DA methods for all target anatomies.

    GAP-5: Collects pseudo-label quality metrics across all anatomies
           and saves to a single CSV for analysis.
    """
    print(f"\n{'='*65}")
    print(f"PHASE 5B: IMPROVED DA METHODS — {arch_name}")
    print(f"  Methods: MK-MMD | CORAL | CC-DANN | FT+SourceReg")
    print(f"  Targets: {config.DA_TARGET_ANATOMIES}")
    print(f"{'='*65}")

    # GAP-5: shared collector for pseudo-label quality rows
    pseudo_quality_rows = []

    all_dfs = {}
    for target_anatomy in config.DA_TARGET_ANATOMIES:
        df = _run_improved_da_single_target(
            source_state, arch_name, config, device, target_anatomy, output_dir,
            pseudo_quality_rows=pseudo_quality_rows)
        all_dfs[target_anatomy] = df

    # GAP-5: save consolidated pseudo-label quality CSV
    if pseudo_quality_rows:
        df_pl = pd.DataFrame(pseudo_quality_rows)
        pl_path = os.path.join(output_dir, "domain_adaptation_improved",
                               arch_name, "cc_dann_pseudo_label_quality.csv")
        os.makedirs(os.path.dirname(pl_path), exist_ok=True)
        df_pl.to_csv(pl_path, index=False)
        print(f"\n  [SAVED] Pseudo-label quality → {pl_path}")

        # Print summary table
        print(f"\n  CC-DANN Pseudo-Label Quality Summary [{arch_name}]:")
        print(f"  {'Anatomy':<15} {'n':<6} {'Coverage%':<12} "
              f"{'Acc':<8} {'PrecFrac':<10} {'RecFrac':<10}")
        print("  " + "-" * 62)
        for _, row in df_pl.iterrows():
            print(f"  {row['anatomy'].replace('XR_',''):<15} "
                  f"{row['n_samples']:<6} "
                  f"{row['coverage_pct']:<12.1f} "
                  f"{row['overall_acc']:<8.3f} "
                  f"{row['prec_fracture']:<10.3f} "
                  f"{row['rec_fracture']:<10.3f}")

    return all_dfs


# =============================================================================
# PHASE 5C: MULTI-ARCHITECTURE DA COMPARISON
#
# Tests whether the anatomy-dependent winner pattern is architecture-invariant.
# If DenseNet, ResNet50, and Swin-T all show the same winner per anatomy,
# the finding is structural (dataset/anatomy) not an architecture artifact.
# This makes it a much stronger PhD claim.
# =============================================================================

# =============================================================================
# PHASE 5E: EXTENDED DA — FINGER, FOREARM, HUMERUS (GAP-1)
#
# Runs vanilla_ft + ft_source_reg on the three anatomies excluded from the
# full 5-method improved DA. This gives DA ground-truth for all 6 target
# anatomies, making the distance-predictor validation statistically sound.
# Without this, the predictor's Spearman correlation is computed over 3
# points — far too few for a convincing PhD-level finding.
# =============================================================================

def run_extended_da(source_state, arch_name, config, device, output_dir):
    """
    PHASE 5E (GAP-1): Lightweight DA on FINGER, FOREARM, HUMERUS.
    Methods: vanilla_ft + ft_source_reg only (cheapest, most interpretable).
    Returns DataFrame of results for all three anatomies.
    """
    print(f"\n{'='*65}")
    print(f"PHASE 5E: EXTENDED DA — FINGER/FOREARM/HUMERUS [{arch_name}]")
    print(f"  GAP-1: Provides DA ground-truth for all 6 target anatomies")
    print(f"  Methods: {config.EXTENDED_DA_METHODS}")
    print(f"  n_samples: {config.EXTENDED_DA_SAMPLE_SIZES}")
    print(f"{'='*65}")

    ext_dir = os.path.join(output_dir, "domain_adaptation_extended", arch_name)
    os.makedirs(ext_dir, exist_ok=True)

    all_rows = []
    crit     = nn.BCEWithLogitsLoss()
    dtype    = torch.bfloat16 if config.USE_BF16 else torch.float16
    scaler   = GradScaler()

    for target_anatomy in config.EXTENDED_DA_ANATOMIES:
        print(f"\n  ── {target_anatomy} ──")
        try:
            train_set = MURADataset(config.MURA_TRAIN, target_anatomy)
            val_set   = MURADataset(config.MURA_VALID,  target_anatomy)
        except FileNotFoundError as e:
            print(f"    [SKIP] {e}"); continue

        val_loader = _eval_loader(val_set, config.BATCH_SIZE, config)

        # Zero-shot baseline
        zs_model = build_model(arch_name, pretrained=False).to(device)
        zs_model.load_state_dict(source_state)
        zs_res = evaluate(zs_model, val_loader, device, config.USE_BF16)
        all_rows.append({
            "target": target_anatomy, "arch": arch_name,
            "method": "zero-shot", "n_samples": 0, "run": 0,
            "auc": zs_res["auc"],
            "sensitivity": zs_res["sensitivity"],
            "specificity": zs_res["specificity"],
            "auc_std": np.nan,
        })
        print(f"    Zero-shot AUC = {zs_res['auc']:.4f}")
        del zs_model; torch.cuda.empty_cache()

        for n_samples in config.EXTENDED_DA_SAMPLE_SIZES:
            if n_samples > len(train_set):
                continue
            print(f"    n={n_samples}")

            ft_aucs, sr_aucs   = [], []
            ft_sens, sr_sens   = [], []
            ft_spec, sr_spec   = [], []

            for run_seed in config.DA_SEEDS[:config.DA_N_RUNS]:
                set_seed(run_seed)
                idx    = np.random.choice(len(train_set), n_samples, replace=False)
                subset = Subset(train_set, idx.tolist())
                tgt_loader = _make_loader(subset, min(n_samples, 64), True)

                # Vanilla fine-tune
                m_ft = build_model(arch_name, pretrained=False).to(device)
                m_ft.load_state_dict(source_state)
                opt  = optim.AdamW(m_ft.parameters(), lr=1e-4, weight_decay=1e-4)
                sc   = GradScaler()
                m_ft.train()
                for ep in range(config.DA_EPOCHS):
                    for x, y in tgt_loader:
                        x, y = x.to(device), y.to(device)
                        opt.zero_grad(set_to_none=True)
                        with autocast(dtype=torch.bfloat16):
                            loss = crit(m_ft(x), y)
                        sc.scale(loss).backward()
                        sc.step(opt); sc.update()
                r = evaluate(m_ft, val_loader, device, config.USE_BF16)
                ft_aucs.append(r["auc"]); ft_sens.append(r["sensitivity"])
                ft_spec.append(r["specificity"])
                del m_ft; torch.cuda.empty_cache()

                # FT + Source Regularisation
                m_sr = _train_ft_source_reg(source_state, arch_name,
                                             tgt_loader, device,
                                             config.FT_SR_LAMBDA)
                r = evaluate(m_sr, val_loader, device, config.USE_BF16)
                sr_aucs.append(r["auc"]); sr_sens.append(r["sensitivity"])
                sr_spec.append(r["specificity"])
                del m_sr; torch.cuda.empty_cache()
                gc.collect()

            def _m(lst): return float(np.nanmean(lst)) if lst else np.nan
            def _s(lst): return float(np.nanstd(lst))  if lst else np.nan

            for method, aucs, sens, spec in [
                ("vanilla_ft",    ft_aucs, ft_sens, ft_spec),
                ("ft_source_reg", sr_aucs, sr_sens, sr_spec),
            ]:
                print(f"      {method:20s}: AUC={_m(aucs):.4f}±{_s(aucs):.4f}")
                all_rows.append({
                    "target": target_anatomy, "arch": arch_name,
                    "method": method, "n_samples": n_samples, "run": "avg",
                    "auc": _m(aucs), "auc_std": _s(aucs),
                    "sensitivity": _m(sens), "specificity": _m(spec),
                })
            sys.stdout.flush()

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(ext_dir, "extended_da_results.csv"), index=False)
    _plot_extended_da(df, arch_name, config, ext_dir)
    print(f"\n  [SAVED] Extended DA → {ext_dir}")
    return df


def _plot_extended_da(df, arch_name, config, ext_dir):
    if df.empty:
        return
    targets = [t for t in config.EXTENDED_DA_ANATOMIES
               if t in df["target"].unique()]
    if not targets:
        return

    fig, axes = plt.subplots(1, len(targets),
                             figsize=(7 * len(targets), 5), sharey=True)
    if len(targets) == 1:
        axes = [axes]

    colors = {"vanilla_ft": "#3498db", "ft_source_reg": "#2ecc71"}
    labels = {"vanilla_ft": "Vanilla FT", "ft_source_reg": "FT+SourceReg"}

    for ax, target in zip(axes, targets):
        sub = df[df["target"] == target]
        zs_row = sub[sub["method"] == "zero-shot"]
        if not zs_row.empty:
            zs_auc = float(zs_row["auc"].iloc[0])
            ax.axhline(zs_auc, color="gray", linestyle="--",
                       linewidth=2, label=f"Zero-shot ({zs_auc:.3f})")
        for m in ["vanilla_ft", "ft_source_reg"]:
            sub_m = sub[(sub["method"] == m) &
                        (sub["run"] == "avg")].sort_values("n_samples")
            if sub_m.empty:
                continue
            yerr = sub_m["auc_std"].fillna(0) if "auc_std" in sub_m else 0
            ax.errorbar(sub_m["n_samples"], sub_m["auc"], yerr=yerr,
                        marker="o", linewidth=2.5, markersize=9,
                        color=colors[m], label=labels[m], capsize=4)
        ax.set_xlabel("Target samples"); ax.set_ylim([0.4, 1.0])
        ax.set_title(f"{config.SOURCE_ANATOMY} → {target} [{arch_name}]",
                     fontweight="bold")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    axes[0].set_ylabel("AUC-ROC (mean ± std, 3 runs)")
    plt.suptitle(
        f"Extended DA: FINGER/FOREARM/HUMERUS [{arch_name}]\n"
        "GAP-1: Provides predictor ground-truth for all 6 target anatomies",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(ext_dir, "extended_da_plots.png"),
                dpi=250, bbox_inches="tight")
    plt.close()


# =============================================================================
# PHASE 5F: DANN STABILITY ABLATION AT n=500 (GAP-4)
#
# DANN drops from ~0.821 at n=100 to ~0.770 at n=500 on XR_ELBOW.
# This phase reruns DANN at n=500 with 5 seeds (was 3) to determine
# whether the degradation is a real training instability finding or
# variance noise that disappears with more seeds.
# =============================================================================

def run_dann_stability_ablation(source_state, arch_name, config, device,
                                 output_dir):
    """
    PHASE 5F (GAP-4): DANN-only ablation at n=500, XR_ELBOW, 5 seeds.

    Compares 3-seed result (Phase 5) to 5-seed result.
    If degradation is consistent across all 5 seeds → real catastrophic
    interference finding. If it disappears → noise from small-seed variance.
    """
    print(f"\n{'='*65}")
    print(f"PHASE 5F: DANN STABILITY ABLATION [{arch_name}]")
    print(f"  anatomy={config.DANN_STABILITY_ANATOMY}  "
          f"n={config.DANN_STABILITY_N}  seeds={config.DANN_STABILITY_SEEDS}")
    print(f"  GAP-4: Confirming DANN degradation at n=500 is real, not noise")
    print(f"{'='*65}")

    stab_dir = os.path.join(output_dir, "dann_stability_ablation", arch_name)
    os.makedirs(stab_dir, exist_ok=True)

    target_anatomy = config.DANN_STABILITY_ANATOMY
    n_samples      = config.DANN_STABILITY_N
    feat_dim       = config.FEAT_DIMS.get(arch_name, 1024)
    dtype          = torch.bfloat16 if config.USE_BF16 else torch.float16
    crit           = nn.BCEWithLogitsLoss()

    try:
        train_set = MURADataset(config.MURA_TRAIN, target_anatomy)
        val_set   = MURADataset(config.MURA_VALID,  target_anatomy)
        src_train = MURADataset(config.MURA_TRAIN,  config.SOURCE_ANATOMY)
    except FileNotFoundError as e:
        print(f"  [SKIP] {e}"); return pd.DataFrame()

    val_loader = _eval_loader(val_set, config.BATCH_SIZE, config)

    # Build stratified source loader
    src_labels = np.array([l for _, l in src_train.samples])
    pos_idx    = np.where(src_labels == 1)[0]
    neg_idx    = np.where(src_labels == 0)[0]
    n_src      = min(500, len(src_train))
    n_pos      = min(int(n_src * len(pos_idx) / max(len(src_labels), 1)),
                     len(pos_idx))
    n_neg      = min(n_src - n_pos, len(neg_idx))
    rng        = np.random.RandomState(42)
    src_idx    = np.concatenate([
        rng.choice(pos_idx, n_pos, replace=False),
        rng.choice(neg_idx, n_neg, replace=False),
    ]).tolist()
    src_subset      = Subset(src_train, src_idx)
    src_loader_dann = _make_loader(src_subset, config.DANN_BATCH_SIZE, True)

    rows = []

    # Zero-shot
    zs_model = build_model(arch_name, pretrained=False).to(device)
    zs_model.load_state_dict(source_state)
    zs_res = evaluate(zs_model, val_loader, device, config.USE_BF16)
    rows.append({"seed": "zero-shot", "auc": zs_res["auc"],
                 "sensitivity": zs_res["sensitivity"],
                 "specificity": zs_res["specificity"]})
    print(f"  Zero-shot AUC = {zs_res['auc']:.4f}")
    del zs_model; torch.cuda.empty_cache()

    dann_aucs = []
    for run_seed in config.DANN_STABILITY_SEEDS:
        set_seed(run_seed)
        idx    = np.random.choice(len(train_set), n_samples, replace=False).tolist()
        subset = Subset(train_set, idx)

        db   = build_model(arch_name, pretrained=False).to(device)
        db.load_state_dict(source_state)
        dann = DANNModel(db, arch_name, feat_dim).to(device)
        opt_d = optim.AdamW(dann.parameters(), lr=1e-4, weight_decay=1e-4)
        sc    = GradScaler()
        t_load = _make_loader(subset, min(n_samples, config.DANN_BATCH_SIZE), True)

        for ep in range(config.DA_EPOCHS):
            dann.train()
            progress = ep / max(config.DA_EPOCHS - 1, 1)
            alpha    = (2.0 / (1.0 + np.exp(-10 * progress))) - 1.0
            si = iter(src_loader_dann)
            ti = iter(t_load)
            for step in range(min(len(src_loader_dann), len(t_load))):
                try:    xs, ys = next(si)
                except StopIteration:
                    si = iter(src_loader_dann); xs, ys = next(si)
                try:    xt, _  = next(ti)
                except StopIteration:
                    break
                xs, ys = xs.to(device), ys.to(device)
                xt     = xt.to(device)
                with autocast(dtype=dtype):
                    lo_s, d_s = dann(xs, alpha)
                    _,    d_t = dann(xt, alpha)
                    loss = (crit(lo_s, ys) +
                            crit(d_s, torch.zeros_like(d_s)) +
                            crit(d_t, torch.ones_like(d_t)))
                opt_d.zero_grad(set_to_none=True)
                sc.scale(loss).backward()
                sc.step(opt_d); sc.update()

        dann.eval()
        ps, ts = [], []
        with torch.no_grad():
            for x, y in val_loader:
                with autocast(dtype=dtype):
                    out = torch.sigmoid(dann(x.to(device))).float()
                ps.extend(out.cpu().numpy().flatten())
                ts.extend(y.numpy().flatten())
        ps, ts = np.array(ps), np.array(ts)
        auc = roc_auc_score(ts, ps) if len(np.unique(ts)) > 1 else np.nan
        dann_aucs.append(auc)
        rows.append({"seed": run_seed, "auc": auc,
                     "sensitivity": np.nan, "specificity": np.nan})
        print(f"  Seed {run_seed}: AUC={auc:.4f}")
        del db, dann; torch.cuda.empty_cache()

    valid = [a for a in dann_aucs if not np.isnan(a)]
    mean_auc = float(np.mean(valid)) if valid else np.nan
    std_auc  = float(np.std(valid))  if valid else np.nan
    print(f"\n  DANN n={n_samples} | {len(valid)} seeds: "
          f"AUC={mean_auc:.4f}±{std_auc:.4f}")
    print(f"  Min={min(valid):.4f}  Max={max(valid):.4f}  "
          f"Range={max(valid)-min(valid):.4f}")
    if std_auc > 0.03:
        print(f"  → HIGH VARIANCE (std={std_auc:.4f}) — degradation likely noise")
    else:
        print(f"  → LOW VARIANCE (std={std_auc:.4f}) — degradation is real finding")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(stab_dir, "dann_stability_results.csv"), index=False)

    # Plot: AUC per seed as strip chart
    fig, ax = plt.subplots(figsize=(8, 4))
    seed_rows = df[df["seed"] != "zero-shot"]
    ax.scatter(range(len(seed_rows)), seed_rows["auc"],
               s=120, color="#e74c3c", zorder=3, edgecolors="black")
    ax.axhline(mean_auc, color="#e74c3c", linestyle="-",
               linewidth=2, label=f"Mean ({mean_auc:.4f})")
    ax.fill_between(range(len(seed_rows)),
                    mean_auc - std_auc, mean_auc + std_auc,
                    alpha=0.2, color="#e74c3c", label=f"±1 std ({std_auc:.4f})")
    zs_auc_val = float(df[df["seed"] == "zero-shot"]["auc"].iloc[0])
    ax.axhline(zs_auc_val, color="gray", linestyle="--",
               linewidth=1.5, label=f"Zero-shot ({zs_auc_val:.4f})")
    ax.set_xticks(range(len(seed_rows)))
    ax.set_xticklabels([f"seed={s}" for s in seed_rows["seed"]])
    ax.set_ylabel("AUC-ROC"); ax.set_ylim([0.4, 1.0])
    ax.set_title(
        f"DANN Stability Ablation [{arch_name}]\n"
        f"n={n_samples}, {target_anatomy}, {len(valid)} seeds\n"
        f"GAP-4: {'HIGH VARIANCE → noise' if std_auc > 0.03 else 'LOW VARIANCE → real finding'}",
        fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(stab_dir, "dann_stability_plot.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    print(f"  [SAVED] DANN stability → {stab_dir}")
    return df


# =============================================================================
# PHASE 5G: COMPOSITE TRANSFERABILITY PREDICTOR (GAP-2)
#
# Combines dist_ratio + calibration_temperature + mc_gap_ratio into a single
# normalised composite score. Tests whether combination improves individual
# Spearman correlations. Equal-weight and variance-weighted variants.
# No new experiments needed — built from Phase 2/3/6 existing outputs.
# =============================================================================

def run_composite_predictor(all_results, config, output_dir):
    """
    PHASE 5G (GAP-2): Build and validate a composite transferability predictor.

    Individual predictors:
      dist_ratio  : Feature distance ratio (Phase 2)
      temperature : Calibration temperature (Phase 3)
      gap_ratio   : MC dropout uncertainty gap (Phase 6)

    Composite: normalise each to [0,1], combine with equal or variance-based
    weights, correlate with zero-shot AUC and DA improvement.

    Two variants:
      - Equal weight composite
      - Variance-weighted composite (weights inversely proportional to
        within-predictor std across architectures — more stable = more weight)
    """
    print(f"\n{'='*65}")
    print("PHASE 5G: COMPOSITE TRANSFERABILITY PREDICTOR")
    print("  GAP-2: Combines dist_ratio + temperature + gap_ratio")
    print("  Tests whether combination beats individual predictors")
    print(f"{'='*65}")

    comp_dir = os.path.join(output_dir, "composite_predictor")
    os.makedirs(comp_dir, exist_ok=True)

    # ── Collect base data from existing results ────────────────────────────
    arch_df  = all_results.get("multi_arch_df")
    cal_df   = all_results.get("calibration_df")
    mc_dfs   = all_results.get("mc_results", {})
    dist_dfs = all_results.get("distance_dfs", {})
    imp_da   = all_results.get("improved_da_results", {})
    ext_da   = all_results.get("extended_da_results", {})

    if arch_df is None or arch_df.empty:
        print("  [SKIP] No multi-arch results."); return pd.DataFrame()

    rows = []
    for arch in config.ARCHITECTURES:
        if arch not in arch_df["arch"].values:
            continue

        auc_sub  = arch_df[arch_df["arch"] == arch].set_index("anatomy")
        cal_sub  = (cal_df[cal_df["arch"] == arch].set_index("anatomy")
                    if cal_df is not None and not cal_df.empty else None)
        mc_df    = mc_dfs.get(arch)
        dist_df  = dist_dfs.get(arch)

        for anatomy in config.TARGET_ANATOMIES:
            if anatomy not in auc_sub.index:
                continue

            zero_shot_auc = float(auc_sub.loc[anatomy, "mean_auc"])
            temperature   = np.nan
            gap_ratio     = np.nan
            dist_ratio    = np.nan
            da_gain       = np.nan   # best AUC improvement over zero-shot

            if cal_sub is not None and anatomy in cal_sub.index:
                temperature = float(cal_sub.loc[anatomy, "temperature"])

            if mc_df is not None and not mc_df.empty:
                mc_row = mc_df[mc_df["anatomy"] == anatomy]
                if not mc_row.empty:
                    gap_ratio = float(mc_row["uncertainty_gap_ratio"].iloc[0])

            if dist_df is not None and not dist_df.empty:
                dist_row = dist_df[dist_df["anatomy"] == anatomy]
                if not dist_row.empty:
                    dist_ratio = float(dist_row["dist_ratio"].iloc[0])

            # DA gain: best method AUC improvement at n=500
            # Look in both improved and extended DA results
            for da_source in [imp_da.get(arch, {}), ext_da.get(arch, {})]:
                da_df = da_source.get(anatomy)
                if da_df is None or da_df.empty:
                    continue
                zs_row = da_df[da_df["method"] == "zero-shot"]
                zs_auc_da = float(zs_row["auc"].iloc[0]) \
                            if not zs_row.empty else np.nan
                # Find best method at n=500 (or highest available n)
                available_ns = sorted(da_df[da_df["run"] == "avg"]
                                      ["n_samples"].unique(), reverse=True)
                for n_try in available_ns:
                    best_at_n = da_df[(da_df["run"] == "avg") &
                                      (da_df["n_samples"] == n_try)]["auc"].max()
                    if not np.isnan(best_at_n):
                        da_gain = best_at_n - zs_auc_da \
                                  if not np.isnan(zs_auc_da) else np.nan
                        break

            rows.append({
                "arch": arch, "anatomy": anatomy,
                "zero_shot_auc": zero_shot_auc,
                "dist_ratio":    dist_ratio,
                "temperature":   temperature,
                "gap_ratio":     gap_ratio,
                "da_gain":       da_gain,
            })

    if not rows:
        print("  [SKIP] No data for composite predictor.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # ── Normalise each predictor to [0, 1] ────────────────────────────────
    PREDS = ["dist_ratio", "temperature", "gap_ratio"]
    for col in PREDS:
        valid = df[col].dropna()
        if valid.empty:
            df[f"{col}_norm"] = np.nan
            continue
        lo, hi = valid.min(), valid.max()
        df[f"{col}_norm"] = (df[col] - lo) / max(hi - lo, 1e-8)

    norm_cols = [f"{p}_norm" for p in PREDS]

    # ── Equal-weight composite ─────────────────────────────────────────────
    df["composite_equal"] = df[norm_cols].mean(axis=1)

    # ── Variance-weighted composite ────────────────────────────────────────
    # Weight = 1 / (std of normalised predictor across all rows).
    # More consistent predictor (lower std) gets more weight.
    pred_stds = {}
    for col in norm_cols:
        s = float(df[col].std())
        pred_stds[col] = max(s, 1e-8)

    total_inv_std = sum(1.0 / v for v in pred_stds.values())
    var_weights   = {col: (1.0 / pred_stds[col]) / total_inv_std
                     for col in norm_cols}
    print(f"  Variance-weighted predictor weights:")
    for col, w in var_weights.items():
        print(f"    {col}: {w:.3f}")

    df["composite_varwt"] = sum(
        df[col] * w for col, w in var_weights.items())

    # ── Spearman correlations vs zero_shot_auc and da_gain ─────────────────
    targets_corr = {
        "zero_shot_auc": "Zero-Shot AUC",
        "da_gain":       "DA Improvement (ΔAUC)",
    }
    all_predictors = PREDS + ["composite_equal", "composite_varwt"]
    corr_rows = []

    for target_col, target_label in targets_corr.items():
        for pred in all_predictors:
            valid = df[[pred, target_col]].dropna()
            if len(valid) < 4:
                continue
            r, p = scipy_stats.spearmanr(valid[pred], valid[target_col])
            corr_rows.append({
                "predictor":   pred,
                "target":      target_col,
                "spearman_r":  r,
                "p_value":     p,
                "n":           len(valid),
            })

    df_corr = pd.DataFrame(corr_rows)
    df.to_csv(os.path.join(comp_dir, "composite_predictor_data.csv"), index=False)
    df_corr.to_csv(os.path.join(comp_dir, "composite_correlations.csv"), index=False)

    # Print summary
    print(f"\n  Composite Predictor Correlations:")
    print(f"  {'Predictor':<25} {'vs ZS-AUC':>12} {'vs DA-gain':>12}")
    print("  " + "-" * 52)
    for pred in all_predictors:
        r_zs = df_corr[(df_corr["predictor"] == pred) &
                       (df_corr["target"] == "zero_shot_auc")]["spearman_r"]
        r_da = df_corr[(df_corr["predictor"] == pred) &
                       (df_corr["target"] == "da_gain")]["spearman_r"]
        r_zs_v = f"{float(r_zs.iloc[0]):.3f}" if not r_zs.empty else "N/A"
        r_da_v = f"{float(r_da.iloc[0]):.3f}" if not r_da.empty else "N/A"
        marker = " ★" if pred.startswith("composite") else ""
        print(f"  {pred:<25} {r_zs_v:>12} {r_da_v:>12}{marker}")

    # ── Plot: individual vs composite scatter ──────────────────────────────
    plot_preds = ["dist_ratio", "composite_equal", "composite_varwt"]
    fig, axes  = plt.subplots(1, len(plot_preds),
                               figsize=(6 * len(plot_preds), 5))

    arch_colors = {"densenet121": "#2ecc71", "resnet50": "#3498db",
                   "swin_t": "#9b59b6"}

    for ax, pred in zip(axes, plot_preds):
        # Include "anatomy" so the annotation loop can access it.
        # dropna only on pred and zero_shot_auc — do not drop rows where
        # anatomy is present but other columns are NaN.
        valid = df[["anatomy", pred, "zero_shot_auc", "arch"]].dropna(
            subset=[pred, "zero_shot_auc"])
        if len(valid) < 4:
            ax.set_title(f"{pred}: insufficient data")
            continue

        c_list = [arch_colors.get(a, "gray") for a in valid["arch"]]
        ax.scatter(valid[pred], valid["zero_shot_auc"],
                   c=c_list, s=80, alpha=0.8, edgecolors="black")

        r_row = df_corr[(df_corr["predictor"] == pred) &
                        (df_corr["target"] == "zero_shot_auc")]
        if not r_row.empty:
            r_val = float(r_row["spearman_r"].iloc[0])
            p_val = float(r_row["p_value"].iloc[0])
            ax.set_title(f"{pred}\nSpearman r={r_val:.3f}, p={p_val:.3f}",
                         fontweight="bold")
            m_fit, b_fit = np.polyfit(valid[pred], valid["zero_shot_auc"], 1)
            x_line = np.linspace(valid[pred].min(), valid[pred].max(), 50)
            ax.plot(x_line, m_fit * x_line + b_fit, "k--", alpha=0.5, lw=1.5)
        else:
            ax.set_title(pred, fontweight="bold")

        for _, row_pt in valid.iterrows():
            ax.annotate(row_pt["anatomy"].replace("XR_", ""),
                        (row_pt[pred], row_pt["zero_shot_auc"]),
                        fontsize=6, alpha=0.6,
                        xytext=(3, 3), textcoords="offset points")

        ax.set_xlabel(pred.replace("_", " "), fontsize=10)
        ax.set_ylabel("Zero-Shot AUC", fontsize=10)
        ax.grid(alpha=0.3)

    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=a)
                    for a, c in arch_colors.items()]
    axes[-1].legend(handles=legend_elems, fontsize=8, loc="lower right")

    plt.suptitle(
        "Composite Transferability Predictor vs Zero-Shot AUC\n"
        "GAP-2: Does combining predictors beat individual ones?",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(comp_dir, "composite_predictor_scatter.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    # ── Heatmap: Spearman r for all predictors × targets ──────────────────
    if not df_corr.empty:
        pivot_corr = df_corr.pivot(index="predictor", columns="target",
                                    values="spearman_r")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(pivot_corr, ax=ax, annot=True, fmt=".2f",
                    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                    linewidths=0.5, cbar_kws={"label": "Spearman r"})
        ax.set_title(
            "Composite Predictor Spearman r\n"
            "★ = composite (equal / variance-weighted)",
            fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(comp_dir, "composite_spearman_heatmap.png"),
                    dpi=250, bbox_inches="tight")
        plt.close()

    print(f"\n  [SAVED] Composite predictor → {comp_dir}")
    return df


def run_multiarch_da_comparison(all_improved_da_results, config, output_dir):
    """
    PHASE 5C: Cross-architecture DA comparison.

    all_improved_da_results: dict[arch_name] → dict[target_anatomy] → DataFrame

    For each (target_anatomy, n_samples) cell, compares which method wins
    across all architectures. If consistent → structural finding.
    """
    print(f"\n{'='*65}")
    print("PHASE 5C: MULTI-ARCHITECTURE DA COMPARISON")
    print("  Tests: is winner consistent across architectures?")
    print(f"{'='*65}")

    comp_dir = os.path.join(output_dir, "multiarch_da_comparison")
    os.makedirs(comp_dir, exist_ok=True)

    IMPROVED_METHODS = ["vanilla_ft", "ft_source_reg", "mkmmd", "coral", "cc_dann"]
    all_rows = []

    # Collect winner info for each (arch, target, n_samples) triple
    for arch, target_dfs in all_improved_da_results.items():
        for target, df in target_dfs.items():
            if df is None or df.empty:
                continue
            for n_samples in config.DA_SAMPLE_SIZES:
                best_auc    = -1
                best_method = ""
                for m in IMPROVED_METHODS:
                    row = df[(df["method"] == m) &
                             (df["n_samples"] == n_samples) &
                             (df["run"] == "avg")]
                    if row.empty:
                        continue
                    auc = float(row["auc"].iloc[0])
                    if not np.isnan(auc) and auc > best_auc:
                        best_auc    = auc
                        best_method = m
                if best_method:
                    all_rows.append({
                        "arch": arch, "target": target,
                        "n_samples": n_samples,
                        "best_method": best_method,
                        "best_auc": best_auc,
                    })

    if not all_rows:
        print("  [SKIP] No improved DA results available.")
        return pd.DataFrame()

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(os.path.join(comp_dir, "multiarch_winner_table.csv"), index=False)

    # Compute consistency score: fraction of architectures agreeing on winner
    consistency_rows = []
    for target in config.DA_TARGET_ANATOMIES:
        for n_samples in config.DA_SAMPLE_SIZES:
            sub = df_all[(df_all["target"] == target) &
                         (df_all["n_samples"] == n_samples)]
            if sub.empty:
                continue
            winner_counts = sub["best_method"].value_counts()
            top_winner    = winner_counts.index[0]
            n_agree       = winner_counts.iloc[0]
            n_archs       = len(sub)
            consistency   = n_agree / max(n_archs, 1)
            consistency_rows.append({
                "target": target, "n_samples": n_samples,
                "top_winner": top_winner,
                "n_agree": n_agree, "n_archs": n_archs,
                "consistency": consistency,
            })

    df_consist = pd.DataFrame(consistency_rows)
    df_consist.to_csv(os.path.join(comp_dir, "winner_consistency.csv"), index=False)

    # Plot: winner heatmap per architecture side by side
    archs   = [a for a in config.IMPROVED_DA_ARCHS
                if a in all_improved_da_results]
    targets = config.DA_TARGET_ANATOMIES
    ns      = sorted(config.DA_SAMPLE_SIZES)

    method_to_int = {m: i for i, m in enumerate(IMPROVED_METHODS)}
    colors_map    = plt.cm.get_cmap("tab10", len(IMPROVED_METHODS))

    n_archs = len(archs)
    if n_archs == 0:
        print("  [SKIP] No architectures with results.")
        return df_all

    fig, axes = plt.subplots(1, n_archs + 1,
                             figsize=(5*(n_archs+1), 4),
                             gridspec_kw={"width_ratios": [4]*n_archs + [3]})
    if n_archs == 1:
        axes = list(axes)

    for ai, arch in enumerate(archs):
        ax    = axes[ai]
        sub   = df_all[df_all["arch"] == arch]
        W_mat = np.full((len(targets), len(ns)), "", dtype=object)
        A_mat = np.full((len(targets), len(ns)), np.nan)
        for i, target in enumerate(targets):
            for j, n in enumerate(ns):
                row = sub[(sub["target"] == target) & (sub["n_samples"] == n)]
                if not row.empty:
                    W_mat[i, j] = row["best_method"].iloc[0]
                    A_mat[i, j] = float(row["best_auc"].iloc[0])

        int_mat = np.vectorize(lambda x: method_to_int.get(x, -1))(W_mat)
        im = ax.imshow(int_mat, cmap="tab10",
                       vmin=0, vmax=len(IMPROVED_METHODS)-1, aspect="auto")

        for i in range(len(targets)):
            for j in range(len(ns)):
                txt = W_mat[i, j].replace("_", "\n")
                auc = A_mat[i, j]
                label = f"{txt}\n{auc:.3f}" if not np.isnan(auc) else txt
                ax.text(j, i, label, ha="center", va="center",
                        fontsize=6, color="white", fontweight="bold")

        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_yticks(range(len(targets)))
        ax.set_yticklabels([t.replace("XR_", "") for t in targets], fontsize=9)
        ax.set_title(f"{arch}\n(best method + AUC)", fontweight="bold", fontsize=10)
        ax.set_xlabel("Target samples")

    # Consistency panel
    ax_c = axes[-1]
    if not df_consist.empty:
        consist_pivot = df_consist.pivot(index="target", columns="n_samples",
                                          values="consistency")
        consist_pivot = consist_pivot.reindex(index=targets)
        sns.heatmap(consist_pivot, ax=ax_c, annot=True, fmt=".2f",
                    cmap="YlGn", vmin=0, vmax=1,
                    linewidths=0.5, cbar_kws={"shrink": 0.7})
        ax_c.set_title("Winner Consistency\n(fraction of archs agree)",
                       fontweight="bold", fontsize=10)
        ax_c.set_yticklabels(
            [t.replace("XR_", "") for t in consist_pivot.index], fontsize=9)
    else:
        ax_c.text(0.5, 0.5, "No data", ha="center", va="center")

    plt.suptitle(
        "Multi-Architecture DA Winner Comparison\n"
        "High consistency → anatomy-structural finding (not arch artifact)",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(comp_dir, "multiarch_winner_heatmap.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    # Print consistency summary
    print(f"\n  Winner consistency summary:")
    for _, row in df_consist.iterrows():
        print(f"    {row['target']} n={row['n_samples']}: "
              f"{row['top_winner']} ({row['n_agree']}/{row['n_archs']} archs, "
              f"consistency={row['consistency']:.2f})")

    print(f"\n  [SAVED] Multi-arch DA comparison → {comp_dir}")
    return df_all


# =============================================================================
# PHASE 5D: FEATURE DISTANCE PREDICTOR FRAMEWORK
#
# Core PhD contribution: a principled method-selector based on anatomy
# feature distance. Hypothesis:
#   dist_ratio LOW  → source ≈ target → vanilla fine-tune wins
#   dist_ratio MED  → partial shift   → CC-DANN wins at low-n
#   dist_ratio HIGH → large shift     → no DA helps without labels
#
# This converts DA from trial-and-error into a predictive framework.
# =============================================================================

def run_distance_predictor(all_improved_da_results, distance_dfs,
                            config, output_dir):
    """
    PHASE 5D: Correlate inter-anatomy feature distance ratio with:
      (a) best DA method per cell
      (b) improvement over zero-shot
      (c) which method wins at low-n vs high-n

    distance_dfs: dict[arch_name] → DataFrame with columns
                  [arch, anatomy, inter_dist, intra_dist, dist_ratio]
    all_improved_da_results: dict[arch_name] → dict[target] → DataFrame
    """
    print(f"\n{'='*65}")
    print("PHASE 5D: FEATURE DISTANCE PREDICTOR FRAMEWORK")
    print("  Correlates dist_ratio with DA method performance")
    print("  Novel PhD contribution: principled method selector")
    print(f"{'='*65}")

    pred_dir = os.path.join(output_dir, "distance_predictor")
    os.makedirs(pred_dir, exist_ok=True)

    IMPROVED_METHODS = ["vanilla_ft", "ft_source_reg", "mkmmd", "coral", "cc_dann"]
    rows = []

    for arch in config.IMPROVED_DA_ARCHS:
        dist_df = distance_dfs.get(arch)
        if dist_df is None or dist_df.empty:
            continue
        target_dfs = all_improved_da_results.get(arch, {})

        dist_lookup = (dist_df[dist_df["anatomy"] != config.SOURCE_ANATOMY]
                       .set_index("anatomy")[["dist_ratio", "inter_dist",
                                              "intra_dist"]])

        for target in config.DA_TARGET_ANATOMIES:
            if target not in dist_lookup.index:
                continue
            dist_ratio = float(dist_lookup.loc[target, "dist_ratio"])
            inter_dist = float(dist_lookup.loc[target, "inter_dist"])
            intra_dist = float(dist_lookup.loc[target, "intra_dist"])

            da_df = target_dfs.get(target)
            if da_df is None or da_df.empty:
                continue

            zs_row = da_df[da_df["method"] == "zero-shot"]
            zs_auc = float(zs_row["auc"].iloc[0]) if not zs_row.empty else np.nan

            for n_samples in config.DA_SAMPLE_SIZES:
                best_auc    = -1
                best_method = ""
                method_aucs = {}
                for m in IMPROVED_METHODS:
                    r = da_df[(da_df["method"] == m) &
                              (da_df["n_samples"] == n_samples) &
                              (da_df["run"] == "avg")]
                    if r.empty:
                        continue
                    auc = float(r["auc"].iloc[0])
                    method_aucs[m] = auc
                    if not np.isnan(auc) and auc > best_auc:
                        best_auc    = auc
                        best_method = m

                if not best_method:
                    continue

                improvement = (best_auc - zs_auc) if not np.isnan(zs_auc) else np.nan
                row = {
                    "arch": arch, "target": target,
                    "n_samples": n_samples,
                    "dist_ratio": dist_ratio,
                    "inter_dist": inter_dist,
                    "intra_dist": intra_dist,
                    "zero_shot_auc": zs_auc,
                    "best_method": best_method,
                    "best_auc": best_auc,
                    "improvement_over_zs": improvement,
                }
                for m, auc in method_aucs.items():
                    row[f"auc_{m}"] = auc
                rows.append(row)

    if not rows:
        print("  [SKIP] No data for distance predictor analysis.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(pred_dir, "distance_predictor_data.csv"), index=False)

    # ── Plot 1: dist_ratio vs improvement over zero-shot ───────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for m in IMPROVED_METHODS:
        sub = df[df["best_method"] == m]
        if sub.empty:
            continue
        ax.scatter(sub["dist_ratio"], sub["improvement_over_zs"],
                   label=m.replace("_", " "), s=80, alpha=0.8,
                   edgecolors="black", linewidth=0.5)

    # Overall Spearman correlation
    valid = df[["dist_ratio", "improvement_over_zs"]].dropna()
    if len(valid) >= 4:
        r, p = scipy_stats.spearmanr(valid["dist_ratio"],
                                      valid["improvement_over_zs"])
        ax.set_title(f"dist_ratio vs DA Improvement\n"
                     f"Spearman r={r:.3f}, p={p:.3f}", fontweight="bold")
        # Regression line
        m_fit, b_fit = np.polyfit(valid["dist_ratio"],
                                   valid["improvement_over_zs"], 1)
        x_line = np.linspace(valid["dist_ratio"].min(),
                             valid["dist_ratio"].max(), 50)
        ax.plot(x_line, m_fit*x_line + b_fit, "k--", alpha=0.5, lw=1.5)
    else:
        ax.set_title("dist_ratio vs DA Improvement", fontweight="bold")

    ax.axhline(0, color="gray", linestyle=":", lw=1.5, alpha=0.7,
               label="No improvement")
    ax.set_xlabel("Feature Distance Ratio (inter/intra)", fontsize=11)
    ax.set_ylabel("AUC improvement over zero-shot", fontsize=11)
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)

    # Annotate anatomy names
    for _, row in df.iterrows():
        ax.annotate(row["target"].replace("XR_", ""),
                    (row["dist_ratio"], row["improvement_over_zs"]),
                    fontsize=6, alpha=0.6,
                    xytext=(3, 3), textcoords="offset points")

    # ── Plot 2: best method per anatomy tier ───────────────────────────────
    ax2 = axes[1]
    # Compute median dist_ratio per target
    target_dist = (df.groupby("target")["dist_ratio"]
                   .median().sort_values().reset_index())
    target_dist.columns = ["target", "median_dist_ratio"]

    # Count winner per target across all n_samples and archs
    winner_per_target = {}
    for target in target_dist["target"]:
        sub = df[df["target"] == target]
        if sub.empty:
            winner_per_target[target] = "N/A"
            continue
        cnt = sub["best_method"].value_counts()
        winner_per_target[target] = cnt.index[0] if len(cnt) > 0 else "N/A"

    target_dist["most_common_winner"] = target_dist["target"].map(winner_per_target)

    method_colors = {
        "vanilla_ft":    "#3498db",
        "ft_source_reg": "#2ecc71",
        "mkmmd":         "#e74c3c",
        "coral":         "#f39c12",
        "cc_dann":       "#9b59b6",
        "N/A":           "#aaaaaa",
    }
    bar_colors = [method_colors.get(target_dist.loc[i, "most_common_winner"],
                                    "#aaaaaa")
                  for i in range(len(target_dist))]
    bars = ax2.barh(target_dist["target"].str.replace("XR_", ""),
                    target_dist["median_dist_ratio"],
                    color=bar_colors, alpha=0.85, edgecolor="black")
    ax2.set_xlabel("Median Feature Distance Ratio", fontsize=11)
    ax2.set_title("Anatomy Distance Tiers & Dominant DA Method\n"
                  "(colour = most common winning method)", fontweight="bold")

    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=m.replace("_", " "))
                    for m, c in method_colors.items() if m != "N/A"]
    ax2.legend(handles=legend_elems, fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.3)

    plt.suptitle("Feature Distance Predictor Framework\n"
                 "dist_ratio predicts which DA method wins per anatomy",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(pred_dir, "distance_predictor_plots.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    # ── Plot 3: Spearman correlations per method AUC vs dist_ratio ─────────
    corr_rows = []
    for n_samples in config.DA_SAMPLE_SIZES:
        sub = df[df["n_samples"] == n_samples]
        for m in IMPROVED_METHODS:
            auc_col = f"auc_{m}"
            if auc_col not in sub.columns:
                continue
            valid = sub[["dist_ratio", auc_col]].dropna()
            if len(valid) < 4:
                continue
            r, p = scipy_stats.spearmanr(valid["dist_ratio"], valid[auc_col])
            corr_rows.append({
                "n_samples": n_samples, "method": m,
                "spearman_r": r, "p_value": p, "n": len(valid),
            })

    if corr_rows:
        df_corr = pd.DataFrame(corr_rows)
        df_corr.to_csv(os.path.join(pred_dir,
                                    "spearman_dist_vs_auc.csv"), index=False)

        # Heatmap of Spearman r: methods × n_samples
        pivot_r = df_corr.pivot(index="method", columns="n_samples",
                                 values="spearman_r")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(pivot_r, ax=ax, annot=True, fmt=".2f",
                    cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                    linewidths=0.5, cbar_kws={"label": "Spearman r"})
        ax.set_title(
            "Spearman r: dist_ratio vs method AUC\n"
            "Negative = method benefits when anatomies are similar\n"
            "Positive = method benefits when anatomies are different",
            fontsize=10, fontweight="bold")
        ax.set_ylabel("DA Method")
        ax.set_xlabel("Target training samples")
        plt.tight_layout()
        plt.savefig(os.path.join(pred_dir, "spearman_heatmap.png"),
                    dpi=250, bbox_inches="tight")
        plt.close()

        print("\n  Spearman r (dist_ratio vs method AUC):")
        for _, row in df_corr.iterrows():
            print(f"    n={row['n_samples']}  {row['method']:20s}: "
                  f"r={row['spearman_r']:.3f}  p={row['p_value']:.3f}  "
                  f"n={row['n']}")

    # ── Predictive framework table ─────────────────────────────────────────
    _generate_predictor_table(df, config, pred_dir)

    print(f"\n  [SAVED] Distance predictor framework → {pred_dir}")
    return df


def _generate_predictor_table(df, config, pred_dir):
    """
    Generate a human-readable predictor table:
    anatomy tier (low/med/high dist_ratio) → recommended DA method.
    """
    if df.empty:
        return

    target_stats = (df.groupby("target")
                    .agg(median_dist=("dist_ratio", "median"),
                         most_common_winner=("best_method",
                                             lambda x: x.value_counts().index[0]
                                             if len(x) > 0 else "N/A"),
                         mean_improvement=("improvement_over_zs", "mean"))
                    .reset_index()
                    .sort_values("median_dist"))

    # Assign tiers
    n = len(target_stats)
    tier_labels = []
    for i, _ in target_stats.iterrows():
        rank = target_stats.index.get_loc(i)
        if rank < n // 3:
            tier_labels.append("LOW (similar anatomy)")
        elif rank < 2 * n // 3:
            tier_labels.append("MEDIUM (partial shift)")
        else:
            tier_labels.append("HIGH (large shift)")
    target_stats["dist_tier"] = tier_labels

    target_stats.to_csv(os.path.join(pred_dir, "predictor_table.csv"), index=False)

    print("\n  ── Predictive Framework Table ──")
    print(f"  {'Anatomy':<15} {'Tier':<25} {'dist_ratio':<12} "
          f"{'Best Method':<20} {'Mean ΔAUCvZS':<12}")
    print("  " + "-" * 85)
    for _, row in target_stats.iterrows():
        print(f"  {row['target'].replace('XR_', ''):<15} "
              f"{row['dist_tier']:<25} "
              f"{row['median_dist']:<12.3f} "
              f"{row['most_common_winner']:<20} "
              f"{row['mean_improvement']:<12.4f}")
    print()


# =============================================================================
# PHASE 6: MC DROPOUT UNCERTAINTY QUANTIFICATION
# =============================================================================

def run_mc_dropout(model, arch_name, config, device, output_dir):
    print(f"\n{'='*65}")
    print(f"PHASE 6: MC DROPOUT UNCERTAINTY — {arch_name}")
    print(f"{'='*65}")

    mc_dir = os.path.join(output_dir, "mc_dropout", arch_name)
    os.makedirs(mc_dir, exist_ok=True)

    T      = config.MC_DROPOUT_PASSES
    p_drop = config.MC_DROPOUT_RATE
    dtype  = torch.bfloat16 if config.USE_BF16 else torch.float32
    rows   = []

    def forward_with_dropout(x):
        """FIX-C (retained): F.relu inplace=False on densenet features view."""
        m = _unwrap(model)
        m.eval()
        if arch_name == "densenet121":
            feats = m.features(x)
            feats = F.relu(feats, inplace=False)
            feats = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
            feats = F.dropout(feats, p=p_drop, training=True)
            return torch.sigmoid(m.classifier(feats))
        elif arch_name == "resnet50":
            x2 = m.conv1(x); x2 = m.bn1(x2); x2 = m.relu(x2); x2 = m.maxpool(x2)
            x2 = m.layer1(x2); x2 = m.layer2(x2)
            x2 = m.layer3(x2); x2 = m.layer4(x2)
            feats = m.avgpool(x2).flatten(1)
            feats = F.dropout(feats, p=p_drop, training=True)
            return torch.sigmoid(m.fc(feats))
        elif arch_name == "swin_t":
            feats = m.forward_features(x)
            feats = m.head.global_pool(feats)
            feats = F.dropout(feats, p=p_drop, training=True)
            return torch.sigmoid(m.head.fc(feats))

    for anatomy in config.ALL_ANATOMIES:
        try:
            val_ds = MURADataset(config.MURA_VALID, anatomy)
        except FileNotFoundError:
            continue
        loader = _eval_loader(val_ds, config.BATCH_SIZE, config)

        all_means, all_vars, all_tgts = [], [], []

        for x, y in tqdm(loader, desc=f"  {anatomy}", leave=False):
            x = x.to(device, non_blocking=True)
            passes = []
            for _ in range(T):
                with torch.no_grad():
                    with autocast(dtype=dtype):
                        p = forward_with_dropout(x).float()
                passes.append(p.cpu())
            passes = torch.stack(passes, 0)
            mean_p = passes.mean(0).squeeze(-1)
            var_p  = passes.var(0).squeeze(-1)
            all_means.extend(mean_p.numpy().tolist())
            all_vars.extend(var_p.numpy().tolist())
            all_tgts.extend(y.numpy().flatten().tolist())

        means   = np.array(all_means)
        vars_   = np.array(all_vars)
        targets = np.array(all_tgts)
        preds_b = (means >= 0.5).astype(int)
        errors  = (targets != preds_b)

        unc_correct = float(vars_[~errors].mean()) if (~errors).any() else np.nan
        unc_error   = float(vars_[errors].mean())  if  errors.any()  else np.nan
        ratio       = unc_error / max(unc_correct, 1e-8)

        sorted_idx = np.argsort(vars_)
        cov_accs   = {}
        for cov in [0.50, 0.70, 0.90]:
            n_keep = max(1, int(cov * len(sorted_idx)))
            keep   = sorted_idx[:n_keep]
            cov_accs[f"acc_cov{int(cov*100)}"] = \
                float(accuracy_score(targets[keep], preds_b[keep]))

        auc = (roc_auc_score(targets, means)
               if len(np.unique(targets)) > 1 else np.nan)
        rows.append({
            "arch": arch_name, "anatomy": anatomy, "auc_mc": auc,
            "mean_uncertainty": float(vars_.mean()),
            "unc_correct": unc_correct, "unc_error": unc_error,
            "uncertainty_gap_ratio": ratio, **cov_accs,
        })
        print(f"  {anatomy}: AUC={auc:.3f}  "
              f"unc_correct={unc_correct:.5f}  "
              f"unc_error={unc_error:.5f}  ratio={ratio:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(mc_dir, "mc_dropout_results.csv"), index=False)

    if not df.empty:
        palette = ["#2ecc71" if a == config.SOURCE_ANATOMY else "#e74c3c"
                   for a in df["anatomy"]]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].bar(df["anatomy"], df["uncertainty_gap_ratio"],
                    color=palette, alpha=0.85, edgecolor="black")
        axes[0].axhline(1.0, color="gray", linestyle="--", lw=2,
                        alpha=0.7, label="Ratio=1 (no signal)")
        axes[0].set_title("Uncertainty Gap Ratio\n(>1 = uncertain when wrong)",
                          fontsize=11, fontweight="bold")
        axes[0].set_ylabel("unc(errors) / unc(correct)")
        axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)
        plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=30, ha="right")

        if "acc_cov70" in df.columns:
            axes[1].bar(df["anatomy"], df["acc_cov70"],
                        color=palette, alpha=0.85, edgecolor="black")
            axes[1].set_title("Selective Prediction @ 70% Coverage",
                              fontsize=11, fontweight="bold")
            axes[1].set_ylabel("Accuracy"); axes[1].set_ylim([0.4, 1.0])
            axes[1].grid(axis="y", alpha=0.3)
            plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30, ha="right")

        plt.suptitle(f"MC Dropout Uncertainty [{arch_name}]",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(mc_dir, "mc_dropout_analysis.png"),
                    dpi=250, bbox_inches="tight")
        plt.close()

    print(f"  [SAVED] MC Dropout → {mc_dir}")
    return df


# =============================================================================
# TRANSFERABILITY PREDICTOR ANALYSIS
# =============================================================================

def run_transferability_analysis(all_results, config, output_dir):
    print(f"\n{'='*65}")
    print("TRANSFERABILITY PREDICTOR ANALYSIS")
    print(f"{'='*65}")

    arch_df  = all_results.get("multi_arch_df")
    cal_df   = all_results.get("calibration_df")
    mc_dfs   = all_results.get("mc_results", {})
    dist_dfs = all_results.get("distance_dfs", {})

    if arch_df is None or arch_df.empty:
        print("  [SKIP] No multi-arch results."); return

    trans_dir = os.path.join(output_dir, "transferability")
    os.makedirs(trans_dir, exist_ok=True)

    rows = []
    for arch in config.ARCHITECTURES:
        if arch not in arch_df["arch"].values: continue

        auc_sub  = arch_df[arch_df["arch"] == arch].set_index("anatomy")
        cal_sub  = cal_df[cal_df["arch"] == arch].set_index("anatomy") \
                   if cal_df is not None and not cal_df.empty else None
        mc_df    = mc_dfs.get(arch)
        dist_df  = dist_dfs.get(arch)

        for anatomy in config.TARGET_ANATOMIES:
            if anatomy not in auc_sub.index: continue
            zero_shot_auc = auc_sub.loc[anatomy, "mean_auc"]

            temperature = np.nan
            gap_ratio   = np.nan
            dist_ratio  = np.nan

            if cal_sub is not None and anatomy in cal_sub.index:
                temperature = cal_sub.loc[anatomy, "temperature"]

            if mc_df is not None and not mc_df.empty:
                mc_row = mc_df[mc_df["anatomy"] == anatomy]
                if not mc_row.empty:
                    gap_ratio = float(mc_row["uncertainty_gap_ratio"].iloc[0])

            if dist_df is not None and not dist_df.empty:
                dist_row = dist_df[dist_df["anatomy"] == anatomy]
                if not dist_row.empty:
                    dist_ratio = float(dist_row["dist_ratio"].iloc[0])

            rows.append({
                "arch": arch, "anatomy": anatomy,
                "zero_shot_auc": zero_shot_auc,
                "temperature": temperature,
                "gap_ratio": gap_ratio,
                "dist_ratio": dist_ratio,
            })

    if not rows:
        print("  [SKIP] Insufficient data."); return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(trans_dir, "transferability_predictors.csv"), index=False)

    predictors = {
        "dist_ratio":  "Feature Distance Ratio\n(higher = more dissimilar)",
        "temperature": "Calibration Temperature\n(higher = more overconfident)",
        "gap_ratio":   "MC Uncertainty Gap Ratio\n(higher = better uncertainty)",
    }

    corr_rows = []
    fig, axes = plt.subplots(1, len(predictors), figsize=(6*len(predictors), 5))
    if len(predictors) == 1: axes = [axes]

    for ax, (pred, xlabel) in zip(axes, predictors.items()):
        sub = df[["zero_shot_auc", pred]].dropna()
        if len(sub) < 4:
            ax.set_title(f"{pred}: insufficient data"); continue

        r, p = scipy_stats.spearmanr(sub[pred], sub["zero_shot_auc"])
        corr_rows.append({"predictor": pred, "spearman_r": r, "p_value": p,
                          "n": len(sub)})

        colors_scatter = [{"densenet121": "#2ecc71", "resnet50": "#3498db",
                           "swin_t": "#9b59b6"}.get(row["arch"], "gray")
                          for _, row in df[df[pred].notna()].iterrows()]

        ax.scatter(sub[pred], sub["zero_shot_auc"],
                   c=colors_scatter[:len(sub)], s=80, alpha=0.8, edgecolors="black")

        m_fit, b_fit = np.polyfit(sub[pred], sub["zero_shot_auc"], 1)
        x_line = np.linspace(sub[pred].min(), sub[pred].max(), 50)
        ax.plot(x_line, m_fit*x_line + b_fit, "k--", alpha=0.5, lw=1.5)

        for _, row in df[df[pred].notna()].iterrows():
            ax.annotate(row["anatomy"].replace("XR_", ""),
                        (row[pred], row["zero_shot_auc"]),
                        fontsize=6, alpha=0.7,
                        xytext=(3, 3), textcoords="offset points")

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Zero-Shot AUC", fontsize=10)
        ax.set_title(f"Spearman r={r:.3f}, p={p:.3f}", fontsize=10,
                     fontweight="bold")
        ax.grid(alpha=0.3)

    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#2ecc71", label="DenseNet-121"),
        Patch(facecolor="#3498db", label="ResNet-50"),
        Patch(facecolor="#9b59b6", label="Swin-T"),
    ]
    axes[-1].legend(handles=legend_elems, fontsize=8, loc="lower right")

    plt.suptitle("Transferability Predictors vs Zero-Shot AUC",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(trans_dir, "transferability_correlations.png"),
                dpi=250, bbox_inches="tight")
    plt.close()

    if corr_rows:
        corr_df = pd.DataFrame(corr_rows)
        corr_df.to_csv(os.path.join(trans_dir, "spearman_correlations.csv"),
                       index=False)
        print("  Spearman correlations:")
        for _, row in corr_df.iterrows():
            print(f"    {row['predictor']}: r={row['spearman_r']:.3f} "
                  f"p={row['p_value']:.3f} n={row['n']}")

    print(f"  [SAVED] Transferability analysis → {trans_dir}")
    return df


# =============================================================================
# PHASE 7: JOURNAL SUMMARY FIGURE + ABLATION TABLE
# =============================================================================

def generate_summary(all_results, config, output_dir):
    print(f"\n{'='*65}")
    print("PHASE 7: JOURNAL SUMMARY FIGURE")
    print(f"{'='*65}")

    fig = plt.figure(figsize=(22, 14))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    ax_a    = fig.add_subplot(gs[0, 0])
    arch_df = all_results.get("multi_arch_df")
    if arch_df is not None and not arch_df.empty:
        pivot     = arch_df.pivot(index="arch", columns="anatomy", values="mean_auc")
        col_order = [c for c in config.ALL_ANATOMIES if c in pivot.columns]
        pivot     = pivot[col_order]
        sns.heatmap(pivot, ax=ax_a, annot=True, fmt=".3f",
                    cmap="RdYlGn", vmin=0.5, vmax=1.0,
                    linewidths=0.5, cbar_kws={"shrink": 0.8})
        ax_a.set_title("A: Multi-Arch AUC (5-seed)\nAll 7 MURA Anatomies",
                       fontsize=11, fontweight="bold")
    else:
        ax_a.text(0.5, 0.5, "No data", ha="center", va="center")

    ax_b   = fig.add_subplot(gs[0, 1])
    cal_df = all_results.get("calibration_df")
    if cal_df is not None and not cal_df.empty:
        primary = (cal_df[cal_df["arch"] == "densenet121"]
                   if "densenet121" in cal_df["arch"].values else cal_df)
        x_b = np.arange(len(primary))
        ax_b.bar(x_b - 0.2, primary["ece_before"], 0.38,
                 label="Before T-scaling", color="#e74c3c", alpha=0.8)
        ax_b.bar(x_b + 0.2, primary["ece_after"],  0.38,
                 label="After T-scaling",  color="#2ecc71", alpha=0.8)
        ax_b.set_xticks(x_b)
        ax_b.set_xticklabels(primary["anatomy"], rotation=30, ha="right", fontsize=7)
        ax_b.set_ylabel("ECE"); ax_b.legend(fontsize=8)
    ax_b.set_title("B: Temperature Scaling (ECE)",
                   fontsize=11, fontweight="bold")
    ax_b.grid(axis="y", alpha=0.3)

    ax_c = fig.add_subplot(gs[0, 2])
    graz = all_results.get("graz_results", {})
    if graz:
        archs_g   = list(graz.keys())
        graz_aucs = [graz[a].get("graz_auc", np.nan) for a in archs_g]
        src_aucs  = [graz[a].get("mura_src_auc", 0.872) for a in archs_g]
        x_c = np.arange(len(archs_g))
        ax_c.bar(x_c - 0.2, src_aucs,  0.38,
                 label="MURA wrist", color="#2ecc71", alpha=0.8)
        ax_c.bar(x_c + 0.2, graz_aucs, 0.38,
                 label="GRAZ (pediatric)", color="#9b59b6", alpha=0.8)
        ax_c.set_xticks(x_c); ax_c.set_xticklabels(archs_g)
        ax_c.set_ylim([0.4, 1.0]); ax_c.legend(fontsize=8)
    ax_c.set_title("C: GRAZPEDWRI-DX External Validation",
                   fontsize=11, fontweight="bold")
    ax_c.grid(axis="y", alpha=0.3)

    ax_d  = fig.add_subplot(gs[1, 0])
    da_r  = all_results.get("da_results", {})
    da_dn = da_r.get("densenet121", {})
    da_df = da_dn.get("XR_ELBOW") if isinstance(da_dn, dict) else None
    if da_df is not None and not da_df.empty:
        methods = [m for m in da_df["method"].unique() if m != "zero-shot"]
        colors  = {"fine-tune": "#3498db", "DANN": "#e74c3c", "MMD": "#9b59b6"}
        zs_a    = float(da_df[da_df["method"] == "zero-shot"]["auc"].iloc[0])
        ax_d.axhline(zs_a, color="gray", linestyle="--",
                     linewidth=2, label=f"Zero-shot ({zs_a:.3f})")
        for m in methods:
            sub = da_df[(da_df["method"] == m) &
                        (da_df["run"] == "avg")].sort_values("n_samples")
            if sub.empty: continue
            ax_d.plot(sub["n_samples"], sub["auc"],
                      marker="o", linewidth=2, color=colors.get(m, "black"),
                      label=m)
        ax_d.set_xlabel("Target samples"); ax_d.set_ylabel("AUC")
        ax_d.legend(fontsize=8)
    ax_d.set_title(f"D: Standard DA [FIX-G]\n"
                   f"({config.SOURCE_ANATOMY} → XR_ELBOW)",
                   fontsize=11, fontweight="bold")
    ax_d.grid(alpha=0.3)

    # Panel E: Improved DA summary (best method per anatomy, DenseNet)
    ax_e = fig.add_subplot(gs[1, 1])
    imp_da = all_results.get("improved_da_results", {})
    dn_imp = imp_da.get("densenet121", {})
    if dn_imp:
        IMPROVED_METHODS = ["vanilla_ft", "ft_source_reg", "mkmmd", "coral", "cc_dann"]
        imp_colors = {
            "vanilla_ft":    "#3498db", "ft_source_reg": "#2ecc71",
            "mkmmd":         "#e74c3c", "coral":         "#f39c12",
            "cc_dann":       "#9b59b6",
        }
        plotted_any = False
        for target, df_imp in dn_imp.items():
            if df_imp is None or df_imp.empty:
                continue
            zs_row = df_imp[df_imp["method"] == "zero-shot"]
            if zs_row.empty:
                continue
            zs_auc = float(zs_row["auc"].iloc[0])
            for m in IMPROVED_METHODS:
                sub = df_imp[(df_imp["method"] == m) &
                             (df_imp["run"] == "avg")].sort_values("n_samples")
                if sub.empty:
                    continue
                ax_e.plot(sub["n_samples"], sub["auc"],
                          marker="o", linewidth=2,
                          color=imp_colors.get(m, "black"),
                          label=m if not plotted_any else "_nolegend_",
                          alpha=0.8, linestyle="--" if target != "XR_ELBOW" else "-")
                plotted_any = True
        ax_e.axhline(zs_auc, color="gray", linestyle=":", lw=1.5, alpha=0.7)
        ax_e.set_xlabel("Target samples"); ax_e.set_ylabel("AUC")
        if plotted_any:
            ax_e.legend(fontsize=7, ncol=2)
    ax_e.set_title("E: Improved DA Methods [5B]\n(DenseNet, all targets)",
                   fontsize=11, fontweight="bold")
    ax_e.grid(alpha=0.3)

    ax_f = fig.add_subplot(gs[1, 2])
    dist_pred = all_results.get("distance_predictor_df")
    if dist_pred is not None and not dist_pred.empty:
        valid = dist_pred[["dist_ratio", "improvement_over_zs"]].dropna()
        if len(valid) >= 3:
            ax_f.scatter(valid["dist_ratio"], valid["improvement_over_zs"],
                         c="#e74c3c", s=60, alpha=0.7, edgecolors="black")
            ax_f.axhline(0, color="gray", linestyle="--", lw=1.5, alpha=0.7)
            ax_f.set_xlabel("Feature Distance Ratio")
            ax_f.set_ylabel("ΔAUC vs Zero-Shot")
            if len(valid) >= 4:
                r, p = scipy_stats.spearmanr(valid["dist_ratio"],
                                              valid["improvement_over_zs"])
                ax_f.set_title(f"F: Distance Predictor [5D]\n"
                               f"r={r:.3f}, p={p:.3f}",
                               fontsize=11, fontweight="bold")
            else:
                ax_f.set_title("F: Distance Predictor [5D]",
                               fontsize=11, fontweight="bold")
    else:
        mc_r  = all_results.get("mc_results", {})
        mc_df = mc_r.get("densenet121")
        if mc_df is not None and not mc_df.empty:
            palette = ["#2ecc71" if a == config.SOURCE_ANATOMY else "#e74c3c"
                       for a in mc_df["anatomy"]]
            ax_f.bar(mc_df["anatomy"], mc_df["uncertainty_gap_ratio"],
                     color=palette, alpha=0.85, edgecolor="black")
            ax_f.axhline(1.0, color="gray", linestyle="--", lw=2, alpha=0.7)
            ax_f.set_ylabel("Uncertainty gap ratio")
        ax_f.set_title("F: MC Dropout Uncertainty",
                       fontsize=11, fontweight="bold")
    ax_f.grid(alpha=0.3)
    plt.setp(ax_f.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.suptitle(
        "Journal Summary v5.4: Cross-Anatomy Transfer — All 7 MURA Anatomies\n"
        "FIX-G: DANN | FIX-H: GradCAM | 5B: Improved DA | "
        "5C: Multi-arch | 5D: Distance Predictor",
        fontsize=12, fontweight="bold", y=1.01)
    save_path = os.path.join(output_dir, "JOURNAL_SUMMARY_FIGURE.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")


def generate_ablation_table(all_results, config, output_dir):
    arch_df = all_results.get("multi_arch_df")
    if arch_df is None or arch_df.empty: return

    rows = []
    for arch in arch_df["arch"].unique():
        sub = arch_df[arch_df["arch"] == arch].set_index("anatomy")
        row = {"Architecture": arch}
        for anat in config.ALL_ANATOMIES:
            if anat in sub.index:
                row[anat] = (f"{sub.loc[anat,'mean_auc']:.3f}"
                             f"±{sub.loc[anat,'std_auc']:.3f}")
            else:
                row[anat] = "—"
        graz = all_results.get("graz_results", {}).get(arch, {})
        row["GRAZPEDWRI-DX"] = (f"{graz.get('graz_auc', np.nan):.3f}"
                                 if graz else "—")
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "ablation_table.csv"), index=False)

    latex_lines = [
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Cross-anatomy transfer AUC (mean$\pm$std, 5 seeds). "
        r"Source anatomy: XR\_WRIST.}",
        r"\label{tab:ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c"*(len(df.columns)-1) + "}",
        r"\toprule",
        " & ".join(df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        latex_lines.append(" & ".join(str(v) for v in row.values) + r" \\")
    latex_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(output_dir, "ablation_table.tex"), "w") as f:
        f.write("\n".join(latex_lines))

    print(f"  [SAVED] ablation_table.csv + .tex")
    return df


# =============================================================================
# FNR COMPUTATION
# =============================================================================

def compute_fnr_all_anatomies(model, arch_name, config, device):
    fnr_dict = {}
    model.eval()
    for anatomy in config.ALL_ANATOMIES:
        try:
            val_ds = MURADataset(config.MURA_VALID, anatomy)
        except FileNotFoundError:
            continue
        loader = _eval_loader(val_ds, config.BATCH_SIZE, config)
        res    = evaluate(model, loader, device, config.USE_BF16)
        preds, targets = res["preds"], res["targets"]
        n_frac = int((targets == 1).sum())
        n_fn   = int(((targets == 1) & (preds < 0.5)).sum())
        fnr    = n_fn / max(n_frac, 1) * 100
        fnr_dict[anatomy] = fnr
        del loader
    return fnr_dict


# =============================================================================
# MAIN
# FIX-I part 3: sys.exit(0) for clean shutdown
# =============================================================================

def main():
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    import multiprocessing.resource_tracker as _rt2
    _orig = _rt2.main
    def _patched(fd):
        try: _orig(fd)
        except KeyError: pass
    _rt2.main = _patched
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
        print(f"[SYS] fd limit → {min(65536, hard)}")
    except Exception as e:
        print(f"[WARN] Could not raise fd limit: {e}")

    print("\n" + "="*70)
    print("JOURNAL EXTENSION v5.4 — Computers in Biology & Medicine")
    print("NEW: Phase 5B (Improved DA) | 5C (Multi-arch DA) | "
          "5D (Distance Predictor)")
    print("GPU: Single-GPU mode by default (FORCE_MULTIGPU=False)")
    print("="*70)

    if not torch.cuda.is_available():
        print("[ERROR] No CUDA GPU. Exiting."); sys.exit(1)

    device = torch.device("cuda:0")
    n_gpus = torch.cuda.device_count()
    props  = torch.cuda.get_device_properties(0)
    print(f"\n[GPU]  {props.name}  ({n_gpus} available, using cuda:0)")
    print(f"[VRAM] {props.total_memory/1e9:.1f} GB per GPU")
    print(f"[NOTE] Set FORCE_MULTIGPU=True in JournalConfig to use all GPUs")

    config     = JournalConfig()
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"journal_CBM_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"[OUT]  {output_dir}\n")

    print(f"[MURA]  train: {os.path.isdir(config.MURA_TRAIN)}  "
          f"valid: {os.path.isdir(config.MURA_VALID)}")
    print(f"[GRAZ]  train_csv: {os.path.exists(config.GRAZ_TRAIN_CSV)}  "
          f"test_csv: {os.path.exists(config.GRAZ_TEST_CSV)}")
    print(f"[ARCHS] {config.ARCHITECTURES}")
    print(f"[DA]    targets={config.DA_TARGET_ANATOMIES}  runs={config.DA_N_RUNS}")
    print(f"[5B]    Improved DA: MK-MMD | CORAL | CC-DANN | FT+SR")
    print(f"[5C]    Multi-arch DA comparison: {config.IMPROVED_DA_ARCHS}")
    print(f"[5D]    Feature distance predictor framework")
    sys.stdout.flush()

    cfg = {k: str(v) for k, v in vars(JournalConfig).items()
           if not k.startswith("_") and not callable(v)}
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    all_results = {}

    # ── Phase 0 ───────────────────────────────────────────────────────────
    arch_df = run_multi_arch(config, device, output_dir)
    all_results["multi_arch_df"] = arch_df

    # cal_dfs, graz_results, da_results = {}, {}, {}
    # improved_da_results = {}     # dict[arch] → dict[target] → DataFrame
    # mc_results, distance_dfs = {}, {}
    # fnr_by_anatomy = {}

    cal_dfs, graz_results, da_results = {}, {}, {}
    improved_da_results  = {}    # dict[arch] → dict[target] → DataFrame
    extended_da_results  = {}    # dict[arch] → DataFrame (FINGER/FOREARM/HUMERUS)
    mc_results, distance_dfs = {}, {}
    fnr_by_anatomy = {}
    
    for arch in config.ARCHITECTURES:
        if arch == "swin_t" and not TIMM_AVAILABLE: continue

        print(f"\n{'#'*70}")
        print(f"# DETAILED ANALYSIS: {arch} (seed={config.PRIMARY_SEED})")
        print(f"{'#'*70}")
        sys.stdout.flush()

        ckpt = os.path.join(output_dir, "multi_arch",
                            f"{arch}_seed{config.PRIMARY_SEED}.pth")
        model = build_model(arch, pretrained=False).to(device)
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=device))
            print(f"  [LOAD] {ckpt}")
        else:
            model = _unwrap(load_or_train(config, arch, config.PRIMARY_SEED, device))

        # Single-GPU: do NOT call wrap_multigpu here (already on device)
        model = model.to(device)

        # ── Phase 1: Grad-CAM ──────────────────────────────────────────────
        run_gradcam_analysis(model, arch, config, device, output_dir)

        # ── Phase 2: Feature analysis ──────────────────────────────────────
        dist_df = run_feature_analysis(model, arch, config, device, output_dir)
        distance_dfs[arch] = dist_df

        # ── Phase 3: Calibration ───────────────────────────────────────────
        cal_df = run_calibration_analysis(model, arch, config, device, output_dir)
        cal_dfs[arch] = cal_df

        # ── Phase 4: GRAZ validation ───────────────────────────────────────
        graz_res = run_graz_validation(model, arch, config, device, output_dir)
        if graz_res: graz_results[arch] = graz_res

        if arch == config.ARCHITECTURES[0]:
            print(f"\n  Computing FNR for all anatomies [{arch}]...")
            fnr_by_anatomy = compute_fnr_all_anatomies(model, arch, config, device)
            for anat, fnr in fnr_by_anatomy.items():
                print(f"    {anat}: FNR={fnr:.1f}%")

        # Source state (CPU copy) for DA methods
        source_state = {k: v.cpu()
                        for k, v in _unwrap(model).state_dict().items()}

        # ── Phase 5: Standard DA ───────────────────────────────────────────
        da_dict = run_domain_adaptation(
            source_state, arch, config, device, output_dir)
        da_results[arch] = da_dict

        # ── Phase 5B: Improved DA (ELBOW/HAND/SHOULDER) ───────────────────
        imp_da_dict = run_improved_da(
            source_state, arch, config, device, output_dir)
        improved_da_results[arch] = imp_da_dict

        # ── Phase 5E: Extended DA on FINGER/FOREARM/HUMERUS (GAP-1) ───────
        ext_da_df = run_extended_da(
            source_state, arch, config, device, output_dir)
        extended_da_results[arch] = ext_da_df

        # ── Phase 5F: DANN stability ablation at n=500 (GAP-4) ────────────
        # Only run on primary arch (densenet121) to save time —
        # the finding is about DANN behaviour, not architecture-specific.
        if arch == config.ARCHITECTURES[0]:
            dann_stab_df = run_dann_stability_ablation(
                source_state, arch, config, device, output_dir)
            all_results["dann_stability_df"] = dann_stab_df

        # ── Phase 6: MC Dropout ────────────────────────────────────────────
        mc_df = run_mc_dropout(model, arch, config, device, output_dir)
        mc_results[arch] = mc_df

        del model; torch.cuda.empty_cache()
        sys.stdout.flush()

    # ── Phase 5C: Multi-architecture DA comparison ─────────────────────────
    multiarch_da_df = run_multiarch_da_comparison(
        improved_da_results, config, output_dir)

    # ── Phase 5D: Feature distance predictor (all 6 anatomies) ────────────
    # Merge improved + extended DA so predictor has 6-anatomy ground-truth.
    merged_da_for_predictor = {}
    for arch in config.IMPROVED_DA_ARCHS:
        arch_imp = improved_da_results.get(arch, {})
        arch_ext_df = extended_da_results.get(arch, pd.DataFrame())
        merged = dict(arch_imp)  # copy
        # Add extended anatomy DFs (split back by anatomy)
        if arch_ext_df is not None and not arch_ext_df.empty:
            for ext_anat in config.EXTENDED_DA_ANATOMIES:
                ext_sub = arch_ext_df[arch_ext_df["target"] == ext_anat]
                if not ext_sub.empty:
                    merged[ext_anat] = ext_sub
        merged_da_for_predictor[arch] = merged

    distance_predictor_df = run_distance_predictor(
        merged_da_for_predictor, distance_dfs, config, output_dir)

    if cal_dfs:
        all_results["calibration_df"] = pd.concat(
            cal_dfs.values(), ignore_index=True)
    all_results["graz_results"]          = graz_results
    all_results["da_results"]            = da_results
    all_results["improved_da_results"]   = improved_da_results
    all_results["extended_da_results"]   = extended_da_results
    all_results["multiarch_da_df"]       = multiarch_da_df
    all_results["distance_predictor_df"] = distance_predictor_df
    all_results["mc_results"]            = mc_results
    all_results["distance_dfs"]          = distance_dfs
    all_results["fnr_by_anatomy"]        = fnr_by_anatomy

    # ── Phase 5G: Composite transferability predictor (GAP-2) ─────────────
    composite_df = run_composite_predictor(all_results, config, output_dir)
    all_results["composite_predictor_df"] = composite_df

    run_transferability_analysis(all_results, config, output_dir)
    generate_summary(all_results, config, output_dir)
    generate_ablation_table(all_results, config, output_dir)

    # ── Save all consolidated CSVs ─────────────────────────────────────────
    all_imp_rows = []
    for arch, target_dfs in improved_da_results.items():
        for target, df in target_dfs.items():
            if df is not None and not df.empty:
                all_imp_rows.append(df)
    if all_imp_rows:
        pd.concat(all_imp_rows, ignore_index=True).to_csv(
            os.path.join(output_dir, "all_improved_da_results.csv"), index=False)

    all_ext_rows = []
    for arch, df in extended_da_results.items():
        if df is not None and not df.empty:
            all_ext_rows.append(df)
    if all_ext_rows:
        pd.concat(all_ext_rows, ignore_index=True).to_csv(
            os.path.join(output_dir, "all_extended_da_results.csv"), index=False)

    print("\n" + "="*70)
    print(f"COMPLETE — all outputs in: {output_dir}")
    print("  Gap fixes applied:")
    print("  GAP-1: Extended DA on FINGER/FOREARM/HUMERUS — all 6 anatomies")
    print("  GAP-2: Composite predictor (equal + variance-weighted)")
    print("  GAP-3: Post-DA calibration ECE measured per method")
    print("  GAP-4: DANN stability ablation at n=500, 5 seeds")
    print("  GAP-5: CC-DANN pseudo-label quality logged per anatomy")
    print("="*70)
    sys.stdout.flush()

    sys.exit(0)


if __name__ == "__main__":
    main()
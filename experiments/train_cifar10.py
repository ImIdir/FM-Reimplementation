"""Entraîner la U-Net du dépôt sur CIFAR-10 et ImageNet, puis échantillonner par Euler."""
import argparse
import csv
import fcntl
import hashlib
import math
import os
from pathlib import Path
import sys
import tarfile
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.U_net import UNet
from src import paths

URL = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
MD5 = "c32a1d4ab5d03f1284b67883e8d87530"  # publié par l'Université de Toronto
# Largeur, batch effectif, mises à jour, warmup, pic de LR.
PROFILES = {
    "test": (32, 4, 4, 1, 2e-4),
    "projet": (128, 128, 50000, 2500, 2e-4),
    "article": (256, 256, 391000, 45000, 5e-4),
}


# Les trois résolutions et la super-résolution lisent le même split train.
EXPERIMENTS = {
    "cifar10": ("ot", "vp"),
    "imagenet32": ("ot", "vp"),
    "imagenet64": ("ot", "vp"),
    "imagenet128": ("ot",),
    "sr256": ("ot",),
}
# Résolution, multiplicateurs, résolutions d'attention. La variante SR est une adaptation.
ARCH = {
    "cifar10": (32, [1, 2, 2, 2], (16,)),
    "imagenet32": (32, [1, 2, 2, 2], (16, 8)),
    "imagenet64": (64, [1, 2, 3, 4], (32, 16, 8)),
    "imagenet128": (128, [1, 1, 2, 3, 4], (32, 16, 8)),
    "sr256": (256, [1, 1, 2, 2, 3, 4], (32, 16, 8)),
}
ARTICLE = {
    "cifar10": PROFILES["article"],
    "imagenet32": (256, 1024, 250000, 20000, 1e-4),
    "imagenet64": (192, 2048, 157000, 0, 2e-4),
    "imagenet128": (256, 1536, 500000, 20000, 1e-4),
}


def unpack_images(parquet, output):
    """Un fichier Parquet à la fois, sans recalculer la compression JPEG."""
    import pyarrow.parquet as pq

    output.mkdir()
    count = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64, columns=["image"]):
        for row in batch.column(0).to_pylist():
            raw = row["bytes"] if isinstance(row, dict) else row
            if not raw:
                raise ValueError(f"Image vide dans {parquet}")
            (output / f"{count:06d}.jpg").write_bytes(raw)
            count += 1
    return count


def download_imagenet(folder):
    """Nécessite l'accès ILSVRC sur Hugging Face et une authentification préalable."""
    import tempfile
    from huggingface_hub import HfApi, hf_hub_download

    dataset = "ILSVRC/imagenet-1k"
    root = folder / "imagenet"
    train = root / "train"
    root.mkdir(exist_ok=True, parents=True)
    if train.exists():
        print("ImageNet déjà présent", train)
        return
    pending = root / "train.partial"
    pending.mkdir(exist_ok=True)
    version = root / "revision.txt"
    if not version.exists():
        version.write_text(HfApi().dataset_info(dataset).sha)
    rev = version.read_text().strip()
    names = sorted(f for f in HfApi().list_repo_files(dataset, repo_type="dataset", revision=rev)
                   if f.startswith("data/train-") and f.endswith(".parquet"))
    if not names:
        raise RuntimeError("Aucun lot ImageNet train trouvé sur Hugging Face.")
    for i, name in enumerate(names, 1):
        dest = pending / Path(name).stem
        if dest.exists():
            continue
        print(f"ImageNet train {i}/{len(names)}", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            part = hf_hub_download(dataset, name, repo_type="dataset", revision=rev,
                                   token=True, local_dir=work)
            staging = Path(work) / "images"
            if unpack_images(part, staging) == 0:
                raise ValueError(f"Lot vide : {name}")
            staging.rename(dest)
    count = sum(1 for _ in pending.glob("*/*.jpg"))
    if count != 1281167:
        raise ValueError(f"Split train ImageNet incomplet : {count} images.")
    pending.rename(train)


class ImageNet(torch.utils.data.Dataset):
    """Lecture à la demande du répertoire train fourni par l'école ou téléchargé."""
    def __init__(self, path, size):
        self.size = size
        if (path / "train").is_dir():
            path = path / "train"
        if not path.is_dir() or path.name.lower() in ("val", "validation", "test", "train.partial"):
            raise FileNotFoundError(f"Indiquer --imagenet /chemin/vers/train. Dossier reçu : {path}")
        self.files = sorted(os.path.join(root, f) for root, _, files in os.walk(path)
                            for f in files if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if not self.files:
            raise ValueError(f"Aucune image JPEG ou PNG dans {path}.")
        print(f"ImageNet train · {len(self.files)} images · {size} x {size}", flush=True)
        if len(self.files) != 1281167:
            print("Attention, le nombre d’images diffère du train ImageNet-1K complet.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with Image.open(self.files[idx]) as image:
            image = image.convert("RGB")
            dims = (self.size, self.size)
            if self.size in (32, 64):
                image = image.resize(dims, Image.Resampling.BOX)
            else:
                image = ImageOps.fit(image, dims, method=Image.Resampling.BICUBIC)
            array = np.array(image)
        return torch.from_numpy(array).permute(2, 0, 1)


def model_for(dataset, width, profile):
    size, mult, attn = ARCH[dataset]
    depth = 3 if profile == "article" and dataset != "cifar10" else 2
    # Dans les tests, 3 × 32 = 96 canaux ne se divisent pas en têtes de 64.
    head_dim = 32 if width == 32 and 3 in mult else 64
    model = UNet(width, mult, 3, depth, image_size=size,
                 attention_resolutions=attn, num_head_channels=head_dim)
    if dataset == "sr256":
        # x_t RGB et image basse résolution agrandie. La vitesse reste en RGB.
        model.conv_in = torch.nn.Conv2d(6, width, 3, padding=1)
    return model


def condition_64(target):
    small = torch.nn.functional.interpolate(target, size=64, mode="area")
    return torch.nn.functional.interpolate(small, size=256, mode="bicubic", align_corners=False)


def batch_stream(images, batch, micro, seed, start, workers):
    batches = len(images) // batch
    if not batches:
        raise ValueError(f"Il faut au moins {batch} images pour ce profil.")
    epoch, pos = divmod(start, batches)
    while True:
        rng = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(images), generator=rng)[pos * batch:batches * batch]
        if isinstance(images, torch.Tensor):
            for indices in order.split(micro):
                yield images.index_select(0, indices)
        else:
            yield from torch.utils.data.DataLoader(
                images, batch_size=micro, sampler=order.tolist(), num_workers=workers,
                generator=rng, pin_memory=torch.cuda.is_available())
        pos = 0
        epoch += 1


def cifar10(folder):
    """Lit exclusivement les cinq lots train, en ignorant les étiquettes."""
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / URL.split("/")[-1]
    if not file.exists():
        print("Téléchargement de CIFAR-10 (170 Mo)…", flush=True)
        part = file.with_suffix(".gz.partial")
        offset = part.stat().st_size if part.exists() else 0
        if offset < 170052171:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=90) as response:
                mode = "ab" if response.status == 206 else "wb"
                with part.open(mode) as stream:
                    for chunk in iter(lambda: response.read(2**20), b""):
                        stream.write(chunk)
        verify(part)
        part.replace(file)
    else:
        verify(file)

    images = np.empty((50000, 3, 32, 32), dtype=np.uint8)
    with tarfile.open(file, "r:gz") as archive:
        for i in range(5):
            name = f"cifar-10-batches-bin/data_batch_{i+1}.bin"
            with archive.extractfile(name) as stream:
                records = np.frombuffer(stream.read(), dtype=np.uint8).reshape(10000, 3073)
            images[i*10000:(i+1)*10000] = records[:, 1:].reshape(-1, 3, 32, 32)
    print("CIFAR-10 train vérifié", images.shape, flush=True)
    return torch.from_numpy(images)


def verify(file):
    digest = hashlib.md5()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != MD5:
        raise ValueError(f"Archive CIFAR-10 invalide ou incomplète : {file}")


def training_pair(x1, method):
    # Un temps par image. Les chemins du damier utilisent le broadcasting.
    noise = torch.randn_like(x1)
    t = torch.rand(len(x1), 1, 1, 1, device=x1.device)
    if method == "ot":
        xt = paths.interpolate_OT(noise, x1, t)
        target = paths.target_vector_OT(noise, x1, t)
    else:
        t = t * (1 - 1e-5)
        xt = paths.interpolate_VP(noise, x1, t)
        target = paths.target_vector_VP(noise, x1, t)
    return xt, t.flatten(), target


def learning_rate(step, total, warmup, peak):
    if not warmup:
        return peak
    weight = step / warmup if step <= warmup else (total-step) / (total-warmup)
    return 1e-8 + (peak - 1e-8) * weight


@torch.inference_mode()
def draw(model, args, device, folder, step, micro):
    model.eval()
    size = ARCH[args.dataset][0]
    rng = torch.Generator().manual_seed(args.seed + 1)
    x = torch.randn(4, 3, size, size, generator=rng).to(device)
    low = None
    if args.dataset == "sr256":
        images = ImageNet(args.imagenet, size)
        target = torch.stack([images[i] for i in range(4)]).to(device) / 127.5 - 1
        low = condition_64(target)
        print("Aperçu conditionné sur les quatre premières images train.")
    h = (1 - 1e-5 if args.method == "vp" else 1.) / args.nfe
    for i in range(args.nfe):
        inputs = x if low is None else torch.cat([x, low], dim=1)
        velocity = torch.cat([model(part, part.new_full((len(part),), i*h))
                              for part in inputs.split(min(4, micro))])
        x = x + h * velocity
    if not torch.isfinite(x).all():
        raise FloatingPointError("Échantillons non finis")
    pixels = ((x + 1) * 127.5).clamp(0, 255).round().byte()
    grid = pixels.permute(2, 0, 3, 1).reshape(size, 4*size, 3)
    name = folder / f"euler_{step:06d}_{args.nfe}.png"
    side = max(128, size)
    Image.fromarray(grid.cpu().numpy()).resize((4*side, side), Image.Resampling.NEAREST).save(name)
    print(name)


def run_folder(args):
    # Garder les chemins des anciens checkpoints CIFAR-10.
    root = args.output if args.dataset == "cifar10" else args.output / args.dataset
    return root / args.profile / args.method


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible. Sélectionner la session GPU dans Jupyter.")
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 indisponible. Enlever --bf16 pour utiliser FP32.")
    width, batch, total, warmup, peak = PROFILES[args.profile]
    size = ARCH[args.dataset][0]
    if args.profile == "article":
        width, batch, total, warmup, peak = ARTICLE[args.dataset]
    elif args.profile == "projet" and size >= 64:
        width, batch = 64, {64: 64, 128: 32, 256: 8}[size]
    if args.steps is not None and args.steps != total:
        total = args.steps
        warmup = min(warmup, max(1, total // 20))
    stop = total if args.until is None else args.until
    micro = min(batch, {32: 8, 64: 4, 128: 2, 256: 1}[size]) if args.micro is None else args.micro
    if not (0 < stop <= total and total >= 2 and micro > 0 and batch % micro == 0):
        raise ValueError("Vérifier --steps (>=2), --until et --micro (diviseur du batch).")
    accum = batch // micro
    folder = run_folder(args)
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "last.pt"
    config = dict(method=args.method, width=width, batch=batch, total=total,
                  warmup=warmup, peak=peak, seed=args.seed, bf16=args.bf16,
                  sigma_min=paths.sigma_min, beta_min=paths.beta_min, beta_max=paths.beta_max)
    if args.dataset != "cifar10":
        config.update(dataset=args.dataset, size=size)
    print(config, "micro", micro, "accumulation", accum, "appareil", device, flush=True)
    torch.manual_seed(args.seed)
    model = model_for(args.dataset, width, args.profile).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=peak, foreach=False)
    start = 0
    if file.exists():
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Configuration différente du checkpoint. Choisir un autre --output ou rétablir les paramètres.")
        model.load_state_dict(saved["model"])
        start = saved["step"]
        if not args.sample:
            opt.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            if device.type == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        print("Checkpoint chargé à la mise à jour", start, flush=True)
    elif args.sample:
        raise FileNotFoundError(file)
    if args.sample:
        return draw(model, args, device, folder, start, micro)
    if start >= stop:
        print("Objectif déjà atteint", start)
        return

    if args.dataset == "cifar10":
        if (args.data / URL.split("/")[-1]).exists():
            images = cifar10(args.data)
        else:
            with exclusive(args.data):
                images = cifar10(args.data)
    else:
        images = ImageNet(args.imagenet, size)
    model.train()
    stream_batches = batch_stream(images, batch, micro, args.seed, start, args.workers)
    log = folder / "loss.csv"
    # En cas d'interruption, enlever les lignes plus récentes que le checkpoint.
    if log.exists():
        with log.open() as stream:
            rows = [r for r in csv.reader(stream) if len(r) == 4 and r[0].isdigit() and int(r[0]) <= start]
    else:
        rows = []
    with log.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "mse", "lr", "seconds"])
        writer.writerows(rows)

    since = time.perf_counter()
    deadline = since + args.minutes*60 if args.minutes else math.inf
    for step in range(start+1, stop+1):
        lr = learning_rate(step, total, warmup, peak)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for _ in range(accum):
            x1 = next(stream_batches).to(device, non_blocking=True).float() / 127.5 - 1
            xt, t, target = training_pair(x1, args.method)
            if args.dataset == "sr256":
                xt = torch.cat([xt, condition_64(x1)], dim=1)
            # Les chemins et la loss restent en float32, même en mode BF16.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                prediction = model(xt, t)
            loss = (prediction.float() - target).square().mean() / accum
            loss.backward()
            loss_sum += loss.detach()
        value = loss_sum.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Loss non finie à l'étape {step}")
        # Seuil infini pour vérifier les gradients sans changer leur norme.
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        seconds = now - since
        with log.open("a", newline="") as stream:
            csv.writer(stream).writerow([step, value, lr, seconds])
        if step == start+1 or step % 25 == 0 or step == stop:
            print(f"{args.method} {step}/{total}  MSE={value:.5f}  lr={lr:.2g}  {seconds:.3f}s/pas", flush=True)
        if now >= deadline:
            stop = step
        if step % args.save_every == 0 or step == stop:
            state = dict(config=config, step=step, model=model.state_dict(),
                         optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None)
            tmp = file.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(file)
            del state
            print("Sauvegarde", file, "étape", step, flush=True)
            if step == stop:
                break
        since = time.perf_counter()


def exclusive(folder):
    # Le verrou est libéré automatiquement à la fin du processus (Linux et macOS).
    folder.mkdir(exist_ok=True, parents=True)
    lock = (folder / ".fm.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Un autre processus utilise déjà {folder}")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--output", type=Path, default=ROOT/"runs")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données sans entraînement")
    parser.add_argument("--method", choices=["ot", "vp"])
    parser.add_argument("--profile", choices=PROFILES, default="test")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--micro", type=int)
    parser.add_argument("--steps", type=int, help="Budget total du calendrier, fixé dès le départ")
    parser.add_argument("--until", type=int, help="Arrêter et sauvegarder à cette mise à jour")
    parser.add_argument("--minutes", type=float, help="Sauvegarder et terminer après ce budget de calcul")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--sample", action="store_true", help="Charger last.pt et produire quatre images")
    parser.add_argument("--nfe", type=int, default=50)
    parser.add_argument("--dataset", choices=[*EXPERIMENTS, "all"], default="cifar10")
    parser.add_argument("--imagenet", type=Path, help="Dossier train existant (JPEG/PNG)")
    parser.add_argument("--download-imagenet", action="store_true", help="Installer le split train via Hugging Face")
    parser.add_argument("--workers", type=int, default=2, help="Processus de lecture ImageNet")
    args = parser.parse_args()
    if args.download_imagenet and (not args.prepare or args.imagenet or os.getenv("IMAGENET_TRAIN") or args.dataset == "cifar10"):
        parser.error("--download-imagenet nécessite --prepare --dataset all ou une résolution ImageNet.")
    if args.workers < 0 or args.save_every < 1 or args.nfe < 1 or (args.minutes is not None and args.minutes <= 0):
        parser.error("Vérifier --workers, --save-every, --nfe et --minutes.")
    args.imagenet = args.imagenet or Path(os.environ.get("IMAGENET_TRAIN", args.data / "imagenet" / "train"))
    datasets = list(EXPERIMENTS) if args.dataset == "all" else [args.dataset]
    if args.prepare:
        if "cifar10" in datasets:
            with exclusive(args.data):
                cifar10(args.data)
        if any(d != "cifar10" for d in datasets):
            if args.download_imagenet:
                with exclusive(args.data):
                    download_imagenet(args.data)
            images = ImageNet(args.imagenet, 32)
            for size in sorted({ARCH[d][0] for d in datasets if d != "cifar10"}):
                images.size = size
                print("Exemple", tuple(images[0].shape))
        return
    if args.profile == "article" and "sr256" in datasets:
        parser.error("Le tableau 3 ne spécifie pas le profil SR. Choisir un dataset ou le profil projet.")
    if args.dataset == "sr256" and args.method == "vp":
        parser.error("La super-résolution du papier utilise OT.")
    if args.dataset == "all" and args.method:
        parser.error("Avec --dataset all, laisser le script sélectionner les chemins du papier.")
    selected = args.method
    for dataset in datasets:
        methods = (selected,) if selected else EXPERIMENTS[dataset]
        for method in methods:
            args.dataset, args.method = dataset, method
            print(f"\n{dataset} / FM-{method.upper()}", flush=True)
            with exclusive(run_folder(args)):
                run(args)


if __name__ == "__main__":
    main()

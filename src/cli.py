"""Command line entry point. Run from the repo root:

    # Train
    python -m src.cli train --model scratch  --epochs 300
    python -m src.cli train --model convnext --mode fine_tune_all --epochs 30
    python -m src.cli train --model resnet18 --config configs/transfer_learning.json
    python -m src.cli train --model resnet18 --config configs/fine_tune_all_plus.json --name resnet18_plus

    # Grid or random hyperparameter search (best trial becomes the default checkpoint)
    python -m src.cli search --model resnet18 --config configs/transfer_learning.json --method grid
    python -m src.cli search --model convnext --method random --max-trials 3 --epochs 5
    python -m src.cli search --model scratch  --method grid --epochs 30

    # Inference (--weights defaults to the model's checkpoint in checkpoints/)
    python -m src.cli evaluate --model convnext --tta
    python -m src.cli predict  --model convnext --image path/to/bird.jpg --top-k 3
    python -m src.cli predict-random --model convnext   # random test image vs. true label
    python -m src.cli gradcam  --model convnext --image path/to/bird.jpg

    # Training curves from a CSV log
    python -m src.cli plot --csv checkpoints/convnext_tiny_448.csv

    # Colorization (Task 2.1): U-Net with the ConvNeXt classifier as its encoder
    python -m src.cli train          --task colorization --epochs 20
    python -m src.cli train          --task colorization --epochs 20 --loss gan
    python -m src.cli evaluate       --task colorization --split test
    python -m src.cli predict        --task colorization --image path/to/bird.jpg
    python -m src.cli predict-random --task colorization --count 6

    # Captioning (Task 2.2): frozen ConvNeXt features + Transformer decoder
    python -m src.cli train          --task captioning --epochs 30
    python -m src.cli evaluate       --task captioning --split test --beam-size 3
    python -m src.cli predict        --task captioning --image path/to/bird.jpg
    python -m src.cli predict-random --task captioning --count 6
    python -m src.cli benchmark      --task captioning --model blip-base --split test
"""

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = ("scratch", "convnext", "resnet18")

DEFAULT_WEIGHTS = {
    # The EMA weights if trained here, else the raw ones.
    "scratch": ["checkpoints/cub_resnet.pth", "checkpoints/cub_resnet_raw.pth"],
    "convnext": ["checkpoints/convnext_tiny_448.pt"],
    "resnet18": ["checkpoints/transfer_learning.pt"],
}


# The L1 U-Net: the name training saves it under, else the renamed copy. The GAN
# model is used with --weights checkpoints/colorization_unet_gan.pt.
COLORIZATION_WEIGHTS = [REPO_ROOT / "checkpoints" / "colorization_unet.pt",
                        REPO_ROOT / "checkpoints" / "colorization_unet_L1.pt"]
CAPTIONING_WEIGHTS = REPO_ROOT / "checkpoints" / "caption_transformer.pt"


def require_model(args):
    if args.model is None:
        raise SystemExit("error: --model is required for --task classification")


def default_weights(model):
    paths = [REPO_ROOT / p for p in DEFAULT_WEIGHTS[model]]
    return next((p for p in paths if p.exists()), paths[0])


def load_classifier(model, weights=None, device=None):
    """The model's classifier from src/classifiers/, with trained weights."""
    weights = weights or default_weights(model)
    if model == "scratch":
        from src.classifiers.scratch import ScratchCUBClassifier
        clf = ScratchCUBClassifier(weights=weights, device=device)
    elif model == "convnext":
        from src.classifiers.convnext import ConvNeXtCUBClassifier
        clf = ConvNeXtCUBClassifier(weights=weights, device=device)
    else:
        from src.classifiers.resnet18 import ResNet18Classifier
        clf = ResNet18Classifier(weights=weights, device=device)
    print(f"Using {clf.device} | {model} | weights: {weights}")
    return clf


# ---------------------------------------------------------------- commands

def cmd_train(args):
    if args.task == "colorization":
        return train_colorization(args)
    if args.task == "captioning":
        return train_captioning(args)
    require_model(args)
    if args.model == "scratch":
        from src.classifiers.scratch import ScratchCUBClassifier
        from src.training.scratch import scratch_train as s

        ScratchCUBClassifier(weights=args.weights, device=args.device).train(
            epochs=args.epochs or s.EPOCHS,
            batch_size=args.batch_size or s.BATCH_SIZE,
            num_workers=s.NUM_WORKERS if args.num_workers is None else args.num_workers,
        )
    elif args.model == "convnext":
        from src.classifiers.convnext import ConvNeXtCUBClassifier
        from src.training.convnext import convnext_train as c

        ConvNeXtCUBClassifier(device=args.device, img_size=args.img_size or c.IMG_SIZE).train(
            mode=args.mode,
            epochs=args.epochs or c.EPOCHS,
            head_only_epochs=args.head_only_epochs or c.HEAD_ONLY_EPOCHS,
            batch_size=args.batch_size or c.BATCH_SIZE,
            num_workers=c.NUM_WORKERS if args.num_workers is None else args.num_workers,
            out_path=args.out or c.OUT_PATH,
        )
    else:
        from src.classifiers.resnet18 import ResNet18Classifier

        overrides = {"epochs": args.epochs, "batch_size": args.batch_size,
                     "num_workers": args.num_workers, "image_size": args.img_size}
        ResNet18Classifier().train(args.config, args.name,
                                   **{k: v for k, v in overrides.items() if v is not None})


def cmd_search(args):
    from src.training.hparam_search import best_trial, promote

    seed = 42 if args.seed is None else args.seed
    if args.model == "scratch":
        from src.training.scratch import scratch_train as s
        from src.training.scratch.search import SEARCH_EPOCHS, search

        results = search(
            args.method, args.max_trials, seed,
            epochs=args.epochs or SEARCH_EPOCHS,
            batch_size=args.batch_size or s.BATCH_SIZE,
            num_workers=s.NUM_WORKERS if args.num_workers is None else args.num_workers,
            device=args.device,
        )
    elif args.model == "convnext":
        from src.training.convnext import convnext_train as c
        from src.training.convnext.search import SEARCH_EPOCHS, search

        results = search(
            args.method, args.max_trials, seed, mode=args.mode,
            epochs=args.epochs or SEARCH_EPOCHS,
            head_only_epochs=args.head_only_epochs or c.HEAD_ONLY_EPOCHS,
            batch_size=args.batch_size or c.BATCH_SIZE,
            num_workers=c.NUM_WORKERS if args.num_workers is None else args.num_workers,
            img_size=args.img_size or c.IMG_SIZE, device=args.device,
        )
    else:
        from src.training.resnet18.experiment import load_config
        from src.training.resnet18.runner import build_dataloaders, set_seed
        from src.training.resnet18.search import run_search

        config = load_config(args.config)
        if args.seed is None:
            seed = config.get("seed", 42)
        set_seed(seed)
        train_loader, val_loader = build_dataloaders(config)
        results = run_search(args.config, train_loader, val_loader, args.method,
                             max_trials=args.max_trials, seed=seed)
        for row in results:
            row["checkpoint"] = f"{config['checkpoint_dir']}/{row['experiment_name']}.pt"

    best = best_trial(results)
    print(f"\nBest trial: {best['trial']} | val acc {best['best_val_accuracy']} | {best['checkpoint']}")
    if args.no_promote:
        return
    default = REPO_ROOT / DEFAULT_WEIGHTS[args.model][0]
    backup = promote(best["checkpoint"], default)
    if backup:
        print(f"Moved the previous {default.name} to {backup}")
    print(f"Copied the best trial to {default}; predict/evaluate/gradcam now use it")


def cmd_evaluate(args):
    if args.task == "colorization":
        return evaluate_colorization(args)
    if args.task == "captioning":
        return evaluate_captioning(args)
    require_model(args)
    from src.evaluation.metrics import format_report

    clf = load_classifier(args.model, args.weights, args.device)
    results = clf.evaluate(args.split, tta=args.tta)
    title = f"{args.split.upper()} RESULTS (flip TTA {'on' if args.tta else 'off'})"
    print(format_report(results, clf.class_names, title=title))


def cmd_predict(args):
    if args.task == "colorization":
        return predict_colorization(args)
    if args.task == "captioning":
        return predict_captioning(args)
    require_model(args)
    clf = load_classifier(args.model, args.weights, args.device)
    for path, guesses in zip(args.image, clf.predict(args.image, top_k=args.top_k)):
        print(f"\n{path}")
        for guess in guesses:
            print(f"  {guess['species']:<35} {guess['confidence']:.2%}")


def cmd_predict_random(args):
    import random

    from src.data.cub_data import get_datasets

    if args.task == "colorization":
        return predict_random_colorization(args)
    if args.task == "captioning":
        return predict_random_captioning(args)
    require_model(args)
    clf = load_classifier(args.model, args.weights, args.device)
    dataset = get_datasets()[args.split]
    rng = random.Random(args.seed)
    indices = rng.sample(range(len(dataset)), args.count)

    correct = 0
    for idx in indices:
        row = dataset[idx]
        true_label = row["label"]
        guesses = clf.predict(row["image"], top_k=args.top_k)
        hit = guesses[0]["label"] == true_label
        correct += hit
        print(f"\n{args.split} image #{idx} (id {row['id']})")
        print(f"  true:      {clf.class_names[true_label]}")
        print(f"  predicted: {guesses[0]['species']}  [{'CORRECT' if hit else 'WRONG'}]")
        for guess in guesses:
            mark = "*" if guess["label"] == true_label else " "
            print(f"  {mark} {guess['species']:<35} {guess['confidence']:.2%}")
        if args.save_dir:
            out_dir = Path(args.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{args.split}_{idx}_{args.model}.jpg"
            row["image"].convert("RGB").save(out)
            print(f"  saved image -> {out}")
    if args.count > 1:
        print(f"\ntop-1: {correct}/{args.count} correct")


def cmd_gradcam(args):
    require_model(args)
    from src.visualization.gradcam import GradCAM, denormalize, save_overlay

    clf = load_classifier(args.model, args.weights, args.device)
    cam = GradCAM(clf.model, clf.gradcam_layer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in args.image:
        x = clf.preprocess(path)
        heatmap, label = cam(x.unsqueeze(0).to(clf.device))
        out = out_dir / f"{Path(path).stem}_{args.model}_gradcam.png"
        save_overlay(denormalize(x), heatmap, out, title=f"predicted: {clf.class_names[label]}")
        print(f"{path}: {clf.class_names[label]} -> {out}")
    cam.remove()


# ---------------------------------------------------------------- colorization

def train_colorization(args):
    from src.training.colorization import colorization_train as c

    c.train(
        loss=args.loss,
        epochs=args.epochs or c.EPOCHS,
        freeze_epochs=c.FREEZE_EPOCHS if args.freeze_epochs is None else args.freeze_epochs,
        batch_size=args.batch_size or c.BATCH_SIZE,
        img_size=args.img_size or c.IMG_SIZE,
        num_workers=c.NUM_WORKERS if args.num_workers is None else args.num_workers,
        encoder_weights=args.encoder_weights or c.ENCODER_WEIGHTS,
        gan_weight=c.GAN_WEIGHT if args.gan_weight is None else args.gan_weight,
        out_path=args.out,   # default: checkpoints/colorization_unet[_gan].pt
        device=args.device,
    )


def load_colorizer(args):
    from src.inference.colorize import load_colorizer as load
    from src.training.colorization.colorization_train import get_device

    weights = args.weights or next((p for p in COLORIZATION_WEIGHTS if p.exists()), COLORIZATION_WEIGHTS[0])
    device = args.device or get_device()
    model, img_size = load(weights, device)
    print(f"Using {device} | colorization U-Net | weights: {weights}")
    return model, img_size


def evaluate_colorization(args):
    from torch.utils.data import DataLoader

    from src.data.colorization_data import get_colorization_datasets
    from src.evaluation.colorization_metrics import evaluate_colorization as evaluate

    model, img_size = load_colorizer(args)
    dataset = get_colorization_datasets(img_size)[args.split]
    results = evaluate(model, DataLoader(dataset, batch_size=32, num_workers=2),
                       next(model.parameters()).device)
    print(f"{args.split} ({len(dataset)} images): L1 {results['l1']:.4f} | "
          f"PSNR {results['psnr']:.2f} dB | MAE {results['mae']:.2f} (0-255)")


def predict_colorization(args):
    from src.inference.colorize import colorize
    from src.visualization.colorization import save_colorization_grid

    model, img_size = load_colorizer(args)
    for path in args.image:
        out = Path(args.out_dir) / f"{Path(path).stem}_colorized.png"
        save_colorization_grid([colorize(model, path, img_size)], out,
                               titles=("Grayscale input", "Colorized", "Original"))
        print(f"{path} -> {out}")


def predict_random_colorization(args):
    import random

    from src.data.cub_data import get_datasets
    from src.inference.colorize import colorize
    from src.visualization.colorization import save_colorization_grid

    model, img_size = load_colorizer(args)
    dataset = get_datasets(fix_grayscale=False)[args.split]
    indices = random.Random(args.seed).sample(range(len(dataset)), args.count)
    rows = [colorize(model, dataset[i]["image"], img_size) for i in indices]
    out = Path(args.save_dir or "outputs/colorization") / f"{args.split}_random.png"
    save_colorization_grid(rows, out)
    print(f"{args.split} images {indices} -> {out}")


# ---------------------------------------------------------------- captioning

def train_captioning(args):
    from src.training.captioning import caption_train as c

    c.train(
        epochs=args.epochs or c.EPOCHS,
        batch_size=args.batch_size or c.BATCH_SIZE,
        lr=args.lr or c.LR,
        min_freq=args.min_freq or c.MIN_FREQ,
        img_size=args.img_size or c.IMG_SIZE,
        encoder_weights=args.encoder_weights or c.ENCODER_WEIGHTS,
        out_path=args.out or c.OUT_PATH,
        num_workers=c.NUM_WORKERS if args.num_workers is None else args.num_workers,
        dropout=c.DROPOUT if args.dropout is None else args.dropout,
        d_model=args.d_model or c.D_MODEL,
        layers=args.layers or c.LAYERS,
        flip=not args.no_flip,
        device=args.device,
    )


def evaluate_captioning(args):
    import csv

    from src.data.caption_data import load_captions, load_features
    from src.evaluation.caption_metrics import format_scores, most_frequent_caption_baseline
    from src.inference.caption import ENCODER_WEIGHTS, load_decoder
    from src.training.captioning.caption_train import get_device, score_split

    device = torch_device(args, get_device)
    weights = args.weights or CAPTIONING_WEIGHTS
    decoder, vocab, checkpoint = load_decoder(weights, device)
    print(f"Using {device} | caption decoder | weights: {weights} (epoch {checkpoint.get('epoch')})")

    captions = load_captions()
    feats = load_features((args.split,), args.encoder_weights or ENCODER_WEIGHTS,
                          checkpoint.get("img_size", 448), device)[args.split]
    scores, hyps = score_split(decoder, feats, captions[args.split], vocab, device, args.beam_size)
    baseline_caption, baseline = most_frequent_caption_baseline(
        captions["train"], [captions[args.split][int(i)] for i in feats["ids"]])

    print(f"\n{args.split} ({len(hyps)} images, beam {args.beam_size})")
    print(f"  model:    {format_scores(scores)}")
    print(f"  baseline: {format_scores(baseline)}")
    print(f"            (the same caption for every image: {baseline_caption!r})")
    print(f"  distinct captions generated: {len(set(hyps))} of {len(hyps)} "
          f"(a model that ignores the image produces 1)")

    out = Path(args.out_dir) / f"{args.split}_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "generated", "reference_1"])
        for i, h in zip(feats["ids"], hyps):
            writer.writerow([int(i), h, captions[args.split][int(i)][0]])
    print(f"  captions -> {out}")


def load_image_captioner(args):
    from src.inference.caption import load_captioner
    from src.training.captioning.caption_train import get_device

    device = torch_device(args, get_device)
    weights = args.weights or CAPTIONING_WEIGHTS
    captioner, vocab, img_size = load_captioner(weights, args.encoder_weights, device)
    print(f"Using {device} | ConvNeXt + caption decoder | weights: {weights}")
    return captioner, vocab, img_size


def predict_captioning(args):
    from src.inference.caption import caption_images

    captioner, vocab, img_size = load_image_captioner(args)
    for path, text in zip(args.image, caption_images(captioner, vocab, args.image, img_size,
                                                     args.beam_size)):
        print(f"{path}: {text}")


def predict_random_captioning(args):
    import random

    from src.data.caption_data import caption_splits, load_captions
    from src.inference.caption import caption_images
    from src.visualization.captioning import save_caption_grid

    captioner, vocab, img_size = load_image_captioner(args)
    cub = caption_splits()
    references = load_captions(cub)[args.split]
    dataset = cub[args.split]
    indices = random.Random(args.seed).sample(range(len(dataset)), args.count)
    rows = [dataset[i] for i in indices]
    images = [row["image"] for row in rows]
    generated = caption_images(captioner, vocab, images, img_size, args.beam_size)
    refs = [references[row["id"]][0] for row in rows]
    for row, gen, ref in zip(rows, generated, refs):
        print(f"\n{args.split} id {row['id']}\n  model: {gen}\n  human: {ref}")
    out = Path(args.save_dir or "outputs/captioning") / f"{args.split}_random.png"
    save_caption_grid(images, generated, refs, out)
    print(f"\n-> {out}")


def cmd_benchmark(args):
    """An open-source captioner (BLIP, zero-shot) on our split, with our metrics."""
    import csv

    from src.data.caption_data import load_captions
    from src.evaluation.caption_benchmark import run_blip_benchmark
    from src.evaluation.caption_metrics import format_scores, most_frequent_caption_baseline
    from src.training.captioning.caption_train import get_device

    device = torch_device(args, get_device)
    prompt = f" | prompt {args.prompt!r}" if args.prompt else ""
    print(f"Using {device} | {args.model} (zero-shot) | beam {args.beam_size}{prompt}")
    ids, hyps, refs, scores = run_blip_benchmark(args.model, args.split, device, args.prompt,
                                                 args.beam_size, args.batch_size, args.limit)
    _, baseline = most_frequent_caption_baseline(load_captions()["train"], refs)

    print(f"\n{args.split} ({len(hyps)} images, beam {args.beam_size})")
    print(f"  {args.model}: {format_scores(scores)}")
    print(f"  baseline:  {format_scores(baseline)}")
    print(f"  distinct captions generated: {len(set(hyps))} of {len(hyps)}")
    print(f"  e.g. {hyps[0]!r}  (reference: {refs[0][0]!r})")

    name = args.model + ("_prompt" if args.prompt else "")
    out = Path(args.out_dir) / f"{name}_{args.split}_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "generated", "reference_1"])
        writer.writerows([int(i), h, r[0]] for i, h, r in zip(ids, hyps, refs))
    print(f"  captions -> {out}")


def torch_device(args, default):
    import torch

    return torch.device(args.device) if args.device else default()


def cmd_plot(args):
    from src.visualization.plots import plot_history

    print(plot_history(args.csv, args.out))


# ---------------------------------------------------------------- parser

def build_parser():
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model(p):
        p.add_argument("--task", choices=("classification", "colorization", "captioning"),
                       default="classification")
        p.add_argument("--model", choices=MODELS, help="required for classification")
        p.add_argument("--device", help="cuda, mps or cpu (default: the model's choice)")

    def add_captioning(p):
        g = p.add_argument_group("captioning")
        g.add_argument("--beam-size", type=int, default=3, help="1 = greedy")
        g.add_argument("--encoder-weights", help="ConvNeXt checkpoint (default: checkpoints/convnext_tiny_448.pt)")

    p = sub.add_parser("train", help="train a model")
    add_model(p)
    g = p.add_argument_group("all models (resnet18: override the config)")
    g.add_argument("--epochs", type=int)
    g.add_argument("--batch-size", type=int)
    g.add_argument("--num-workers", type=int)
    g = p.add_argument_group("scratch")
    g.add_argument("--weights", help="start from these weights")
    g = p.add_argument_group("convnext")
    g.add_argument("--mode", default="fine_tune_all",
                   choices=("feature_extraction", "fine_tune_last_stage",
                            "fine_tune_all", "two_stage"))
    g.add_argument("--head-only-epochs", type=int, help="first phase of --mode two_stage")
    g.add_argument("--img-size", type=int, help="also overrides the resnet18 config")
    g.add_argument("--out", help="checkpoint path")
    g = p.add_argument_group("resnet18")
    g.add_argument("--config", default="configs/transfer_learning.json")
    g.add_argument("--name", default="transfer_learning", help="experiment name")
    g = p.add_argument_group("colorization (also --epochs, --batch-size, --img-size, --out)")
    g.add_argument("--freeze-epochs", type=int, help="epochs with the encoder frozen")
    g.add_argument("--encoder-weights", help="ConvNeXt classifier checkpoint for the encoder")
    g.add_argument("--loss", choices=("l1", "gan"), default="l1",
                   help="l1, or gan = L1 + PatchGAN adversarial loss (Pix2Pix)")
    g.add_argument("--gan-weight", type=float, help="weight of the adversarial loss (default 0.01)")
    g = p.add_argument_group("captioning (also --epochs, --batch-size, --img-size, --out, "
                             "--encoder-weights)")
    g.add_argument("--lr", type=float, help="peak learning rate (default 2e-4)")
    g.add_argument("--min-freq", type=int, help="min. count for a word to enter the vocabulary (default 5)")
    g.add_argument("--dropout", type=float, help="decoder dropout (default 0.3)")
    g.add_argument("--d-model", type=int, help="decoder width (default 512)")
    g.add_argument("--layers", type=int, help="decoder layers (default 4)")
    g.add_argument("--no-flip", action="store_true", help="train without the flipped-image features")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("search", help="grid or random hyperparameter search")
    p.add_argument("--model", choices=MODELS, default="resnet18")
    p.add_argument("--device", help="cuda, mps or cpu (scratch and convnext)")
    p.add_argument("--method", choices=("grid", "random"), default="grid")
    p.add_argument("--max-trials", type=int)
    p.add_argument("--seed", type=int, help="shuffle seed for --method random")
    p.add_argument("--no-promote", action="store_true",
                   help="don't copy the best trial to the model's default checkpoint")
    g = p.add_argument_group("scratch and convnext")
    g.add_argument("--epochs", type=int, help="per trial (default: 30 scratch, 5 convnext)")
    g.add_argument("--batch-size", type=int)
    g.add_argument("--num-workers", type=int)
    g = p.add_argument_group("convnext")
    g.add_argument("--mode", default="fine_tune_all",
                   choices=("feature_extraction", "fine_tune_last_stage",
                            "fine_tune_all", "two_stage"))
    g.add_argument("--head-only-epochs", type=int, help="first phase of --mode two_stage")
    g.add_argument("--img-size", type=int)
    g = p.add_argument_group("resnet18")
    g.add_argument("--config", default="configs/transfer_learning.json")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("evaluate", help="metrics on a dataset split")
    add_model(p)
    p.add_argument("--weights", help="checkpoint (default: the model's)")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--tta", action="store_true", help="average with the flipped image")
    add_captioning(p)
    p.add_argument("--out-dir", default="outputs/captioning", help="captioning: predictions CSV")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="predict the species of images")
    add_model(p)
    p.add_argument("--weights", help="checkpoint (default: the model's)")
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--out-dir", default="outputs/colorization", help="colorization figures")
    add_captioning(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("predict-random",
                       help="predict random dataset images and compare with the true label")
    add_model(p)
    p.add_argument("--weights", help="checkpoint (default: the model's)")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--count", type=int, default=1, help="how many random images")
    p.add_argument("--seed", type=int, help="fix the random pick (default: different each run)")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--save-dir", help="also save the picked images here to look at")
    add_captioning(p)
    p.set_defaults(func=cmd_predict_random)

    p = sub.add_parser("gradcam", help="save Grad-CAM heatmaps for images")
    add_model(p)
    p.add_argument("--weights", help="checkpoint (default: the model's)")
    p.add_argument("--image", nargs="+", required=True)
    p.add_argument("--out-dir", default="outputs/gradcam")
    p.set_defaults(func=cmd_gradcam)

    p = sub.add_parser("benchmark", help="captioning: score an open-source model (BLIP) with our metrics")
    p.add_argument("--task", choices=("captioning",), default="captioning")
    p.add_argument("--model", default="blip-base",
                   help="blip-base, blip-large, or a Hugging Face BLIP captioning id")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--prompt", help='text BLIP continues, e.g. "this bird has" (default: none)')
    p.add_argument("--beam-size", type=int, default=3, help="1 = greedy")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, help="only the first N images, for a quick check")
    p.add_argument("--device", help="cuda, mps or cpu")
    p.add_argument("--out-dir", default="outputs/captioning/benchmark", help="predictions CSV")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("plot", help="plot training curves from a CSV log")
    p.add_argument("--csv", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_plot)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
